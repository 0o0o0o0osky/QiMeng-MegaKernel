"""Load and call the Qwen1.5-MoE-A2.7B H100 single-batch decode megakernel."""
from __future__ import annotations

import importlib.util
import math
import sysconfig
from copy import copy
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from qimeng_megakernel.models.instruction import Instruction
from .globs import Globals
from .model_config import QwenMoeConfig

_MODULE_NAME = "qimeng_qwen1_5_moe_a2_7b_h100_single_batch_kernel"

_TENSOR_DTYPES = (
    # --- activation buffers ---
    ("hidden_states", torch.bfloat16),
    ("normed_hidden_states", torch.bfloat16),
    ("q_post_rope", torch.bfloat16),
    ("k_cache", torch.bfloat16),
    ("v_cache", torch.bfloat16),
    ("attn_out", torch.bfloat16),
    ("attn_lse_intermediates", torch.float32),
    ("attn_out_intermediates", torch.float32),
    ("shared_expert_silu_out", torch.bfloat16),
    ("shared_out_partials", torch.float32),
    ("routed_silu_buffer", torch.bfloat16),
    ("routed_out_partials", torch.float32),
    ("router_logits_buf", torch.float32),
    ("expert_indices", torch.int64),
    ("expert_weights", torch.float32),
    ("logits", torch.bfloat16),
    # --- weights ---
    ("attn_norm_weights", torch.bfloat16),
    ("qkv_weights", torch.bfloat16),
    ("qkv_bias", torch.bfloat16),
    ("rope_cos", torch.float32),
    ("rope_sin", torch.float32),
    ("o_proj_weights", torch.bfloat16),
    ("mlp_norm_weights", torch.bfloat16),
    ("shared_expert_gate_proj_weights", torch.bfloat16),
    ("shared_expert_up_proj_weights", torch.bfloat16),
    ("shared_expert_down_proj_weights", torch.bfloat16),
    ("shared_expert_gate_weights", torch.bfloat16),
    ("router_weights", torch.bfloat16),
    ("expert_gate_up_proj_weights_flat", torch.bfloat16),
    ("expert_down_proj_weights_flat", torch.bfloat16),
    ("lm_head_norm_weights", torch.bfloat16),
    ("lm_head_weights", torch.bfloat16),
)


def _default_mk_dir() -> Path:
    """Return the route-owned decode_kernel directory."""
    return (Path(__file__).resolve().parent.parent / "decode_kernel").resolve()


@lru_cache(maxsize=None)
def _load_mk(mk_dir: Path | None = None):
    """Return the prebuilt route-owned native kernel."""
    root = (_default_mk_dir() if mk_dir is None else Path(mk_dir)).resolve()
    dso = root / f"{_MODULE_NAME}{sysconfig.get_config_var('EXT_SUFFIX')}"
    if not dso.is_file():
        raise ImportError(f"missing prebuilt kernel {dso}; build decode_kernel first")
    spec = importlib.util.spec_from_file_location(_MODULE_NAME, dso)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load prebuilt kernel {dso}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "mk", None)):
        raise ImportError(f"{dso} does not export mk")
    return module.mk


class _RequestKernel:
    """The shared runner obtains one handle per request, including reused prefills."""

    def __init__(self, native):
        self.native = native
        self.source = None
        self.args = None

    def __call__(self, *args, **kwargs):
        return self.native(*args, **kwargs)

    def bind(self, source: Globals) -> None:
        if self.source is not source:
            # Keep MK scratch private. A subsequent PyVM request can reuse this prefill.
            request = copy(source)
            request._mk_aliases = {}
            prepare_decode(request, int(source.position_id or 0))
            self.args = _launch_args(request)
            self.source = source

    def step(self, source: Globals):
        self.bind(source)
        with torch.cuda.device(source.hidden_states.device):
            self.native(*self.args, stream=torch.cuda.current_stream())


def get_mk(mk_dir: Path | None = None):
    """Load the DSO once and return a fresh request handle."""
    return _RequestKernel(_load_mk(mk_dir))


@lru_cache(maxsize=None)
def _require_h100(device: torch.device) -> None:
    props = torch.cuda.get_device_properties(device)
    if (props.major, props.minor) != (9, 0) or props.multi_processor_count < 132:
        raise ValueError("Qwen1.5-MoE H100 decode requires SM90 with at least 132 SMs")


def _native_alias(
    globs: Globals,
    name: str,
    device: torch.device,
    dtype: torch.dtype = torch.bfloat16,
    *,
    kv_cache: bool = False,
    shared_gate: bool = False,
) -> torch.Tensor:
    """Check the native element type and device before reusing any storage alias."""
    tensor = getattr(globs, name)
    if not isinstance(tensor, torch.Tensor) or tensor.dtype != dtype or tensor.device != device:
        raise ValueError(f"{name} must be a {dtype} tensor on {device}")
    if (
        type(tensor) is torch.Tensor
        and (not kv_cache or tensor.ndim == 4)
        and (not shared_gate or tensor.ndim == 2)
    ):
        if name != "instructions" and not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous")
        return tensor

    aliases = globs._mk_aliases
    cached = aliases.get(name)
    if cached is not None and cached[0].dtype == tensor.dtype and tensor.is_set_to(cached[0]):
        return cached[1]

    source = tensor.detach()
    view = source
    if kv_cache:
        if source.ndim == 5 and source.size(1) == 1:
            view = source.squeeze(1)
        elif source.ndim != 4:
            raise ValueError(f"{name} must have layout [layer, (batch=1), seq, head, dim]")
    elif shared_gate:
        if source.ndim == 3 and source.size(1) == 1:
            view = source.squeeze(1)
        elif source.ndim != 2:
            raise ValueError(f"{name} must have layout [layer, (1,), hidden]")
    if not view.is_contiguous() and name != "instructions":
        raise ValueError(f"{name} must be contiguous for the native binding")
    aliases[name] = (source, view)
    return view


def _banked_barrier_shape() -> tuple[int, int, int, int]:
    return (
        2,
        QwenMoeConfig.num_hidden_layers,
        QwenMoeConfig.num_opcode_rows,
        QwenMoeConfig.barrier_slots,
    )


def prepare_decode(globs: Globals, position_id: int) -> None:
    """Initialize one full request on the current stream. Only instructions are shared."""
    from .instructions import scheduler

    hidden = globs.hidden_states
    if not isinstance(hidden, torch.Tensor) or not hidden.is_cuda:
        raise ValueError("hidden_states must be a CUDA tensor")
    device = hidden.device
    _require_h100(device)
    cache = _native_alias(globs, "k_cache", device, kv_cache=True)
    cosine = _native_alias(globs, "rope_cos", device, torch.float32)
    sine = _native_alias(globs, "rope_sin", device, torch.float32)
    if min(cosine.ndim, sine.ndim) < 2 or not 0 <= position_id < min(
        cache.size(1), cosine.size(-2), sine.size(-2)
    ):
        raise ValueError(f"position_id {position_id} outside KV cache or RoPE tables")
    globs.instructions = scheduler.static_instructions(device)
    globs.barriers = torch.zeros(_banked_barrier_shape(), dtype=torch.int32, device=device)
    globs.decode_state = torch.tensor((position_id, 0, 1), dtype=torch.int32, device=device)


@lru_cache(maxsize=None)
def _unused_state(device: torch.device) -> torch.Tensor:
    return torch.empty(3, dtype=torch.int32, device=device)


def _launch_args(globs: Globals) -> tuple:
    hidden = globs.hidden_states
    if not isinstance(hidden, torch.Tensor) or not hidden.is_cuda:
        raise ValueError("hidden_states must be a CUDA tensor")
    device = hidden.device
    _require_h100(device)
    instructions = _native_alias(globs, "instructions", device, torch.int32)
    if (
        instructions.ndim != 3
        or instructions.size(0) != QwenMoeConfig.h100_sm_count
        or instructions.size(1) == 0
        or instructions.size(2) != 32
    ):
        raise ValueError("instructions must have shape [132, slots, 32]")
    if not instructions.is_contiguous():
        staging = globs._mk_instruction_copy
        if staging is None or staging.shape != instructions.shape or staging.device != device:
            staging = torch.empty_like(instructions, memory_format=torch.contiguous_format)
            globs._mk_instruction_copy = staging
        instructions = staging.copy_(instructions)

    tensors = {
        name: _native_alias(
            globs,
            name,
            device,
            dtype,
            kv_cache=name in ("k_cache", "v_cache"),
            shared_gate=name == "shared_expert_gate_weights",
        )
        for name, dtype in _TENSOR_DTYPES
    }
    k_cache, v_cache = tensors["k_cache"], tensors["v_cache"]
    layers = QwenMoeConfig.num_hidden_layers
    if k_cache.shape != v_cache.shape or k_cache.size(0) < layers:
        raise ValueError("K/V caches must match and cover all transformer layers")

    barriers = _native_alias(globs, "barriers", device, torch.int32)
    banked_shape = _banked_barrier_shape()
    if barriers.ndim == 3:
        if (
            barriers.size(0) < layers
            or barriers.size(1) < QwenMoeConfig.num_opcode_rows
            or barriers.size(2) != QwenMoeConfig.barrier_slots
        ):
            raise ValueError(
                f"barriers must cover [{layers}, {QwenMoeConfig.num_opcode_rows}, {QwenMoeConfig.barrier_slots}]"
            )
        pos = int(globs.position_id or 0)
        capacity = min(k_cache.size(1), tensors["rope_cos"].size(-2), tensors["rope_sin"].size(-2))
        if not 0 <= pos < capacity:
            raise ValueError(f"position_id {pos} outside KV cache or RoPE tables")
        state = _unused_state(device)
    elif barriers.shape == banked_shape:
        from .instructions import scheduler

        if instructions is not scheduler.static_instructions(device):
            raise ValueError("autonomous decode requires the complete cached instruction table")
        state = _native_alias(globs, "decode_state", device, torch.int32)
        if state.shape != (3,):
            raise ValueError("decode_state must have shape [3]")
        pos = -1
    else:
        raise ValueError(f"barriers must use the legacy 3D layout or {banked_shape}")

    return (
        instructions,
        *tensors.values(),
        barriers,
        state,
        pos,
        1.0 / math.sqrt(QwenMoeConfig.head_dim),
        float(QwenMoeConfig.rms_norm_eps),
    )


def call_mk(globs: Globals, mk: Any) -> None:
    """Launch a prepared or explicit stream, or bind a new production request."""
    if globs.instructions is None and isinstance(mk, _RequestKernel):
        mk.step(globs)
        return
    args = _launch_args(globs)
    with torch.cuda.device(globs.hidden_states.device):
        mk(*args, stream=torch.cuda.current_stream())


def call_mk_greedy(
    globs: Globals, mk: Any, output_tokens: torch.Tensor, prompt_len: int, ntok: int,
) -> None:
    """Consume the prefill token and append ntok greedy tokens in one persistent grid."""
    if ntok < 0:
        raise ValueError("ntok must be nonnegative")
    if ntok == 0:
        return
    request = mk if isinstance(mk, _RequestKernel) else _RequestKernel(mk)
    request.bind(globs)
    device = globs.hidden_states.device
    with torch.cuda.device(device):
        sm_count = request.args[0].size(0)
        request.native(
            *request.args, stream=torch.cuda.current_stream(), embed_tokens=globs.embed_tokens,
            output_tokens=output_tokens,
            argmax_vals=torch.empty(sm_count, dtype=torch.float32, device=device),
            argmax_idxs=torch.empty(sm_count, dtype=torch.int32, device=device),
            step_sync=torch.empty(1, dtype=torch.int32, device=device),
            prompt_len=prompt_len, num_steps=ntok,
        )


def run_instructions(
    globs: Globals,
    instructions: list[Instruction],
    *,
    mk: Any = None,
) -> None:
    """Run an explicit instruction sequence through the production megakernel."""
    from .instructions import scheduler

    if mk is None:
        mk = get_mk()
    sm_count = scheduler._get_sm_count(globs.hidden_states.device)
    queues = scheduler._round_robin_assign_to_sms(instructions, sm_count)
    # Only the tensor outputs and legacy counters belong to the caller. Do
    # not leave a diagnostic slice attached to a prefill used for generation.
    replay = copy(globs)
    replay._mk_aliases = {}
    scheduler.tensorize_instructions(replay, queues)
    call_mk(replay, mk)
