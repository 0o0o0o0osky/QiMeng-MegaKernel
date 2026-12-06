"""Load and call the A100 multi-batch decode megakernel."""

from __future__ import annotations

import importlib.util
import math
import sysconfig
from copy import copy
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

from .globs import A100_SM_COUNT, BATCH_CAPACITY, MK_BANKED_BARRIER_SHAPE, MK_BARRIER_SHAPE, Globals
from .model_config import QwenMoeConfig

_MODULE_NAME = "qimeng_qwen1_5_moe_a2_7b_a100_multi_batch_kernel"
_FULL_QUEUE_SLOTS = QwenMoeConfig.num_hidden_layers * 11 + 1


def _default_mk_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "decode_kernel"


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
    """One handle per request; binds autonomous banked state on first step."""

    def __init__(self, native):
        self.native = native
        self.source = None
        self.device = None
        self.args = None
        self.k_cache_ptr = 0

    def __call__(self, *args, **kwargs):
        return self.native(*args, **kwargs)

    def bind(self, source: Globals) -> None:
        k_cache = source.k_cache_decode
        k_ptr = 0 if k_cache is None else k_cache.data_ptr()
        if self.source is not source or self.k_cache_ptr != k_ptr:
            request = copy(source)
            if source.position_ids is not None:
                # Keep autonomous per-row positions private from host advances
                # while sharing active_mask so live EOS masking still applies.
                request.position_ids = source.position_ids.clone()
            prepare_decode(request)
            self.args = _launch_args(request)
            self.device = request.hidden_states_backing.device
            self.source = source
            self.k_cache_ptr = k_ptr

    def step(self, source: Globals) -> None:
        self.bind(source)
        with torch.cuda.device(self.device):
            self.native(*self.args, stream=torch.cuda.current_stream(self.device))


def get_mk(mk_dir: Path | None = None):
    """Load the DSO once and return a fresh request handle."""
    return _RequestKernel(_load_mk(mk_dir))


def _plain_tensor(tensor: torch.Tensor | None) -> torch.Tensor | None:
    if tensor is None:
        return None
    return tensor.data if isinstance(tensor, torch.nn.Parameter) else tensor


def _require_tensor(name: str, value: torch.Tensor | None) -> torch.Tensor:
    if value is None:
        raise ValueError(f"multi-batch MK requires Globals.{name}")
    if not value.is_cuda or not value.is_contiguous():
        raise ValueError(f"Globals.{name} must be a contiguous CUDA tensor")
    return value


@lru_cache(maxsize=None)
def _require_a100(device: torch.device) -> None:
    props = torch.cuda.get_device_properties(device)
    if (props.major, props.minor) != (8, 0) or props.multi_processor_count != A100_SM_COUNT:
        raise ValueError("A100 multi-batch MK requires exactly 108 SMs")


@lru_cache(maxsize=None)
def _unused_state(device: torch.device) -> torch.Tensor:
    return torch.empty(3, dtype=torch.int32, device=device)


def _prepare_controls(globs: Globals, batch_size: int, device: torch.device) -> None:
    if globs.position_ids is None:
        pos = 0 if globs.position_id is None else int(globs.position_id)
        globs.position_ids = torch.full(
            (batch_size,), pos, dtype=torch.long, device=device
        )
    if globs.active_mask is None:
        globs.active_mask = torch.ones(
            batch_size, dtype=torch.bool, device=device
        )
    for name, control in (
        ("position_ids", globs.position_ids),
        ("active_mask", globs.active_mask),
    ):
        if not control.is_cuda or control.device != device:
            raise ValueError(f"Globals.{name} must be on {device}")
        if control.shape != (batch_size,) or not control.is_contiguous():
            raise ValueError(
                f"Globals.{name} must be contiguous with shape ({batch_size},)"
            )
    if globs.position_ids.dtype != torch.long:
        raise ValueError("Globals.position_ids must be torch.int64")
    if globs.active_mask.dtype not in (torch.bool, torch.uint8):
        raise ValueError("Globals.active_mask must be torch.bool or torch.uint8")


def prepare_decode(globs: Globals, position_id: int | None = None) -> None:
    """Initialize one autonomous multi-batch request. Only instructions are shared."""
    from .instructions import scheduler

    batch_size = int(globs.logical_batch_size)
    hidden = _require_tensor("hidden_states_backing", globs.hidden_states_backing)
    device = hidden.device
    _require_a100(device)
    _prepare_controls(globs, batch_size, device)

    k_cache = _require_tensor("k_cache", _plain_tensor(globs.k_cache))
    rope_cos = _require_tensor("rope_cos", _plain_tensor(globs.rope_cos))
    rope_sin = _require_tensor("rope_sin", _plain_tensor(globs.rope_sin))
    pos = int(globs.position_ids.max().item()) if position_id is None else int(position_id)
    capacity = min(int(k_cache.shape[2]), int(rope_cos.shape[-2]), int(rope_sin.shape[-2]))
    if not 0 <= pos < capacity:
        raise ValueError(f"position_id {pos} outside KV cache or RoPE tables")

    globs.instructions = scheduler.static_instructions(device, batch_size)
    globs.mk_barriers = torch.zeros(
        MK_BANKED_BARRIER_SHAPE, dtype=torch.int32, device=device
    )
    globs.decode_state = torch.tensor((pos, 0, 1), dtype=torch.int32, device=device)


def _launch_args(globs: Globals) -> tuple:
    globs.validate_padded_storage()
    batch_size = int(globs.logical_batch_size)
    hidden = _require_tensor("hidden_states_backing", globs.hidden_states_backing)
    device = hidden.device
    _require_a100(device)
    _prepare_controls(globs, batch_size, device)

    instructions = _require_tensor("instructions", globs.instructions)
    if (
        instructions.dtype != torch.int32
        or instructions.ndim != 3
        or tuple(instructions.shape[::2]) != (A100_SM_COUNT, 32)
    ):
        raise ValueError("Globals.instructions must be int32 [108, queue, 32]")

    mk_barriers = _require_tensor("mk_barriers", globs.mk_barriers)
    if mk_barriers.shape == MK_BARRIER_SHAPE:
        mk_barriers.zero_()
        decode_state = _unused_state(device)
        host_position = 0
    elif mk_barriers.shape == MK_BANKED_BARRIER_SHAPE:
        from .instructions import scheduler

        if instructions is not scheduler.static_instructions(device, batch_size):
            raise ValueError(
                "autonomous decode requires the complete cached instruction table"
            )
        decode_state = _require_tensor("decode_state", globs.decode_state)
        if decode_state.dtype != torch.int32 or decode_state.shape != (3,):
            raise ValueError("Globals.decode_state must be int32 with shape (3,)")
        host_position = -1
    else:
        raise ValueError(
            f"mk_barriers must use legacy {MK_BARRIER_SHAPE} or banked {MK_BANKED_BARRIER_SHAPE}"
        )

    k_cache = _require_tensor("k_cache_decode", globs.k_cache_decode)
    v_cache = _require_tensor("v_cache_decode", globs.v_cache_decode)
    max_seq_len = k_cache.shape[-2]
    rope_cos = _require_tensor("rope_cos", globs.rope_cos)
    rope_sin = _require_tensor("rope_sin", globs.rope_sin)
    if min(rope_cos.shape[-2], rope_sin.shape[-2]) < max_seq_len:
        raise ValueError("RoPE tables must cover the decode KV sequence capacity")
    # Flatten batch and head without copying the head-major decode cache.
    k_cache_4d = k_cache.flatten(1, 2)
    v_cache_4d = v_cache.flatten(1, 2)

    stream = torch.cuda.current_stream(device)
    weights = globs.prepare_projection_weights(stream)
    return (
        instructions,
        hidden,
        _require_tensor("q_post_rope_backing", globs.q_post_rope_backing),
        k_cache_4d,
        v_cache_4d,
        _require_tensor("attn_out_backing", globs.attn_out_backing),
        _require_tensor("silu_out_backing", globs.silu_out_backing),
        _require_tensor("logits_backing", globs.logits_backing),
        _require_tensor("attn_rms_out_backing", globs.attn_rms_out_backing),
        _require_tensor("mlp_rms_out_backing", globs.mlp_rms_out_backing),
        _require_tensor("lm_head_rms_out_backing", globs.lm_head_rms_out_backing),
        _require_tensor("down_partials", globs.down_partials),
        _require_tensor("attn_norm_weights", _plain_tensor(globs.attn_norm_weights)),
        weights["qkv_weights"],
        rope_cos,
        rope_sin,
        weights["o_proj_weights"],
        _require_tensor("mlp_norm_weights", _plain_tensor(globs.mlp_norm_weights)),
        weights["shared_expert_up_proj_weights"],
        weights["shared_expert_gate_proj_weights"],
        weights["shared_expert_down_proj_weights"],
        _require_tensor(
            "lm_head_norm_weights", _plain_tensor(globs.lm_head_norm_weights)
        ),
        weights["lm_head_weights"],
        globs.qkv_bias,
        weights["router_gate_weights"],
        weights["expert_gate_up_proj_weights"],
        weights["expert_down_proj_weights"],
        globs.router_logits_buf,
        globs.shared_scale,
        globs.expert_indices,
        globs.expert_weights,
        globs.route_table,
        globs.expert_silu_packed,
        globs.routed_out_partials,
        globs.shared_out,
        mk_barriers,
        decode_state,
        host_position,
        globs.position_ids,
        globs.active_mask,
        batch_size,
        max_seq_len,
        1.0 / math.sqrt(QwenMoeConfig.head_dim),
        float(QwenMoeConfig.rms_norm_eps),
    )


def call_mk(globs: Globals, mk: Any) -> None:
    """Launch a prepared or explicit stream, or bind a new production request."""
    if (
        isinstance(mk, _RequestKernel)
        and globs.decode_state is None
        and (
            globs.instructions is None
            or (
                globs.instructions.ndim == 3
                and globs.instructions.shape == (A100_SM_COUNT, _FULL_QUEUE_SLOTS, 32)
            )
        )
    ):
        mk.step(globs)
        return
    args = _launch_args(globs)
    device = globs.hidden_states_backing.device
    with torch.cuda.device(device):
        mk(*args, stream=torch.cuda.current_stream(device))


def call_mk_greedy(
    globs: Globals, mk: _RequestKernel, output_tokens: torch.Tensor, prompt_len: int, ntok: int
) -> None:
    """Run the complete greedy decode window with one persistent grid."""
    if ntok == 0:
        return
    mk.bind(globs)
    with torch.cuda.device(mk.device):
        shape = (mk.args[0].shape[0], BATCH_CAPACITY)
        mk.native(
            *mk.args,
            stream=torch.cuda.current_stream(mk.device),
            embed_tokens=globs.embed_tokens,
            output_tokens=output_tokens,
            argmax_vals=torch.empty(shape, dtype=torch.float32, device=mk.device),
            argmax_idxs=torch.empty(shape, dtype=torch.int32, device=mk.device),
            step_sync=torch.empty(1, dtype=torch.int32, device=mk.device),
            prompt_len=prompt_len,
            num_steps=ntok,
        )


__all__ = ["call_mk", "call_mk_greedy", "get_mk", "prepare_decode"]
