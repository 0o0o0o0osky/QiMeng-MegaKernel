"""Shared CUDA C++20 prefill loader, weight cache, and dense/MoE dispatch helpers."""
from __future__ import annotations

import copy
import importlib.util
import sysconfig
from collections import OrderedDict
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Any

import torch

_PREFILL_MODULE_NAME = "qimeng_llm_prefill_kernel"

# Bounded 1-entry cache across LLMs: avoids reloading safetensors on repeated
# calls for the active model while releasing VRAM immediately on model switch.
_DISK_WEIGHTS_CACHE: OrderedDict[
    tuple[str, str, str, str], tuple[dict[str, Any], dict[str, torch.Tensor]]
] = OrderedDict()
_DISK_WEIGHTS_CACHE_MAXSIZE = 1
_TOKENIZER_CACHE: OrderedDict[tuple[str, bool], Any] = OrderedDict()
_TOKENIZER_CACHE_MAXSIZE = 4


def clear_disk_weights_cache() -> None:
    """Release cached disk weights."""
    _DISK_WEIGHTS_CACHE.clear()


def load_or_get_tokenizer(load_path: str, *, local_files_only: bool = False) -> Any:
    """Cache AutoTokenizer instances to avoid ~300ms JSON reload on every prefill."""
    resolved = str(Path(load_path).resolve()) if local_files_only and Path(load_path).exists() else load_path
    key = (resolved, bool(local_files_only))
    cached = _TOKENIZER_CACHE.get(key)
    if cached is not None:
        _TOKENIZER_CACHE.move_to_end(key)
        return cached
    from transformers import AutoTokenizer

    kw = {"local_files_only": True} if local_files_only else {}
    tok = AutoTokenizer.from_pretrained(load_path, **kw)
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"
    _TOKENIZER_CACHE[key] = tok
    while len(_TOKENIZER_CACHE) > _TOKENIZER_CACHE_MAXSIZE:
        _TOKENIZER_CACHE.popitem(last=False)
    return tok


def load_or_get_disk_weights(
    loader_fn: Callable[..., tuple[dict[str, Any], dict[str, torch.Tensor]]],
    disk_path: str,
    *,
    device: torch.device,
    dtype: torch.dtype,
    loader_tag: str = "",
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    """Load stacked weights from disk once and reuse across repeated prefill calls."""
    tag = loader_tag or f"{loader_fn.__module__}.{loader_fn.__qualname__}"
    key = (tag, str(Path(disk_path).resolve()), str(device), str(dtype))
    cached = _DISK_WEIGHTS_CACHE.get(key)
    if cached is not None:
        _DISK_WEIGHTS_CACHE.move_to_end(key)
        cfg, w = cached
        return copy.deepcopy(cfg), dict(w)
    # Evict prior model before allocating the next one so multi-model suites stay within VRAM.
    while len(_DISK_WEIGHTS_CACHE) >= _DISK_WEIGHTS_CACHE_MAXSIZE:
        _DISK_WEIGHTS_CACHE.popitem(last=False)
        if device.type == "cuda":
            torch.cuda.empty_cache()
    with torch.inference_mode(False), torch.no_grad():
        cfg, w = loader_fn(disk_path, device=device, dtype=dtype)
    _DISK_WEIGHTS_CACHE[key] = (copy.deepcopy(cfg), dict(w))
    return copy.deepcopy(cfg), dict(w)


@lru_cache(maxsize=1)
def get_prefill_kernel():
    """Load the shared prebuilt CUDA prefill extension if available."""
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
    dso = (
        Path(__file__).resolve().parent
        / "prefill_kernel"
        / f"{_PREFILL_MODULE_NAME}{ext_suffix}"
    )
    if not dso.is_file():
        return None
    spec = importlib.util.spec_from_file_location(_PREFILL_MODULE_NAME, dso)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "prefill_forward", None)):
        return None
    return module


_REQUIRED_MOE_WEIGHT_ATTRS = (
    "router_weights",
    "shared_expert_gate_proj_weights",
    "shared_expert_up_proj_weights",
    "shared_expert_down_proj_weights",
    "shared_expert_gate_weights",
    "expert_gate_up_proj_weights",
    "expert_down_proj_weights",
)


def _is_arch_compatible(kernel: Any, device: torch.device) -> bool:
    """Verify the loaded prefill extension matches the target CUDA device architecture."""
    gpu_target = getattr(kernel, "GPU_TARGET", None)
    if gpu_target is None:
        return False
    try:
        major, minor = torch.cuda.get_device_capability(device)
    except Exception:
        return False
    if gpu_target == "H100":
        return (major, minor) == (9, 0)
    if gpu_target == "A100":
        return major >= 8
    return False


def can_use_dense_cuda_prefill(
    globs: Any,
    device: torch.device,
    *,
    head_dim: int,
) -> bool:
    """Check whether the shared dense CUDA prefill path can execute for globs."""
    if device.type != "cuda":
        return False
    kernel = get_prefill_kernel()
    if kernel is None or not _is_arch_compatible(kernel, device):
        return False
    if globs.hidden_states_seq.dtype != torch.bfloat16:
        return False
    if globs.k_cache.dtype != torch.bfloat16 or globs.v_cache.dtype != torch.bfloat16:
        return False
    if head_dim not in (64, 128):
        return False
    q_norm = getattr(globs, "q_norm_weights", None)
    k_norm = getattr(globs, "k_norm_weights", None)
    if (q_norm is None) != (k_norm is None):
        return False
    return True


def run_dense_cuda_prefill(
    globs: Any,
    prompt_lens: torch.Tensor,
    *,
    rms_norm_eps: float,
) -> None:
    """Execute all dense transformer layers + last-token gather/RMSNorm/LMHead in C++/CUDA."""
    kernel = get_prefill_kernel()
    if kernel is None:
        raise RuntimeError(f"CUDA prefill extension {_PREFILL_MODULE_NAME} is not built")

    hs = globs.hidden_states_seq
    if hs.ndim == 2:
        batch_size, seq_len, hidden_size = 1, int(hs.shape[0]), int(hs.shape[1])
    else:
        batch_size, seq_len, hidden_size = int(hs.shape[0]), int(hs.shape[1]), int(hs.shape[2])
    total_tokens = batch_size * seq_len
    intermediate_size = int(globs.up_proj_weights.shape[1])
    qkv_dim = int(globs.qkv_weights.shape[1])
    up_width = max(intermediate_size, qkv_dim, hidden_size)
    device = hs.device
    dtype = hs.dtype

    prefill_q = globs.prefill_q_seq
    if prefill_q is None or prefill_q.dtype != dtype or not prefill_q.is_contiguous():
        head_dim = int(globs.k_cache.shape[-1])
        n_heads = int(globs.o_proj_weights.shape[-1]) // head_dim
        q_shape = (seq_len, n_heads, head_dim) if hs.ndim == 2 else (batch_size, seq_len, n_heads, head_dim)
        prefill_q = torch.empty(q_shape, device=device, dtype=dtype)

    scratch_norm = torch.empty((total_tokens, hidden_size), device=device, dtype=dtype)
    scratch_gate = torch.empty((total_tokens, intermediate_size), device=device, dtype=dtype)
    scratch_up = torch.empty((total_tokens, up_width), device=device, dtype=dtype)

    k_cache_decode = getattr(globs, "k_cache_decode", None)
    v_cache_decode = getattr(globs, "v_cache_decode", None)
    qkv_bias = getattr(globs, "qkv_bias", None)
    if qkv_bias is not None:
        qkv_bias = qkv_bias.to(device=device, dtype=dtype).contiguous()
    q_norm_w = getattr(globs, "q_norm_weights", None)
    k_norm_w = getattr(globs, "k_norm_weights", None)
    if (q_norm_w is None) != (k_norm_w is None):
        raise ValueError("prefill_forward requires both q_norm_weights and k_norm_weights or neither")
    if q_norm_w is not None and k_norm_w is not None:
        q_norm_w = q_norm_w.to(device=device, dtype=dtype).contiguous()
        k_norm_w = k_norm_w.to(device=device, dtype=dtype).contiguous()

    pl_i64 = prompt_lens.to(device=device, dtype=torch.long).contiguous()

    kernel.prefill_forward(
        globs.hidden_states_seq,
        prefill_q,
        globs.k_cache,
        globs.v_cache,
        k_cache_decode,
        v_cache_decode,
        globs.hidden_states,
        globs.logits,
        pl_i64,
        globs.attn_norm_weights,
        globs.qkv_weights,
        globs.o_proj_weights,
        globs.mlp_norm_weights,
        globs.up_proj_weights,
        globs.gate_proj_weights,
        globs.down_proj_weights,
        globs.lm_head_norm_weights,
        globs.lm_head_weights,
        globs.rope_cos,
        globs.rope_sin,
        scratch_norm,
        scratch_gate,
        scratch_up,
        float(rms_norm_eps),
        qkv_bias,
        q_norm_w,
        k_norm_w,
    )


def can_use_moe_cuda_prefill(
    globs: Any,
    device: torch.device,
    *,
    head_dim: int,
) -> bool:
    """Check whether the shared+routed MoE CUDA prefill path can execute for globs.

    Returns False when unsupported features are present: `prefill_moe_forward` requires
    sigmoid-gated shared-expert weights and does not support QK-Norm.
    """
    if device.type != "cuda":
        return False
    kernel = get_prefill_kernel()
    if kernel is None or not callable(getattr(kernel, "prefill_moe_forward", None)):
        return False
    if not _is_arch_compatible(kernel, device):
        return False
    if not bool(getattr(kernel, "HAS_GROUPED_MM", False)):
        return False
    if globs.hidden_states_seq.dtype != torch.bfloat16:
        return False
    if globs.k_cache.dtype != torch.bfloat16 or globs.v_cache.dtype != torch.bfloat16:
        return False
    if head_dim not in (64, 128):
        return False
    if getattr(globs, "q_norm_weights", None) is not None or getattr(globs, "k_norm_weights", None) is not None:
        return False
    for attr in _REQUIRED_MOE_WEIGHT_ATTRS:
        if getattr(globs, attr, None) is None:
            return False
    return True


def run_moe_cuda_prefill(
    globs: Any,
    prompt_lens: torch.Tensor,
    *,
    top_k: int,
    norm_topk_prob: bool,
    rms_norm_eps: float,
) -> None:
    """Execute all Shared+Routed MoE layers + last-token gather/RMSNorm/LMHead in C++/CUDA."""
    kernel = get_prefill_kernel()
    if kernel is None or not callable(getattr(kernel, "prefill_moe_forward", None)):
        raise RuntimeError(f"CUDA MoE prefill extension {_PREFILL_MODULE_NAME} is not built")
    if not bool(getattr(kernel, "HAS_GROUPED_MM", False)):
        raise RuntimeError(
            "prefill_moe_forward was compiled without ATen grouped_mm support; "
            "refusing to enter per-layer host-sync fallback in production"
        )
    if getattr(globs, "q_norm_weights", None) is not None or getattr(globs, "k_norm_weights", None) is not None:
        raise ValueError("prefill_moe_forward does not support QK-Norm weights; use the PyTorch fallback or add a dedicated family header")
    missing = [attr for attr in _REQUIRED_MOE_WEIGHT_ATTRS if getattr(globs, attr, None) is None]
    if missing:
        raise ValueError(f"prefill_moe_forward requires shared+routed MoE weights; missing: {', '.join(missing)}")

    hs = globs.hidden_states_seq
    seq_len = int(hs.shape[0]) if hs.ndim == 2 else int(hs.shape[1])
    batch_size = 1 if hs.ndim == 2 else int(hs.shape[0])
    device = hs.device
    dtype = hs.dtype
    head_dim = int(globs.k_cache.shape[-1])
    n_heads = int(globs.o_proj_weights.shape[-1]) // head_dim
    q_shape = (seq_len, n_heads, head_dim) if hs.ndim == 2 else (batch_size, seq_len, n_heads, head_dim)
    prefill_q = torch.empty(q_shape, device=device, dtype=dtype)

    qkv_bias = getattr(globs, "qkv_bias", None)
    if qkv_bias is not None:
        qkv_bias = qkv_bias.to(device=device, dtype=dtype).contiguous()
    pl_i64 = prompt_lens.to(device=device, dtype=torch.long).contiguous()

    kernel.prefill_moe_forward(
        globs.hidden_states_seq,
        prefill_q,
        globs.k_cache,
        globs.v_cache,
        globs.hidden_states,
        globs.logits,
        pl_i64,
        globs.attn_norm_weights,
        globs.qkv_weights,
        qkv_bias,
        globs.o_proj_weights,
        globs.mlp_norm_weights,
        globs.router_weights,
        globs.shared_expert_gate_proj_weights,
        globs.shared_expert_up_proj_weights,
        globs.shared_expert_down_proj_weights,
        globs.shared_expert_gate_weights,
        globs.expert_gate_up_proj_weights,
        globs.expert_down_proj_weights,
        globs.lm_head_norm_weights,
        globs.lm_head_weights,
        globs.rope_cos,
        globs.rope_sin,
        getattr(globs, "routed_out", None) if batch_size == 1 else None,
        getattr(globs, "shared_out", None) if batch_size == 1 else None,
        getattr(globs, "expert_indices", None) if batch_size == 1 else None,
        getattr(globs, "expert_weights", None) if batch_size == 1 else None,
        int(top_k),
        bool(norm_topk_prob),
        float(rms_norm_eps),
    )
    k_cache_decode = getattr(globs, "k_cache_decode", None)
    v_cache_decode = getattr(globs, "v_cache_decode", None)
    if k_cache_decode is not None and v_cache_decode is not None:
        k_cache_decode[:, :batch_size, :, :seq_len, :].copy_(
            globs.k_cache[:, :batch_size, :seq_len, :, :].permute(0, 1, 3, 2, 4)
        )
        v_cache_decode[:, :batch_size, :, :seq_len, :].copy_(
            globs.v_cache[:, :batch_size, :seq_len, :, :].permute(0, 1, 3, 2, 4)
        )
