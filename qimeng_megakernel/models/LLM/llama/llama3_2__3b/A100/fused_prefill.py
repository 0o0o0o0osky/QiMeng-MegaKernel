"""Fused prefill for the Llama 3.2 3B A100 decode routes."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import torch

from qimeng_megakernel.models.LLM import cuda_prefill
from qimeng_megakernel.models.LLM.prefill import InferenceConfig, PrefillOutput
from qimeng_megakernel.models.LLM.llama.preprocess import _interleave_k_cache
from qimeng_megakernel.models.LLM.llama import load_weights as llama_load_weights
from .multi_batch.decode_schedule.globs import (
    BATCH_CAPACITY,
    DOWN_SPLIT_K,
    MAX_BATCH_SIZE,
    MK_BARRIER_SHAPE,
    Globals as MultiBatchGlobals,
)
from .multi_batch.decode_schedule.fused import layer_scheduler as multi_batch_fused
from qimeng_megakernel.models.LLM.llama.llama3_2__3b.A100.single_batch.decode_schedule.globs import Globals
from qimeng_megakernel.models.LLM.llama.llama3_2__3b.A100.single_batch.decode_schedule.model_config import (
    A100_SM_COUNT,
    BARRIER_ROWS,
    LlamaConfig,
)
from qimeng_megakernel.models.LLM.llama.llama3_2__3b.A100.single_batch.decode_schedule.fused import layer_scheduler as fused_layer
from qimeng_megakernel.models.LLM.llama.llama3_2__3b.A100.single_batch.decode_schedule.fused import operations as fused_ops


def _trace_memory(phase: str, device: torch.device) -> None:
    """Print GPU allocated/peak when LLAMA_TRACE_MEMORY=1 (debug OOM)."""
    if os.environ.get("LLAMA_TRACE_MEMORY", "").strip() not in ("1", "true", "yes"):
        return
    if not torch.cuda.is_available() or device.type != "cuda":
        return
    try:
        torch.cuda.synchronize(device)
        alloc = torch.cuda.memory_allocated(device) / 1024**2
        peak = torch.cuda.max_memory_allocated(device) / 1024**2
        total = torch.cuda.get_device_properties(device).total_memory / 1024**2
        print(
            f"[3B prefill memory] {phase}: allocated={alloc:.2f} MiB  peak={peak:.2f} MiB  total={total:.2f} MiB",
            flush=True,
        )
    except Exception as e:
        print(f"[3B prefill memory] {phase}: {e}", flush=True)


def _build_globs_for_prefill_from_weights(
    weights: dict[str, torch.Tensor],
    config: dict[str, Any],
    prompt_len: int,
    device: torch.device,
    dtype: torch.dtype,
    max_new_tokens: int | None = None,
    *,
    batch_size: int = 1,
) -> Globals | MultiBatchGlobals:
    """Allocate the A100 state for the selected decode route."""
    LlamaConfig.update_from_dict(config)
    nlayers = config["num_hidden_layers"]
    nheads = config["num_attention_heads"]
    nkv = config.get("num_key_value_heads", nheads)
    head_dim = config.get("head_dim") or (config["hidden_size"] // nheads)
    hidden_size = config["hidden_size"]
    intermediate_size = config["intermediate_size"]
    vocab_size = config["vocab_size"]

    kv_seq_len = prompt_len + (max_new_tokens or 0)
    state = dict(
        position_id=0,
        qkv_weights=weights["qkv_weights"].contiguous(),
        o_proj_weights=weights["o_proj_weights"].contiguous(),
        attn_norm_weights=weights["attn_norm_weights"].contiguous(),
        mlp_norm_weights=weights["mlp_norm_weights"].contiguous(),
        up_proj_weights=weights["up_proj_weights"].contiguous(),
        gate_proj_weights=weights["gate_proj_weights"].contiguous(),
        down_proj_weights=weights["down_proj_weights"].contiguous(),
        lm_head_norm_weights=weights["lm_head_norm_weights"].contiguous(),
        lm_head_weights=weights["lm_head_weights"].contiguous(),
        rope_cos=weights["rope_cos"].contiguous(),
        rope_sin=weights["rope_sin"].contiguous(),
    )
    if batch_size > 1:
        def backing(width: int) -> torch.Tensor:
            return torch.zeros((BATCH_CAPACITY, width), device=device, dtype=dtype)

        buffers = {
            "hidden_states": backing(hidden_size),
            "q_post_rope": backing(hidden_size),
            "attn_out": backing(hidden_size),
            "silu_out": backing(intermediate_size),
            "logits": backing(vocab_size),
            "attn_rms_out": backing(hidden_size),
            "mlp_rms_out": backing(hidden_size),
            "lm_head_rms_out": backing(hidden_size),
        }
        kv_shape = (nlayers, batch_size, kv_seq_len, nkv, head_dim)
        decode_shape = (nlayers, BATCH_CAPACITY, nkv, kv_seq_len, head_dim)
        partial_shape = (batch_size, nheads, A100_SM_COUNT)
        return MultiBatchGlobals(
            **state,
            **{name: tensor[:batch_size] for name, tensor in buffers.items()},
            **{f"{name}_backing": tensor for name, tensor in buffers.items()},
            logical_batch_size=batch_size,
            k_cache=torch.zeros(kv_shape, device=device, dtype=dtype),
            v_cache=torch.zeros(kv_shape, device=device, dtype=dtype),
            k_cache_decode=torch.zeros(decode_shape, device=device, dtype=dtype),
            v_cache_decode=torch.zeros(decode_shape, device=device, dtype=dtype),
            attn_out_intermediates=torch.zeros((*partial_shape, head_dim), device=device, dtype=torch.float32),
            attn_lse_intermediates=torch.zeros(partial_shape, device=device, dtype=torch.float32),
            attn_partial_valid=torch.zeros(partial_shape, device=device, dtype=torch.bool),
            down_partials=torch.zeros(
                (DOWN_SPLIT_K, BATCH_CAPACITY, hidden_size), device=device, dtype=torch.float32
            ),
            barriers=torch.zeros(
                (nlayers, BARRIER_ROWS, batch_size * (nheads + 2 * nkv)),
                device=device,
                dtype=torch.int32,
            ),
            mk_barriers=torch.zeros(MK_BARRIER_SHAPE, device=device, dtype=torch.int32),
            hidden_states_seq=torch.empty((batch_size, prompt_len, hidden_size), device=device, dtype=dtype),
            prefill_q_seq=torch.empty((batch_size, prompt_len, nheads, head_dim), device=device, dtype=dtype),
        )

    k_cache = torch.zeros(
        (nlayers, 1, kv_seq_len, nkv, head_dim),
        device=device,
        dtype=dtype,
    )
    k_cache = _interleave_k_cache(k_cache, head_dim).contiguous()
    v_cache = torch.zeros(
        (nlayers, 1, kv_seq_len, nkv, head_dim),
        device=device,
        dtype=dtype,
    ).contiguous()

    def buf(s, dt=dtype):
        return torch.zeros(s, device=device, dtype=dt)

    def buf32(s):
        return torch.zeros(s, device=device, dtype=torch.float32)

    return Globals(
        **state,
        k_cache=k_cache,
        v_cache=v_cache,
        hidden_states=buf(hidden_size),
        q_post_rope=buf(hidden_size),
        attn_out=buf(hidden_size),
        attn_out_intermediates=buf32(
            [nheads, A100_SM_COUNT, head_dim]
        ),
        attn_lse_intermediates=buf32([nheads, A100_SM_COUNT]),
        silu_out=buf(intermediate_size),
        logits=buf(vocab_size),
        barriers=torch.zeros(
            [nlayers, BARRIER_ROWS, nheads + nkv * 2],
            dtype=torch.int32,
            device=device,
        ),
        hidden_states_seq=torch.zeros((prompt_len, hidden_size), device=device, dtype=dtype),
        prefill_q_seq=torch.zeros((prompt_len, nheads, head_dim), device=device, dtype=dtype),
        attn_out_seq=torch.zeros((prompt_len, nheads * head_dim), device=device, dtype=dtype),
    )


def _can_load_from_disk(model_path: str) -> bool:
    p = Path(model_path)
    return p.exists() and (p / "config.json").exists()


def _resolve_hf_id_to_cache_path(model_id: str) -> str | None:
    if _can_load_from_disk(model_id):
        return model_id
    try:
        from huggingface_hub import snapshot_download
        return snapshot_download(model_id, local_files_only=True)
    except Exception:
        return None


_HF_LOAD_FAIL_HINT = (
    "Use a local model path: --model /path/to/model (directory with config.json and safetensors). "
    "Add a mapping in qimeng_megakernel/models/LLM/registry.local.json if needed."
)


@torch.inference_mode()
def run_fused_prefill(
    config: InferenceConfig,
    prompts: list[str],
    *,
    loaded_model: Any = None,
    tokenizer: Any = None,
    hardware: str = "A100",
    max_new_tokens: int | None = None,
    trace_memory: bool = False,
) -> PrefillOutput:
    """Run fused prefill and allocate the layout expected by A100 decode."""
    from qimeng_megakernel.models.LLM.prefill import _dtype_from_str

    torch.cuda.set_device(config.device)
    device = torch.device(config.device)

    # Use the same local checkpoint for the tokenizer and weights when available.
    model_path = config.model
    if not _can_load_from_disk(model_path):
        model_path = _resolve_hf_id_to_cache_path(config.model)
    disk_path = model_path if (model_path and _can_load_from_disk(model_path)) else None

    if tokenizer is None:
        load_path = disk_path if disk_path is not None else config.model
        tokenizer = cuda_prefill.load_or_get_tokenizer(
            load_path, local_files_only=disk_path is not None
        )
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    tok = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=config.max_input_len is not None,
        max_length=config.max_input_len,
        add_special_tokens=config.add_special_tokens,
    )
    input_ids = tok["input_ids"].to(device)
    attention_mask = tok["attention_mask"].to(device)

    batch_size, prompt_len = input_ids.shape[0], input_ids.shape[1]
    if not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise NotImplementedError(
            f"A100 fused prefill supports batch_size in [1, {MAX_BATCH_SIZE}], got {batch_size}"
        )

    dtype = _dtype_from_str(config.torch_dtype)
    if dtype == "auto":
        dtype = torch.bfloat16
    if disk_path is not None:
        config_dict, weights = cuda_prefill.load_or_get_disk_weights(
            llama_load_weights.load_llama_weights_from_disk,
            disk_path,
            device=device,
            dtype=dtype,
        )
    else:
        from qimeng_megakernel.models.LLM.prefill import get_or_load_hf_model
        from qimeng_megakernel.models.LLM.llama.preprocess import _stack_llama_weights_from_hf
        try:
            model = get_or_load_hf_model(config.model, device=config.device, torch_dtype=dtype)
        except Exception as e:
            raise ValueError(
                "Failed to load model '%s' from HuggingFace: %s. %s"
                % (config.model, e, _HF_LOAD_FAIL_HINT)
            ) from e
        weights = _stack_llama_weights_from_hf(model)
        weights["embed_tokens"] = model.model.embed_tokens.weight.detach().clone()
        config_dict = {k: getattr(model.config, k, None) for k in (
            "num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads",
            "num_key_value_heads", "vocab_size", "rms_norm_eps", "head_dim"
        )}
        config_dict = {k: v for k, v in config_dict.items() if v is not None}
        if "head_dim" not in config_dict:
            config_dict["head_dim"] = config_dict["hidden_size"] // config_dict["num_attention_heads"]
        del model
        torch.cuda.empty_cache()

    _trace_memory("after load_weights", device)
    globs = _build_globs_for_prefill_from_weights(
        weights, config_dict, prompt_len, device, dtype, max_new_tokens=max_new_tokens,
        batch_size=batch_size,
    )
    globs.embed_tokens = weights["embed_tokens"]
    globs.hidden_states_seq.copy_(
        weights["embed_tokens"][input_ids.squeeze(0)].to(globs.hidden_states_seq.dtype)
    )

    prompt_lens = attention_mask.sum(dim=-1)
    if cuda_prefill.can_use_dense_cuda_prefill(globs, device, head_dim=LlamaConfig.head_dim):
        cuda_prefill.run_dense_cuda_prefill(
            globs, prompt_lens, rms_norm_eps=LlamaConfig.rms_norm_eps
        )
    elif isinstance(globs, MultiBatchGlobals):
        multi_batch_fused.run_fused_prefill(globs, prompt_lens)
        globs.k_cache_decode[:, :batch_size].copy_(globs.k_cache.permute(0, 1, 3, 2, 4))
        globs.v_cache_decode[:, :batch_size].copy_(globs.v_cache.permute(0, 1, 3, 2, 4))
    else:
        for layer_idx in range(LlamaConfig.num_hidden_layers):
            fused_layer.run_fused_prefill_layer(globs, layer_idx, prompt_len)

        globs.hidden_states.copy_(globs.hidden_states_seq[prompt_len - 1].to(globs.hidden_states.dtype))
        fused_ops.fused_rms_lmhead_gemv(globs)

    kv_seq_len_before = prompt_lens.to(dtype=torch.long)
    pos_id_token_1 = kv_seq_len_before.unsqueeze(1)
    kv_seq_len_after = kv_seq_len_before + 1
    past_key_values = (globs.k_cache, globs.v_cache)
    if isinstance(globs, MultiBatchGlobals):
        globs.position_id = int(kv_seq_len_before.max().item())
        globs.position_ids = kv_seq_len_before.clone()
        globs.kv_lengths = kv_seq_len_after.clone()
        globs.active_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
        globs.eos_reached = torch.zeros_like(globs.active_mask)
        globs.last_generated_tokens = torch.zeros_like(globs.position_ids)
        globs.eos_token_id = tokenizer.eos_token_id
        logits = globs.logits.unsqueeze(1)
        first_gen_token = globs.logits.argmax(dim=-1, keepdim=True)
    else:
        logits = globs.logits.unsqueeze(0).unsqueeze(0)
        first_gen_token = torch.argmax(globs.logits, dim=-1).unsqueeze(0).unsqueeze(-1)

    return PrefillOutput(
        input_ids=input_ids,
        attention_mask=attention_mask,
        prompt_lens=prompt_lens,
        logits=logits,
        past_key_values=past_key_values,
        first_gen_token=first_gen_token,
        pos_id_token_1=pos_id_token_1,
        kv_seq_len_before=kv_seq_len_before,
        kv_seq_len_after=kv_seq_len_after,
        globs=globs,
    )
