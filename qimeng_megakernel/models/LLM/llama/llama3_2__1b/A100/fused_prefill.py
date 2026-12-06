"""A100 (Ampere) fused prefill for Llama-3.2-1B (single-batch & multi-batch)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from qimeng_megakernel.models.LLM import cuda_prefill
from qimeng_megakernel.models.LLM.llama import load_weights as llama_load_weights
from qimeng_megakernel.models.LLM.llama.llama3_2__1b.A100.multi_batch.decode_schedule.globs import (
    BATCH_CAPACITY,
    MAX_BATCH_SIZE,
    Globals as MultiBatchGlobals,
)
from qimeng_megakernel.models.LLM.llama.llama3_2__1b.A100.single_batch.decode_schedule.fused import (
    layer_scheduler as fused_layer,
    operations as fused_ops,
)
from qimeng_megakernel.models.LLM.llama.llama3_2__1b.A100.single_batch.decode_schedule.globs import (
    Globals as SingleBatchGlobals,
)
from qimeng_megakernel.models.LLM.llama.llama3_2__1b.A100.single_batch.decode_schedule.model_config import (
    LlamaConfig,
)
from qimeng_megakernel.models.LLM.llama.preprocess import _stack_llama_weights_from_hf
from qimeng_megakernel.models.LLM.prefill import InferenceConfig, PrefillOutput

_DISK_WEIGHTS_CACHE = cuda_prefill._DISK_WEIGHTS_CACHE
_MB_INSTRUCTIONS_CACHE: dict[tuple[Any, ...], torch.Tensor] = {}


def clear_prefill_caches() -> None:
    cuda_prefill.clear_disk_weights_cache()
    _MB_INSTRUCTIONS_CACHE.clear()


def _get_prefill_kernel():
    return cuda_prefill.get_prefill_kernel()


def _load_or_get_disk_weights(
    disk_path: str, device: torch.device, dtype: torch.dtype
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    return cuda_prefill.load_or_get_disk_weights(
        llama_load_weights.load_llama_weights_from_disk,
        disk_path,
        device=device,
        dtype=dtype,
    )


def _extract_weights_and_config_from_hf(
    model: Any, *, device: torch.device, dtype: torch.dtype
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    with torch.inference_mode(False), torch.no_grad():
        raw_weights = _stack_llama_weights_from_hf(model)
        weights: dict[str, torch.Tensor] = {}
        for name, tensor in raw_weights.items():
            target_dtype = torch.float32 if name in ("rope_cos", "rope_sin") else dtype
            t = tensor.detach()
            if t.is_inference() or t.device != device or t.dtype != target_dtype:
                t = t.to(device=device, dtype=target_dtype).clone()
            weights[name] = t.contiguous()
        weights["embed_tokens"] = (
            model.model.embed_tokens.weight.detach().to(device=device, dtype=dtype).clone().contiguous()
        )
    keys = (
        "num_hidden_layers", "hidden_size", "intermediate_size", "num_attention_heads",
        "num_key_value_heads", "vocab_size", "rms_norm_eps", "head_dim",
        "rope_theta", "rope_scaling", "max_position_embeddings",
    )
    cfg = {k: v for k in keys if (v := getattr(model.config, k, None)) is not None}
    cfg.setdefault("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"])
    return cfg, weights


def _build_globs_for_prefill_from_weights(
    weights: dict[str, torch.Tensor],
    config: dict[str, Any],
    prompt_len: int,
    device: torch.device,
    dtype: torch.dtype,
    max_new_tokens: int | None = None,
    *,
    batch_size: int = 1,
) -> SingleBatchGlobals | MultiBatchGlobals:
    if batch_size < 1 or batch_size > MAX_BATCH_SIZE:
        raise NotImplementedError(
            f"A100 fused prefill supports batch_size in [1, {MAX_BATCH_SIZE}], got {batch_size}"
        )
    LlamaConfig.update_from_dict(config)
    nlayers = config["num_hidden_layers"]
    nheads = config["num_attention_heads"]
    nkv = config.get("num_key_value_heads", nheads)
    head_dim = config.get("head_dim") or (config["hidden_size"] // nheads)
    hidden_size = config["hidden_size"]
    intermediate_size = config["intermediate_size"]
    vocab_size = config["vocab_size"]
    kv_seq_len = prompt_len + max(int(max_new_tokens or 0), 0)

    sm_count = (
        torch.cuda.get_device_properties(device).multi_processor_count
        if getattr(device, "type", None) == "cuda"
        else 1
    )
    max_attn = min(sm_count, 108)

    def buf(shape, dt=dtype):
        return torch.zeros(shape, device=device, dtype=dt)

    k_cache = buf((nlayers, batch_size, kv_seq_len, nkv, head_dim))
    v_cache = buf((nlayers, batch_size, kv_seq_len, nkv, head_dim))

    if batch_size == 1:
        GlobalsCls: type[Any] = SingleBatchGlobals
        hidden_states, q_post_rope, attn_out = buf(hidden_size), buf(hidden_size), buf(hidden_size)
        silu_out, logits = buf(intermediate_size), buf(vocab_size)
        attn_int = buf([nheads, max_attn, head_dim], torch.float32)
        attn_lse = buf([nheads, max_attn], torch.float32)
        hidden_states_seq = torch.empty((prompt_len, hidden_size), device=device, dtype=dtype)
        prefill_q_seq = torch.empty((prompt_len, nheads, head_dim), device=device, dtype=dtype)
        globs_kw: dict[str, Any] = {}
    else:
        GlobalsCls = MultiBatchGlobals
        hs_b, q_b, ao_b = (
            buf((BATCH_CAPACITY, hidden_size)),
            buf((BATCH_CAPACITY, hidden_size)),
            buf((BATCH_CAPACITY, hidden_size)),
        )
        silu_b, logits_b = buf((BATCH_CAPACITY, intermediate_size)), buf((BATCH_CAPACITY, vocab_size))
        ar_b, mr_b, lr_b = (
            buf((BATCH_CAPACITY, hidden_size)),
            buf((BATCH_CAPACITY, hidden_size)),
            buf((BATCH_CAPACITY, hidden_size)),
        )
        k_dec = buf((nlayers, BATCH_CAPACITY, nkv, kv_seq_len, head_dim))
        hidden_states, q_post_rope, attn_out = hs_b[:batch_size], q_b[:batch_size], ao_b[:batch_size]
        silu_out, logits = silu_b[:batch_size], logits_b[:batch_size]
        attn_int = buf([batch_size, nheads, max_attn, head_dim], torch.float32)
        attn_lse = buf([batch_size, nheads, max_attn], torch.float32)
        hidden_states_seq = torch.empty((batch_size, prompt_len, hidden_size), device=device, dtype=dtype)
        prefill_q_seq = torch.empty((batch_size, prompt_len, nheads, head_dim), device=device, dtype=dtype)
        globs_kw = {
            "attn_partial_valid": torch.zeros((batch_size, nheads, max_attn), device=device, dtype=torch.bool),
            "attn_rms_out": ar_b[:batch_size],
            "mlp_rms_out": mr_b[:batch_size],
            "lm_head_rms_out": lr_b[:batch_size],
            "logical_batch_size": batch_size,
            "batch_capacity": BATCH_CAPACITY,
            "hidden_states_backing": hs_b,
            "q_post_rope_backing": q_b,
            "attn_out_backing": ao_b,
            "silu_out_backing": silu_b,
            "logits_backing": logits_b,
            "attn_rms_out_backing": ar_b,
            "mlp_rms_out_backing": mr_b,
            "lm_head_rms_out_backing": lr_b,
            "k_cache_decode": k_dec,
            "v_cache_decode": torch.zeros_like(k_dec),
            "down_partials": buf((4, BATCH_CAPACITY, hidden_size), torch.float32),
            "mk_barriers": torch.zeros((nlayers, 10, 48), device=device, dtype=torch.int32),
        }

    globs = GlobalsCls(
        position_id=0,
        k_cache=k_cache,
        v_cache=v_cache,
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
        hidden_states=hidden_states,
        q_post_rope=q_post_rope,
        attn_out=attn_out,
        attn_out_intermediates=attn_int,
        attn_lse_intermediates=attn_lse,
        silu_out=silu_out,
        logits=logits,
        barriers=torch.zeros([nlayers, 10, (nheads + nkv * 2) * batch_size], dtype=torch.int32, device=device),
        hidden_states_seq=hidden_states_seq,
        prefill_q_seq=prefill_q_seq,
        attn_out_seq=None,
        **globs_kw,
    )
    globs.embed_tokens = weights["embed_tokens"]
    if batch_size > 1:
        sched_key = (batch_size, str(device), nlayers, hidden_size, intermediate_size, nheads, nkv, head_dim, vocab_size)
        cached = _MB_INSTRUCTIONS_CACHE.get(sched_key)
        if cached is not None:
            globs.instructions = cached.clone()
        else:
            from qimeng_megakernel.models.LLM.llama.llama3_2__1b.A100.multi_batch.decode_schedule.instructions import (
                scheduler as mb_scheduler,
            )

            mb_scheduler.tensorize_instructions(
                globs, mb_scheduler.build_instruction_queues(globs, batch_size=batch_size)
            )
            _MB_INSTRUCTIONS_CACHE[sched_key] = globs.instructions.clone()
        globs.validate_padded_storage()
    return globs


def _ensure_attn_out_seq(
    globs: SingleBatchGlobals | MultiBatchGlobals, batch_size: int, prompt_len: int
) -> None:
    if globs.attn_out_seq is not None:
        return
    attn_dim = LlamaConfig.num_attention_heads * LlamaConfig.head_dim
    hs = globs.hidden_states_seq
    shape = (prompt_len, attn_dim) if batch_size == 1 and hs.ndim == 2 else (batch_size, prompt_len, attn_dim)
    globs.attn_out_seq = torch.empty(shape, device=hs.device, dtype=hs.dtype)


def _resolve_disk_path(model_id: str) -> str | None:
    p = Path(model_id)
    if p.exists() and (p / "config.json").exists():
        return model_id
    try:
        from huggingface_hub import snapshot_download

        resolved = snapshot_download(model_id, local_files_only=True)
        if (Path(resolved) / "config.json").exists():
            return resolved
    except Exception:
        return None
    return None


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
    del hardware, trace_memory
    from qimeng_megakernel.models.LLM.prefill import _dtype_from_str, get_or_load_hf_model

    torch.cuda.set_device(config.device)
    device = torch.device(config.device)
    disk_path = _resolve_disk_path(config.model)

    if tokenizer is None:
        tokenizer = cuda_prefill.load_or_get_tokenizer(
            disk_path if disk_path is not None else config.model,
            local_files_only=disk_path is not None,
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
    batch_size, prompt_len = int(input_ids.shape[0]), int(input_ids.shape[1])
    if batch_size < 1 or batch_size > MAX_BATCH_SIZE:
        raise NotImplementedError(
            f"A100 fused prefill supports batch_size in [1, {MAX_BATCH_SIZE}], got {batch_size}"
        )
    prompt_lens = attention_mask.sum(dim=-1)
    dtype = _dtype_from_str(config.torch_dtype)
    if dtype == "auto":
        dtype = torch.bfloat16

    if loaded_model is not None:
        config_dict, weights = _extract_weights_and_config_from_hf(loaded_model, device=device, dtype=dtype)
    elif disk_path is not None:
        config_dict, weights = _load_or_get_disk_weights(disk_path, device=device, dtype=dtype)
    else:
        model = get_or_load_hf_model(config.model, device=config.device, torch_dtype=dtype)
        config_dict, weights = _extract_weights_and_config_from_hf(model, device=device, dtype=dtype)
        del model
        torch.cuda.empty_cache()

    globs = _build_globs_for_prefill_from_weights(
        weights, config_dict, prompt_len, device, dtype, max_new_tokens=max_new_tokens, batch_size=batch_size
    )
    embed_w = weights["embed_tokens"]
    if embed_w.dtype == globs.hidden_states_seq.dtype and embed_w.device == globs.hidden_states_seq.device:
        torch.index_select(
            embed_w, 0, input_ids.reshape(-1), out=globs.hidden_states_seq.view(-1, LlamaConfig.hidden_size)
        )
    else:
        emb = embed_w[input_ids].to(globs.hidden_states_seq.dtype)
        globs.hidden_states_seq.copy_(
            emb.squeeze(0) if batch_size == 1 and globs.hidden_states_seq.ndim == 2 else emb
        )

    pl = prompt_lens.to(device=device, dtype=torch.long)
    used_cuda = cuda_prefill.can_use_dense_cuda_prefill(globs, device, head_dim=LlamaConfig.head_dim)
    if used_cuda:
        cuda_prefill.run_dense_cuda_prefill(globs, pl, rms_norm_eps=LlamaConfig.rms_norm_eps)
    else:
        _ensure_attn_out_seq(globs, batch_size, prompt_len)
        for layer_idx in range(LlamaConfig.num_hidden_layers):
            fused_layer.run_fused_prefill_layer(globs, layer_idx, prompt_len)
        if batch_size == 1 and globs.hidden_states.ndim == 1:
            globs.hidden_states.copy_(globs.hidden_states_seq[prompt_len - 1].to(globs.hidden_states.dtype))
        else:
            row_ids = torch.arange(batch_size, device=device)
            globs.hidden_states.copy_(
                globs.hidden_states_seq[row_ids, (pl - 1).clamp_min_(0)].to(globs.hidden_states.dtype)
            )
        fused_ops.fused_rms_lmhead_gemv(globs)

    is_sb = batch_size == 1 and globs.logits.ndim == 1
    logits = globs.logits.unsqueeze(0).unsqueeze(0) if is_sb else globs.logits.unsqueeze(1)
    if globs.hidden_states.ndim == 2:
        if not used_cuda:
            globs.k_cache_decode[:, :batch_size].copy_(globs.k_cache.permute(0, 1, 3, 2, 4))
            globs.v_cache_decode[:, :batch_size].copy_(globs.v_cache.permute(0, 1, 3, 2, 4))
        globs.position_ids = pl.clone()
        globs.kv_lengths = globs.position_ids + 1
        globs.active_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
        globs.eos_reached = torch.zeros(batch_size, dtype=torch.bool, device=device)
        globs.last_generated_tokens = torch.zeros(batch_size, dtype=torch.long, device=device)
        if getattr(tokenizer, "eos_token_id", None) is not None:
            globs.eos_token_id = int(tokenizer.eos_token_id)
    globs.position_id = int(pl.max().item())

    first_gen_token = (
        torch.argmax(globs.logits, dim=-1).unsqueeze(0).unsqueeze(-1)
        if is_sb
        else torch.argmax(globs.logits, dim=-1).unsqueeze(-1)
    )
    kv_before = prompt_lens.to(dtype=torch.long)
    return PrefillOutput(
        input_ids=input_ids,
        attention_mask=attention_mask,
        prompt_lens=prompt_lens,
        logits=logits,
        past_key_values=(globs.k_cache, globs.v_cache),
        first_gen_token=first_gen_token,
        pos_id_token_1=kv_before.unsqueeze(1),
        kv_seq_len_before=kv_before,
        kv_seq_len_after=kv_before + 1,
        globs=globs,
    )
