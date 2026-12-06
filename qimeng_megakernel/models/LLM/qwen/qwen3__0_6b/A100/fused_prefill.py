from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from qimeng_megakernel.models.LLM import cuda_prefill
from qimeng_megakernel.models.LLM.prefill import InferenceConfig, PrefillOutput
from qimeng_megakernel.models.LLM.llama.preprocess import _interleave_k_cache
from qimeng_megakernel.models.LLM.qwen import load_weights as qwen_load_weights
from qimeng_megakernel.models.LLM.qwen.qwen3__0_6b.preprocess import _stack_qwen3_weights_from_hf
from .single_batch.decode_schedule.instructions.instruction_defs import ATTENTION_REDUCTION_WORKSPACE_CAPACITY
from .multi_batch.decode_schedule.globs import (
    BATCH_CAPACITY,
    MK_BARRIER_SHAPE,
    Globals as MultiBatchGlobals,
)
from qimeng_megakernel.models.LLM.qwen.qwen3__0_6b.A100.single_batch.decode_schedule.globs import Globals
from qimeng_megakernel.models.LLM.qwen.qwen3__0_6b.A100.single_batch.decode_schedule.model_config import (
    Qwen3Config,
)
from qimeng_megakernel.models.LLM.qwen.qwen3__0_6b.A100.single_batch.decode_schedule.fused import layer_scheduler as fused_layer
from qimeng_megakernel.models.LLM.qwen.qwen3__0_6b.A100.single_batch.decode_schedule.fused import operations as fused_ops


def _build_globs_for_prefill_from_weights(
    weights: dict[str, torch.Tensor],
    config: dict[str, Any],
    prompt_len: int,
    device: torch.device,
    dtype: torch.dtype,
    max_new_tokens: int | None = None,
    *,
    batch_size: int = 1,
) -> Globals:
    if not 1 <= batch_size <= BATCH_CAPACITY:
        raise ValueError(f"Qwen3 A100 supports batch sizes 1 through {BATCH_CAPACITY}")
    Qwen3Config.update_from_dict(config)
    nlayers = config["num_hidden_layers"]
    nheads = config["num_attention_heads"]
    nkv = config.get("num_key_value_heads", nheads)
    head_dim = config.get("head_dim") or (config["hidden_size"] // nheads)
    hidden_size = config["hidden_size"]
    intermediate_size = config["intermediate_size"]
    vocab_size = config["vocab_size"]

    kv_seq_len = prompt_len + (max_new_tokens or 0)
    # These globs flow directly into the A100 megakernel after prefill.  Its
    # kv_cache_t is bf16, so the cache must already satisfy that native ABI;
    # central decode intentionally reuses prefill.globs without preprocessing.
    cache_dtype = torch.bfloat16 if batch_size > 1 else dtype
    k_cache = torch.zeros(
        (nlayers, batch_size, kv_seq_len, nkv, head_dim),
        device=device,
        dtype=cache_dtype,
    )
    if batch_size == 1:
        k_cache = _interleave_k_cache(k_cache, head_dim).contiguous()
    v_cache = torch.zeros(
        (nlayers, batch_size, kv_seq_len, nkv, head_dim),
        device=device,
        dtype=cache_dtype,
    ).contiguous()

    def buf(shape, dt=dtype):
        return torch.zeros(shape, device=device, dtype=dt)

    def buf32(shape):
        return torch.zeros(shape, device=device, dtype=torch.float32)

    common = dict(
        position_id=0,
        k_cache=k_cache,
        v_cache=v_cache,
        qkv_weights=weights["qkv_weights"].contiguous(),
        qkv_bias=None,
        o_proj_weights=weights["o_proj_weights"].contiguous(),
        attn_norm_weights=weights["attn_norm_weights"].contiguous(),
        q_norm_weights=weights["q_norm_weights"].contiguous(),
        k_norm_weights=weights["k_norm_weights"].contiguous(),
        mlp_norm_weights=weights["mlp_norm_weights"].contiguous(),
        up_proj_weights=weights["up_proj_weights"].contiguous(),
        gate_proj_weights=weights["gate_proj_weights"].contiguous(),
        down_proj_weights=weights["down_proj_weights"].contiguous(),
        lm_head_norm_weights=weights["lm_head_norm_weights"].contiguous(),
        lm_head_weights=weights["lm_head_weights"].contiguous(),
        embed_tokens=weights["embed_tokens"].contiguous(),
        rope_cos=weights["rope_cos"].contiguous(),
        rope_sin=weights["rope_sin"].contiguous(),
    )
    if batch_size > 1:
        attn_dim = nheads * head_dim
        widths = {
            "hidden_states": hidden_size, "q_post_rope": attn_dim, "attn_out": attn_dim,
            "silu_out": intermediate_size, "logits": vocab_size, "attn_rms_out": hidden_size,
            "mlp_rms_out": hidden_size, "lm_head_rms_out": hidden_size,
        }
        buffers = {}
        for name, width in widths.items():
            backing = buf((BATCH_CAPACITY, width))
            buffers[name + "_backing"] = backing
            buffers[name] = backing[:batch_size]
        dec_shape = (nlayers, BATCH_CAPACITY, nkv, kv_seq_len, head_dim)
        # Even with one live row, the logical PyVM schedules at most 108 / 8 partials.
        partial_shape = (batch_size, nheads, 108 // nkv)
        return MultiBatchGlobals(
            **common, **buffers, logical_batch_size=batch_size,
            qkv_raw=buf((batch_size, Qwen3Config.qkv_out_dim)),
            k_cache_decode=buf(dec_shape, cache_dtype), v_cache_decode=buf(dec_shape, cache_dtype),
            hidden_states_seq=buf((batch_size, prompt_len, hidden_size)),
            prefill_q_seq=buf((batch_size, prompt_len, nheads, head_dim)),
            attn_out_intermediates=buf32((*partial_shape, head_dim)),
            attn_lse_intermediates=buf32(partial_shape),
            attn_partial_valid=buf(partial_shape, torch.bool),
            down_partials=buf32((4, BATCH_CAPACITY, hidden_size)),
            mk_barriers=buf(MK_BARRIER_SHAPE, torch.int32),
            barriers=buf((nlayers, 10, batch_size * (nheads + 2 * nkv)), torch.int32),
        )

    return Globals(
        **common,
        hidden_states=buf(hidden_size),
        qkv_raw=buf(nheads * head_dim + 2 * nkv * head_dim),
        q_post_rope=buf(nheads * head_dim),
        attn_out=buf(nheads * head_dim),
        attn_out_intermediates=buf32(
            [nheads, ATTENTION_REDUCTION_WORKSPACE_CAPACITY, head_dim]
        ),
        attn_lse_intermediates=buf32(
            [nheads, ATTENTION_REDUCTION_WORKSPACE_CAPACITY]
        ),
        silu_out=buf(intermediate_size),
        logits=buf(vocab_size),
        barriers=torch.zeros([nlayers, 6, nheads + nkv * 2], dtype=torch.int32, device=device),
        hidden_states_seq=torch.zeros((prompt_len, hidden_size), device=device, dtype=dtype),
        prefill_q_seq=buf((prompt_len, nheads, head_dim)),
        attn_out_seq=torch.zeros((prompt_len, nheads * head_dim), device=device, dtype=dtype),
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
) -> PrefillOutput:
    from qimeng_megakernel.models.LLM.prefill import _dtype_from_str, get_or_load_hf_model

    torch.cuda.set_device(config.device)
    device = torch.device(config.device)

    def _can_load_from_disk(model_path: str) -> bool:
        p = Path(model_path)
        return p.exists() and (p / "config.json").exists()

    def _resolve_to_disk_path(model_id: str) -> str | None:
        """If model_id is a local dir or HF id already in cache, return path with config.json; else None."""
        if _can_load_from_disk(model_id):
            return model_id
        try:
            from huggingface_hub import snapshot_download
            return snapshot_download(model_id, local_files_only=True)
        except Exception:
            return None

    disk_path = _resolve_to_disk_path(config.model)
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
    if not 1 <= batch_size <= BATCH_CAPACITY:
        raise NotImplementedError("A100 fused prefill requires 1 to 16 rows")

    dtype = _dtype_from_str(config.torch_dtype)
    if dtype == "auto":
        dtype = torch.bfloat16

    # Prefer disk weights (no HF model instantiation)
    if disk_path is not None and _can_load_from_disk(disk_path):
        config_dict, weights = cuda_prefill.load_or_get_disk_weights(
            qwen_load_weights.load_qwen3_weights_from_disk,
            disk_path,
            device=device,
            dtype=dtype,
        )
    else:
        model = get_or_load_hf_model(config.model, device=config.device, torch_dtype=dtype)
        weights = _stack_qwen3_weights_from_hf(model)
        weights["embed_tokens"] = model.model.embed_tokens.weight.detach().clone()
        config_dict = {
            "num_hidden_layers": model.config.num_hidden_layers,
            "hidden_size": model.config.hidden_size,
            "intermediate_size": model.config.intermediate_size,
            "num_attention_heads": model.config.num_attention_heads,
            "num_key_value_heads": getattr(model.config, "num_key_value_heads", model.config.num_attention_heads),
            "vocab_size": model.config.vocab_size,
            "rms_norm_eps": getattr(model.config, "rms_norm_eps", 1e-6),
            "head_dim": getattr(model.config, "head_dim", model.config.hidden_size // model.config.num_attention_heads),
        }
        del model
        torch.cuda.empty_cache()

    globs = _build_globs_for_prefill_from_weights(
        weights, config_dict, prompt_len, device, dtype, max_new_tokens=max_new_tokens, batch_size=batch_size
    )
    globs.hidden_states_seq.copy_(
        weights["embed_tokens"][input_ids.squeeze(0)].to(globs.hidden_states_seq.dtype)
    )

    prompt_lens = attention_mask.sum(dim=-1)
    if cuda_prefill.can_use_dense_cuda_prefill(globs, device, head_dim=Qwen3Config.head_dim):
        cuda_prefill.run_dense_cuda_prefill(
            globs, prompt_lens, rms_norm_eps=Qwen3Config.rms_norm_eps
        )
    elif batch_size == 1:
        for layer_idx in range(Qwen3Config.num_hidden_layers):
            fused_layer.run_fused_prefill_layer(globs, layer_idx, prompt_len)

        globs.hidden_states.copy_(globs.hidden_states_seq[prompt_len - 1].to(globs.hidden_states.dtype))
        fused_ops.fused_rms_lmhead_gemv(globs)
    else:
        from .multi_batch.decode_schedule.fused.layer_scheduler import row_view

        for b, length in enumerate(prompt_lens.tolist()):
            row = row_view(globs, b)
            row.hidden_states_seq = globs.hidden_states_seq[b, :length]
            row.prefill_q_seq = torch.empty((length, Qwen3Config.num_attention_heads, Qwen3Config.head_dim),
                                           device=device, dtype=torch.float32)
            row.attn_out_seq = torch.empty((length, row.attn_out.numel()), device=device, dtype=dtype)
            for layer_idx in range(Qwen3Config.num_hidden_layers):
                fused_layer.run_fused_prefill_layer(row, layer_idx, length)
            row.hidden_states.copy_(row.hidden_states_seq[-1])
            fused_ops.fused_rms_lmhead_gemv(row)
        globs.k_cache_decode[:, :batch_size].copy_(globs.k_cache.transpose(2, 3))
        globs.v_cache_decode[:, :batch_size].copy_(globs.v_cache.transpose(2, 3))

    if batch_size > 1:
        globs.position_ids = prompt_lens.clone()
        globs.position_id = prompt_len
        globs.kv_lengths = globs.position_ids + 1
        globs.active_mask = torch.ones_like(prompt_lens, dtype=torch.bool)
        globs.eos_reached = torch.zeros_like(globs.active_mask)
        globs.last_generated_tokens = torch.zeros_like(prompt_lens)
        globs.eos_token_id = tokenizer.eos_token_id
    logits = globs.logits.view(batch_size, 1, -1)
    first_gen_token = logits.argmax(dim=-1)
    pos_id_token_1 = prompt_lens.to(dtype=torch.long).unsqueeze(1)
    kv_seq_len_before = prompt_lens.to(dtype=torch.long)
    kv_seq_len_after = kv_seq_len_before + 1
    past_key_values = (globs.k_cache, globs.v_cache)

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
