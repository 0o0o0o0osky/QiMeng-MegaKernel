"""A100 fused prefill for Qwen2.5 3B using the A100 decode layout."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import torch

from qimeng_megakernel.models.LLM import cuda_prefill
from qimeng_megakernel.models.LLM.prefill import InferenceConfig, PrefillOutput
from qimeng_megakernel.models.LLM.llama.preprocess import _interleave_k_cache
from qimeng_megakernel.models.LLM.qwen.preprocess import _stack_qwen2_weights_from_hf
from qimeng_megakernel.models.LLM.qwen import load_weights as qwen_load_weights
from qimeng_megakernel.models.LLM.qwen.qwen2_5__3b.A100.single_batch.decode_schedule.globs import (
    Globals,
)
from qimeng_megakernel.models.LLM.qwen.qwen2_5__3b.A100.single_batch.decode_schedule.model_config import (
    Qwen2Config,
)
from qimeng_megakernel.models.LLM.qwen.qwen2_5__3b.A100.single_batch.decode_schedule.instructions.instruction_defs import (
    ATTENTION_REDUCTION_WORKSPACE_CAPACITY,
)
from qimeng_megakernel.models.LLM.qwen.qwen2_5__3b.A100.single_batch.decode_schedule.fused import (
    layer_scheduler as fused_layer,
)
from qimeng_megakernel.models.LLM.qwen.qwen2_5__3b.A100.single_batch.decode_schedule.fused import (
    operations as fused_ops,
)


from .multi_batch.decode_schedule.globs import (
    A100_SM_COUNT,
    ATTN_PARTIALS_SHAPE,
    BATCH_CAPACITY,
    MAX_BATCH_SIZE,
    MK_BARRIER_SHAPE,
    PACKED_ACTIVATIONS_SHAPE,
    Globals as MultiBatchGlobals,
)


def _trace_memory(step: str, device: torch.device) -> None:
    """Print allocated and peak GPU memory in MiB (for debugging, when trace_memory=True)."""
    if not torch.cuda.is_available():
        return
    try:
        dev = torch.device(device) if isinstance(device, str) else device
        alloc = torch.cuda.memory_allocated(dev) / 1024**2
        peak = torch.cuda.max_memory_allocated(dev) / 1024**2
        print(
            "[qwen a100 prefill memory] %s: allocated %.2f MiB  peak %.2f MiB"
            % (step, alloc, peak),
            file=sys.stderr,
            flush=True,
        )
    except Exception:
        pass


def _build_globs_for_prefill_from_weights(
    weights: dict[str, torch.Tensor],
    config: dict[str, Any],
    prompt_len: int,
    device: torch.device,
    dtype: torch.dtype,
    max_new_tokens: int | None = None,
) -> Globals:
    """Build prefill globals with the same bounded scratch shape as decode."""
    Qwen2Config.update_from_dict(config)
    nlayers = config["num_hidden_layers"]
    nheads = config["num_attention_heads"]
    nkv = config.get("num_key_value_heads", nheads)
    head_dim = config.get("head_dim") or (config["hidden_size"] // nheads)
    hidden_size = config["hidden_size"]
    intermediate_size = config["intermediate_size"]
    vocab_size = config["vocab_size"]

    kv_seq_len = prompt_len + (max_new_tokens or 0)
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

    max_attn = ATTENTION_REDUCTION_WORKSPACE_CAPACITY

    def buf(s, dt=dtype):
        return torch.zeros(s, device=device, dtype=dt)

    def buf32(s):
        return torch.zeros(s, device=device, dtype=torch.float32)

    return Globals(
        position_id=0,
        k_cache=k_cache,
        v_cache=v_cache,
        qkv_weights=weights["qkv_weights"].contiguous(),
        qkv_bias=weights.get("qkv_bias"),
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
        hidden_states=buf(hidden_size),
        q_post_rope=buf(hidden_size),
        attn_out=buf(hidden_size),
        attn_out_intermediates=buf32([nheads, max_attn, head_dim]),
        attn_lse_intermediates=buf32([nheads, max_attn]),
        silu_out=buf(intermediate_size),
        logits=buf(vocab_size),
        barriers=torch.zeros([nlayers, 6, nheads + nkv * 2], dtype=torch.int32, device=device),
        hidden_states_seq=torch.zeros((prompt_len, hidden_size), device=device, dtype=dtype),
        prefill_q_seq=torch.zeros((prompt_len, nheads, head_dim), device=device, dtype=dtype),
        attn_out_seq=torch.zeros((prompt_len, nheads * head_dim), device=device, dtype=dtype),
    )


def _build_multi_batch_globs(
    weights: dict[str, torch.Tensor],
    batch_size: int,
    prompt_len: int,
    max_new_tokens: int | None,
    device: torch.device,
    dtype: torch.dtype,
) -> MultiBatchGlobals:
    cfg = Qwen2Config
    nheads, nkv, head_dim = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.head_dim
    layers, hidden = cfg.num_hidden_layers, cfg.hidden_size
    capacity = prompt_len + max(int(max_new_tokens or 0), 0)

    def zeros(shape, dt=dtype):
        return torch.zeros(shape, device=device, dtype=dt)

    buffers = {}
    for name, width in (
        ("hidden_states", hidden),
        ("q_post_rope", hidden),
        ("attn_out", hidden),
        ("silu_out", cfg.intermediate_size),
        ("logits", cfg.vocab_size),
        ("attn_rms_out", hidden),
        ("mlp_rms_out", hidden),
        ("lm_head_rms_out", hidden),
    ):
        backing = zeros((BATCH_CAPACITY, width))
        buffers[name + "_backing"] = backing
        buffers[name] = backing[:batch_size]

    kv_shape = (layers, batch_size, capacity, nkv, head_dim)
    partial_shape = (batch_size, nheads, A100_SM_COUNT)
    return MultiBatchGlobals(
        **{name: tensor.contiguous() if tensor is not None else None for name, tensor in weights.items()},
        **buffers,
        logical_batch_size=batch_size,
        k_cache=zeros(kv_shape),
        v_cache=zeros(kv_shape),
        hidden_states_seq=zeros((batch_size, prompt_len, hidden)),
        prefill_q_seq=zeros((batch_size, prompt_len, nheads, head_dim)),
        attn_out_intermediates=zeros((*partial_shape, head_dim), torch.float32),
        attn_lse_intermediates=zeros(partial_shape, torch.float32),
        attn_partial_valid=zeros(partial_shape, torch.bool),
        barriers=zeros((layers, 10, (nheads + 2 * nkv) * batch_size), torch.int32),
        packed_activations=zeros(PACKED_ACTIVATIONS_SHAPE),
        attn_partials=zeros(ATTN_PARTIALS_SHAPE, torch.float32),
        mk_barriers=zeros(MK_BARRIER_SHAPE, torch.int32),
    )


def _run_multi_batch_prefill(
    weights: dict[str, torch.Tensor],
    model_config: dict[str, Any],
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    tokenizer: Any,
    max_new_tokens: int | None,
    dtype: torch.dtype,
) -> PrefillOutput:
    Qwen2Config.update_from_dict(model_config)
    batch_size, prompt_len = input_ids.shape
    device = input_ids.device
    g = _build_multi_batch_globs(weights, batch_size, prompt_len, max_new_tokens, device, dtype)
    torch.index_select(
        g.embed_tokens, 0, input_ids.reshape(-1),
        out=g.hidden_states_seq.view(-1, Qwen2Config.hidden_size),
    )
    lengths = attention_mask.sum(dim=-1, dtype=torch.long)
    if cuda_prefill.can_use_dense_cuda_prefill(g, device, head_dim=Qwen2Config.head_dim):
        cuda_prefill.run_dense_cuda_prefill(g, lengths, rms_norm_eps=Qwen2Config.rms_norm_eps)
    else:
        g.attn_out_seq = torch.empty_like(g.hidden_states_seq)
        for row, length in enumerate(lengths.tolist()):
            view = g.row_view(row)
            view.hidden_states_seq = view.hidden_states_seq[:length]
            view.prefill_q_seq = view.prefill_q_seq[:length]
            for layer in range(Qwen2Config.num_hidden_layers):
                fused_layer.run_fused_prefill_layer(view, layer, length)
            view.hidden_states.copy_(view.hidden_states_seq[length - 1])
            fused_ops.fused_rms_lmhead_gemv(view)

    g.position_ids = lengths.clone()
    g.position_id = int(lengths.max().item())
    g.kv_lengths = lengths + 1
    g.active_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
    g.eos_reached = torch.zeros_like(g.active_mask)
    g.last_generated_tokens = torch.zeros_like(lengths)
    g.eos_token_id = tokenizer.eos_token_id
    return PrefillOutput(
        input_ids=input_ids,
        attention_mask=attention_mask,
        prompt_lens=lengths,
        logits=g.logits.unsqueeze(1),
        past_key_values=(g.k_cache, g.v_cache),
        first_gen_token=g.logits.argmax(dim=-1, keepdim=True),
        pos_id_token_1=lengths.unsqueeze(1),
        kv_seq_len_before=lengths,
        kv_seq_len_after=g.kv_lengths.clone(),
        globs=g,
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
    """
    Run prefill with fused ops only (no HF forward). Prefer loading weights from disk
    (local dir or HF cache path); only load full HF model when no such path is available.
    Builds A100 globs (max_attn = device SM count, barriers 6 rows), runs prefill layers,
    returns PrefillOutput with globs so decode reuses (single copy).
    When trace_memory is True, print GPU memory after each phase.
    """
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

    # Resolve once: use disk path for both tokenizer and weights when available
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

    if trace_memory:
        _trace_memory("after tokenize (input_ids on device)", device)

    batch_size, prompt_len = input_ids.shape[0], input_ids.shape[1]
    if not 1 <= batch_size <= MAX_BATCH_SIZE:
        raise NotImplementedError(f"A100 fused prefill supports batch sizes 1 through {MAX_BATCH_SIZE}")
    if batch_size > 1 and not tok["attention_mask"].any(dim=-1).all():
        raise ValueError("Every multi-batch prompt must contain at least one token")

    dtype = _dtype_from_str(config.torch_dtype)
    if dtype == "auto":
        dtype = torch.bfloat16

    # Prefer disk (local dir or HF cache) so we never load full HF model when avoidable
    if disk_path is not None and _can_load_from_disk(disk_path):
        config_dict, weights = cuda_prefill.load_or_get_disk_weights(
            qwen_load_weights.load_qwen2_weights_from_disk,
            disk_path,
            device=device,
            dtype=dtype,
        )
    else:
        model = get_or_load_hf_model(config.model, device=config.device, torch_dtype=dtype)
        weights = _stack_qwen2_weights_from_hf(model)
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

    if trace_memory:
        _trace_memory("after load model + stack weights + del model + empty_cache", device)

    if batch_size > 1:
        return _run_multi_batch_prefill(
            weights, config_dict, input_ids, attention_mask, tokenizer, max_new_tokens, dtype
        )

    globs = _build_globs_for_prefill_from_weights(
        weights, config_dict, prompt_len, device, dtype, max_new_tokens=max_new_tokens
    )
    globs.embed_tokens = weights["embed_tokens"]
    globs.hidden_states_seq.copy_(
        weights["embed_tokens"][input_ids.squeeze(0)].to(globs.hidden_states_seq.dtype)
    )

    if trace_memory:
        _trace_memory("after build globs + embed", device)

    prompt_lens = attention_mask.sum(dim=-1)
    if cuda_prefill.can_use_dense_cuda_prefill(
        globs, device, head_dim=Qwen2Config.head_dim
    ):
        cuda_prefill.run_dense_cuda_prefill(
            globs,
            prompt_lens,
            rms_norm_eps=Qwen2Config.rms_norm_eps,
        )
    else:
        for layer_idx in range(Qwen2Config.num_hidden_layers):
            fused_layer.run_fused_prefill_layer(globs, layer_idx, prompt_len)

        globs.hidden_states.copy_(globs.hidden_states_seq[prompt_len - 1].to(globs.hidden_states.dtype))
        fused_ops.fused_rms_lmhead_gemv(globs)

    if trace_memory:
        _trace_memory("after prefill layers + lm_head", device)

    logits = globs.logits.unsqueeze(0).unsqueeze(0)
    first_gen_token = torch.argmax(globs.logits, dim=-1).unsqueeze(0).unsqueeze(-1)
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
