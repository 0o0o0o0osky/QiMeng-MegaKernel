"""Unit and parity tests for the shared A100/H100 BF16 CUDA prefill extension and wrapper."""
from __future__ import annotations

import os
from pathlib import Path
from unittest import mock

import pytest
import torch
import torch.nn.functional as F

from qimeng_megakernel.models.LLM.llama import load_weights as llama_load_weights
from qimeng_megakernel.models.LLM.llama.llama3_2__1b.H100 import fused_prefill as fp
from qimeng_megakernel.models.LLM.llama.llama3_2__1b.H100.single_batch.decode_schedule.fused import (
    layer_scheduler as fused_layer,
    operations as fused_ops,
)
from qimeng_megakernel.models.LLM.llama.llama3_2__1b.H100.single_batch.decode_schedule.model_config import (
    LlamaConfig,
)
from qimeng_megakernel.models.LLM.prefill import InferenceConfig
from tests.verifier.LLM.llama.llama3_2__1b.H100.real_data_utils import (
    LOCAL_CHECKPOINT_AVAILABLE,
    SHORT_PROMPTS,
    distinct_prompts_for_batch,
)


def _require_cuda_prefill():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    kernel = fp._get_prefill_kernel()
    if kernel is None:
        pytest.skip("qimeng_llm_prefill_kernel is not built")
    return kernel


def _model_path() -> str:
    configured = os.environ.get("MODEL_LLAMA3_2_1B", "").strip()
    path = Path(configured).expanduser() if configured else Path()
    if not configured or not path.is_dir() or not (path / "config.json").is_file():
        pytest.skip("set MODEL_LLAMA3_2_1B to a local checkpoint directory")
    return str(path.resolve())


def _cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(
        F.cosine_similarity(a.float().reshape(1, -1), b.float().reshape(1, -1)).item()
    )


@pytest.mark.parametrize("hidden_size", (1024, 2048, 3072, 4096, 1536))
@torch.inference_mode()
def test_cuda_rmsnorm_and_fused_residual_op_parity(hidden_size: int) -> None:
    kernel = _require_cuda_prefill()
    device = torch.device("cuda:0")
    torch.manual_seed(42)

    x = torch.randn(37, hidden_size, device=device, dtype=torch.bfloat16)
    r = torch.randn(37, hidden_size, device=device, dtype=torch.bfloat16)
    w = torch.randn(hidden_size, device=device, dtype=torch.bfloat16)

    ref_rms = fused_ops._rms_norm(x, w, 1e-5)
    out_rms = kernel.rmsnorm_bf16(x, w, 1e-5)
    assert torch.equal(out_rms, ref_rms)

    x_ref = x.clone()
    x_ref.add_(r)
    ref_fused = fused_ops._rms_norm(x_ref, w, 1e-5)

    x_cu = x.clone()
    out_fused = kernel.fused_residual_add_rmsnorm_bf16(x_cu, r, w, 1e-5)
    assert torch.equal(x_cu, x_ref)
    assert torch.equal(out_fused, ref_fused)


@torch.inference_mode()
def test_cuda_unaligned_and_scalar_fallbacks() -> None:
    kernel = _require_cuda_prefill()
    device = torch.device("cuda:0")
    torch.manual_seed(7)

    # Create contiguous 1D views offset by 1 bf16 element (2-byte aligned, NOT 16-byte aligned).
    raw_x = torch.randn(2049, device=device, dtype=torch.bfloat16)
    raw_r = torch.randn(2049, device=device, dtype=torch.bfloat16)
    raw_w = torch.randn(2049, device=device, dtype=torch.bfloat16)
    x_unaligned = raw_x[1:]
    r_unaligned = raw_r[1:]
    w_unaligned = raw_w[1:]
    assert x_unaligned.is_contiguous() and (x_unaligned.data_ptr() % 16) != 0

    ref_rms = fused_ops._rms_norm(x_unaligned, w_unaligned, 1e-5)
    out_rms = kernel.rmsnorm_bf16(x_unaligned, w_unaligned, 1e-5)
    assert torch.equal(out_rms, ref_rms)

    x_ref = x_unaligned.clone()
    x_ref.add_(r_unaligned)
    ref_fused = fused_ops._rms_norm(x_ref, w_unaligned, 1e-5)
    x_cu = x_unaligned.clone()
    out_fused = kernel.fused_residual_add_rmsnorm_bf16(x_cu, r_unaligned, w_unaligned, 1e-5)
    assert torch.equal(x_cu, x_ref)
    assert torch.equal(out_fused, ref_fused)

    # SwiGLU: aligned multiple-of-8, non-multiple-of-8, and unaligned.
    for size, offset in ((2048, 0), (1027, 0), (1024, 1)):
        raw_g = torch.randn(size + offset, device=device, dtype=torch.bfloat16)
        raw_u = torch.randn(size + offset, device=device, dtype=torch.bfloat16)
        g = raw_g[offset:]
        u = raw_u[offset:]
        ref = F.silu(g) * u
        kernel.swiglu_inplace_bf16(g, u)
        assert torch.equal(g, ref)


@torch.inference_mode()
def test_cuda_prefill_head_dim_128_and_validation() -> None:
    kernel = _require_cuda_prefill()
    device = torch.device("cuda:0")
    dtype = torch.bfloat16
    torch.manual_seed(123)

    L, B, S, kv_S = 2, 2, 16, 24
    H, n_heads, n_kv_heads, head_dim = 1024, 8, 2, 128
    qkv_dim = (n_heads + 2 * n_kv_heads) * head_dim  # 1536
    I, V = 2048, 128

    hs = torch.randn(B, S, H, device=device, dtype=dtype) * 0.1
    q_seq = torch.empty(B, S, n_heads, head_dim, device=device, dtype=dtype)
    k_cache = torch.zeros(L, B, kv_S, n_kv_heads, head_dim, device=device, dtype=dtype)
    v_cache = torch.zeros_like(k_cache)
    k_dec = torch.zeros(L, 4, n_kv_heads, kv_S, head_dim, device=device, dtype=dtype)
    v_dec = torch.zeros_like(k_dec)
    hs_last = torch.empty(B, H, device=device, dtype=dtype)
    logits = torch.empty(B, V, device=device, dtype=dtype)
    prompt_lens = torch.tensor([11, 16], device=device, dtype=torch.long)

    attn_ln = torch.ones(L, H, device=device, dtype=dtype)
    mlp_ln = torch.ones(L, H, device=device, dtype=dtype)
    lm_ln = torch.ones(H, device=device, dtype=dtype)
    qkv_w = torch.randn(L, qkv_dim, H, device=device, dtype=dtype) * 0.02
    o_w = torch.randn(L, H, n_heads * head_dim, device=device, dtype=dtype) * 0.02
    up_w = torch.randn(L, I, H, device=device, dtype=dtype) * 0.02
    gate_w = torch.randn(L, I, H, device=device, dtype=dtype) * 0.02
    down_w = torch.randn(L, H, I, device=device, dtype=dtype) * 0.02
    lm_w = torch.randn(V, H, device=device, dtype=dtype) * 0.02
    cos, sin = llama_load_weights.compute_rope_cos_sin_interleaved(
        {
            "hidden_size": H,
            "num_attention_heads": n_heads,
            "head_dim": head_dim,
            "max_position_embeddings": 64,
            "rope_theta": 500000.0,
            "rope_scaling": {
                "rope_type": "llama3",
                "factor": 32.0,
                "low_freq_factor": 1.0,
                "high_freq_factor": 4.0,
                "original_max_position_embeddings": 8192,
            },
        },
        device=device,
        dtype=torch.float32,
    )
    sn = torch.empty(B * S, H, device=device, dtype=dtype)
    sg = torch.empty(B * S, I, device=device, dtype=dtype)
    su = torch.empty(B * S, I, device=device, dtype=dtype)

    kernel.prefill_forward(
        hs, q_seq, k_cache, v_cache, k_dec, v_dec, hs_last, logits, prompt_lens,
        attn_ln, qkv_w, o_w, mlp_ln, up_w, gate_w, down_w, lm_ln, lm_w,
        cos, sin, sn, sg, su, 1e-5,
    )
    assert torch.isfinite(logits).all()
    assert torch.equal(k_dec[:, :B], k_cache.permute(0, 1, 3, 2, 4))
    assert torch.equal(v_dec[:, :B], v_cache.permute(0, 1, 3, 2, 4))

    # Validation check: half-provided decode cache must raise RuntimeError.
    with pytest.raises(RuntimeError, match="k_cache_decode and v_cache_decode"):
        kernel.prefill_forward(
            hs, q_seq, k_cache, v_cache, k_dec, None, hs_last, logits, prompt_lens,
            attn_ln, qkv_w, o_w, mlp_ln, up_w, gate_w, down_w, lm_ln, lm_w,
            cos, sin, sn, sg, su, 1e-5,
        )

    # Guard high_freq_factor == low_freq_factor in load_weights.
    cos_eq, sin_eq = llama_load_weights.compute_rope_cos_sin_interleaved(
        {
            "hidden_size": H,
            "num_attention_heads": n_heads,
            "head_dim": head_dim,
            "max_position_embeddings": 32,
            "rope_theta": 500000.0,
            "rope_scaling": {
                "rope_type": "llama3",
                "factor": 8.0,
                "low_freq_factor": 2.0,
                "high_freq_factor": 2.0,
                "original_max_position_embeddings": 8192,
            },
        },
        device=device,
        dtype=torch.float32,
    )
    assert torch.isfinite(cos_eq).all() and torch.isfinite(sin_eq).all()


@pytest.mark.skipif(
    not LOCAL_CHECKPOINT_AVAILABLE,
    reason="set MODEL_LLAMA3_2_1B to a local checkpoint directory",
)
@torch.inference_mode()
def test_cuda_prefill_vs_pytorch_b1_and_b4_ragged() -> None:
    _require_cuda_prefill()
    model_path = _model_path()
    device = torch.device("cuda:0")
    dtype = torch.bfloat16

    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    config_dict, weights = fp._load_or_get_disk_weights(
        model_path, device=device, dtype=dtype
    )

    for prompts, max_new in (
        ([SHORT_PROMPTS[0]], None),
        (distinct_prompts_for_batch(4), 16),
    ):
        B = len(prompts)
        cfg = InferenceConfig(
            model=model_path,
            device="cuda:0",
            torch_dtype="bfloat16",
            add_special_tokens=True,
        )
        out_cuda = fp.run_fused_prefill(
            cfg, prompts, tokenizer=tokenizer, hardware="H100", max_new_tokens=max_new
        )
        S = int(out_cuda.input_ids.shape[1])
        assert out_cuda.globs.attn_out_seq is None
        assert out_cuda.globs.k_cache.shape[2] == S + (max_new or 0)

        # Reference pure-PyTorch prefill on identical input_ids
        g_ref = fp._build_globs_for_prefill_from_weights(
            weights, config_dict, S, device, dtype, max_new_tokens=max_new, batch_size=B
        )
        fp._ensure_attn_out_seq(g_ref, B, S)
        emb = weights["embed_tokens"][out_cuda.input_ids].to(dtype)
        if B == 1:
            g_ref.hidden_states_seq.copy_(emb.squeeze(0))
        else:
            g_ref.hidden_states_seq.copy_(emb)
        for layer_idx in range(LlamaConfig.num_hidden_layers):
            fused_layer.run_fused_prefill_layer(g_ref, layer_idx, S)
        pl = out_cuda.prompt_lens.to(device=device, dtype=torch.long)
        if B == 1:
            g_ref.hidden_states.copy_(g_ref.hidden_states_seq[S - 1])
        else:
            row_ids = torch.arange(B, device=device)
            g_ref.hidden_states.copy_(
                g_ref.hidden_states_seq[row_ids, (pl - 1).clamp_min(0)]
            )
        fused_ops.fused_rms_lmhead_gemv(g_ref)

        new_logits = out_cuda.logits.squeeze(1)
        ref_logits = g_ref.logits.unsqueeze(0) if B == 1 else g_ref.logits
        assert _cos_sim(new_logits, ref_logits) >= 0.999
        assert torch.equal(new_logits.argmax(dim=-1), ref_logits.argmax(dim=-1))
        assert _cos_sim(out_cuda.globs.hidden_states, g_ref.hidden_states) >= 0.999
        assert _cos_sim(out_cuda.globs.k_cache[:, :, :S], g_ref.k_cache[:, :, :S]) >= 0.999
        assert _cos_sim(out_cuda.globs.v_cache[:, :, :S], g_ref.v_cache[:, :, :S]) >= 0.999

        if B > 1:
            assert torch.equal(
                out_cuda.globs.k_cache_decode[:, :B],
                out_cuda.globs.k_cache.permute(0, 1, 3, 2, 4),
            )
            assert torch.equal(
                out_cuda.globs.v_cache_decode[:, :B],
                out_cuda.globs.v_cache.permute(0, 1, 3, 2, 4),
            )


@pytest.mark.skipif(
    not LOCAL_CHECKPOINT_AVAILABLE,
    reason="set MODEL_LLAMA3_2_1B to a local checkpoint directory",
)
@torch.inference_mode()
def test_loaded_model_honored_and_cache_safety() -> None:
    _require_cuda_prefill()
    model_path = _model_path()
    device = torch.device("cuda:0")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    cfg = InferenceConfig(
        model=model_path,
        device="cuda:0",
        torch_dtype="bfloat16",
        add_special_tokens=True,
    )
    prompts = distinct_prompts_for_batch(2)

    # 1. Disk path + negative max_new_tokens clamping + cache mutation safety.
    out_disk = fp.run_fused_prefill(
        cfg, prompts, tokenizer=tokenizer, hardware="H100", max_new_tokens=-3
    )
    assert out_disk.globs.k_cache.shape[2] == int(out_disk.input_ids.shape[1])

    cfg_copy, w_copy = fp._load_or_get_disk_weights(
        model_path, device=device, dtype=torch.bfloat16
    )
    if isinstance(cfg_copy.get("rope_scaling"), dict):
        cfg_copy["rope_scaling"]["factor"] = -999.0
    w_copy.clear()
    cfg_check, w_check = fp._load_or_get_disk_weights(
        model_path, device=device, dtype=torch.bfloat16
    )
    assert len(w_check) > 0
    if isinstance(cfg_check.get("rope_scaling"), dict):
        assert cfg_check["rope_scaling"]["factor"] != -999.0

    # 2. loaded_model must be honored without touching disk loader and produce non-inference weights.
    hf_model = (
        AutoModelForCausalLM.from_pretrained(
            model_path, dtype=torch.bfloat16, local_files_only=True
        )
        .to(device)
        .eval()
    )
    with mock.patch.object(
        llama_load_weights,
        "load_llama_weights_from_disk",
        side_effect=AssertionError("disk loader should not be called when loaded_model is provided"),
    ):
        out_loaded = fp.run_fused_prefill(
            cfg,
            prompts,
            loaded_model=hf_model,
            tokenizer=tokenizer,
            hardware="H100",
            max_new_tokens=None,
        )
    assert not out_loaded.globs.qkv_weights.is_inference()
    assert _cos_sim(out_loaded.logits, out_disk.logits) >= 0.9999
    assert torch.equal(out_loaded.first_gen_token, out_disk.first_gen_token)

    # 3. clear_prefill_caches empties both caches.
    fp.clear_prefill_caches()
    assert len(fp._DISK_WEIGHTS_CACHE) == 0
    assert len(fp._MB_INSTRUCTIONS_CACHE) == 0
