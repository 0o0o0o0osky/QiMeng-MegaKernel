#pragma once

#include "prefill_common.cuh"

namespace qimeng_prefill {

// Full multi-layer dense GQA + SwiGLU prefill + LMHead (Llama, Qwen2.5, Qwen3, ...).
static inline void prefill_forward(
    torch::Tensor hidden_states_seq,
    torch::Tensor prefill_q_seq,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    std::optional<torch::Tensor> k_cache_decode_opt,
    std::optional<torch::Tensor> v_cache_decode_opt,
    torch::Tensor hidden_states_last,
    torch::Tensor logits_out,
    torch::Tensor prompt_lens,
    torch::Tensor attn_norm_weights,
    torch::Tensor qkv_weights,
    torch::Tensor o_proj_weights,
    torch::Tensor mlp_norm_weights,
    torch::Tensor up_proj_weights,
    torch::Tensor gate_proj_weights,
    torch::Tensor down_proj_weights,
    torch::Tensor lm_head_norm_weights,
    torch::Tensor lm_head_weights,
    torch::Tensor rope_cos,
    torch::Tensor rope_sin,
    torch::Tensor scratch_norm,
    torch::Tensor scratch_gate,
    torch::Tensor scratch_up,
    double rms_norm_eps,
    std::optional<torch::Tensor> qkv_bias_opt = std::nullopt,
    std::optional<torch::Tensor> q_norm_weights_opt = std::nullopt,
    std::optional<torch::Tensor> k_norm_weights_opt = std::nullopt
) {
    c10::cuda::CUDAGuard device_guard(hidden_states_seq.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const PrefillDims d = validate_common_prefill_tensors(
        hidden_states_seq, prefill_q_seq, k_cache, v_cache, hidden_states_last, logits_out,
        prompt_lens, attn_norm_weights, qkv_weights, o_proj_weights, mlp_norm_weights,
        lm_head_norm_weights, lm_head_weights, rope_cos, rope_sin
    );
    check_bf16_cuda_contig(up_proj_weights, "up_proj_weights");
    check_bf16_cuda_contig(gate_proj_weights, "gate_proj_weights");
    check_bf16_cuda_contig(down_proj_weights, "down_proj_weights");
    check_bf16_cuda_contig(scratch_norm, "scratch_norm");
    check_bf16_cuda_contig(scratch_gate, "scratch_gate");
    check_bf16_cuda_contig(scratch_up, "scratch_up");

    const int64_t I = up_proj_weights.size(1);
    const float eps = static_cast<float>(rms_norm_eps);
    TORCH_CHECK(up_proj_weights.sizes() == torch::IntArrayRef({d.L, I, d.H}), "up_proj_weights shape mismatch");
    TORCH_CHECK(gate_proj_weights.sizes() == torch::IntArrayRef({d.L, I, d.H}), "gate_proj_weights shape mismatch");
    TORCH_CHECK(down_proj_weights.sizes() == torch::IntArrayRef({d.L, d.H, I}), "down_proj_weights shape mismatch");

    const int64_t up_width = std::max(I, std::max(d.qkv_dim, d.H));
    TORCH_CHECK(scratch_norm.numel() >= d.M * d.H, "scratch_norm too small");
    TORCH_CHECK(scratch_gate.numel() >= d.M * I, "scratch_gate too small");
    TORCH_CHECK(scratch_up.numel() >= d.M * up_width, "scratch_up too small");

    if (qkv_bias_opt.has_value()) {
        check_bf16_cuda_contig(qkv_bias_opt.value(), "qkv_bias");
        TORCH_CHECK(qkv_bias_opt.value().sizes() == torch::IntArrayRef({d.L, d.qkv_dim}), "qkv_bias shape mismatch");
    }

    TORCH_CHECK(q_norm_weights_opt.has_value() == k_norm_weights_opt.has_value(),
                "q_norm_weights and k_norm_weights must both be provided or both be None");
    const bool has_qk_norm = q_norm_weights_opt.has_value();
    const __nv_bfloat16* q_norm_base = nullptr;
    const __nv_bfloat16* k_norm_base = nullptr;
    if (has_qk_norm) {
        const auto& qn = q_norm_weights_opt.value();
        const auto& kn = k_norm_weights_opt.value();
        check_bf16_cuda_contig(qn, "q_norm_weights");
        check_bf16_cuda_contig(kn, "k_norm_weights");
        TORCH_CHECK(qn.sizes() == torch::IntArrayRef({d.L, d.head_dim}), "q_norm_weights shape mismatch");
        TORCH_CHECK(kn.sizes() == torch::IntArrayRef({d.L, d.head_dim}), "k_norm_weights shape mismatch");
        q_norm_base = bf16_cptr(qn);
        k_norm_base = bf16_cptr(kn);
    }

    TORCH_CHECK(k_cache_decode_opt.has_value() == v_cache_decode_opt.has_value(),
                "k_cache_decode and v_cache_decode must both be provided or both be None");
    const bool has_decode_cache = k_cache_decode_opt.has_value();
    int64_t k_dec_stride = 0, v_dec_stride = 0;
    __nv_bfloat16* k_dec_base = nullptr;
    __nv_bfloat16* v_dec_base = nullptr;
    if (has_decode_cache) {
        auto& kd = k_cache_decode_opt.value();
        auto& vd = v_cache_decode_opt.value();
        check_bf16_cuda_contig(kd, "k_cache_decode");
        check_bf16_cuda_contig(vd, "v_cache_decode");
        TORCH_CHECK(kd.dim() == 5 && vd.dim() == 5 && kd.sizes() == vd.sizes() &&
                    kd.size(0) == d.L && kd.size(1) >= d.B &&
                    kd.size(2) == d.n_kv_heads && kd.size(3) == d.kv_seq_len &&
                    kd.size(4) == d.head_dim, "k_cache_decode shape mismatch");
        k_dec_base = bf16_ptr(kd);
        v_dec_base = bf16_ptr(vd);
        k_dec_stride = kd.stride(0);
        v_dec_stride = vd.stride(0);
    }

    torch::Tensor norm_2d = scratch_norm.view({-1}).slice(0, 0, d.M * d.H).view({d.M, d.H});
    torch::Tensor gate_2d = scratch_gate.view({-1}).slice(0, 0, d.M * I).view({d.M, I});
    torch::Tensor flat_up = scratch_up.view({-1});
    torch::Tensor up_2d = flat_up.slice(0, 0, d.M * I).view({d.M, I});
    torch::Tensor qkv_2d = flat_up.slice(0, 0, d.M * d.qkv_dim).view({d.M, d.qkv_dim});
    torch::Tensor proj_2d = flat_up.slice(0, 0, d.M * d.H).view({d.M, d.H});
    torch::Tensor q_bhsd = prefill_q_seq.view({d.B, d.S, d.n_heads, d.head_dim}).transpose(1, 2);

    __nv_bfloat16* hidden_ptr = bf16_ptr(hidden_states_seq);
    __nv_bfloat16* q_out_ptr = bf16_ptr(prefill_q_seq);
    __nv_bfloat16* k_cache_base = bf16_ptr(k_cache);
    __nv_bfloat16* v_cache_base = bf16_ptr(v_cache);
    __nv_bfloat16* norm_ptr = bf16_ptr(norm_2d);
    const __nv_bfloat16* attn_ln_base = bf16_cptr(attn_norm_weights);
    const __nv_bfloat16* mlp_ln_base = bf16_cptr(mlp_norm_weights);
    const float* cos_ptr = rope_cos.data_ptr<float>();
    const float* sin_ptr = rope_sin.data_ptr<float>();

    launch_rmsnorm(hidden_ptr, attn_ln_base, norm_ptr, d.M, d.H, eps, stream);

    for (int64_t l = 0; l < d.L; ++l) {
        run_attention_sublayer(
            l, d, norm_2d, qkv_2d, proj_2d, q_bhsd, k_cache, v_cache,
            qkv_weights, qkv_bias_opt, o_proj_weights,
            has_qk_norm ? (q_norm_base + l * d.head_dim) : nullptr,
            has_qk_norm ? (k_norm_base + l * d.head_dim) : nullptr,
            hidden_ptr, q_out_ptr,
            k_cache_base + l * k_cache.stride(0), v_cache_base + l * v_cache.stride(0),
            has_decode_cache ? (k_dec_base + l * k_dec_stride) : nullptr,
            has_decode_cache ? (v_dec_base + l * v_dec_stride) : nullptr,
            norm_ptr, mlp_ln_base + l * d.H, cos_ptr, sin_ptr, eps, stream
        );

        at::mm_out(gate_2d, norm_2d, gate_proj_weights[l].t());
        at::mm_out(up_2d, norm_2d, up_proj_weights[l].t());
        launch_swiglu_inplace(bf16_ptr(gate_2d), bf16_cptr(up_2d), d.M * I, stream);
        at::mm_out(proj_2d, gate_2d, down_proj_weights[l].t());

        if (l + 1 < d.L) {
            launch_fused_residual_add_rmsnorm(
                hidden_ptr, bf16_cptr(proj_2d), attn_ln_base + (l + 1) * d.H, norm_ptr, d.M, d.H, eps, stream
            );
        } else {
            launch_residual_add(hidden_ptr, bf16_cptr(proj_2d), d.M * d.H, stream);
        }
    }

    torch::Tensor lm_norm_2d = scratch_norm.view({-1}).slice(0, 0, d.B * d.H).view({d.B, d.H});
    run_final_lmhead(
        d, hidden_ptr, prompt_lens, lm_head_norm_weights, lm_head_weights,
        hidden_states_last, lm_norm_2d, logits_out, eps, stream
    );
}

}  // namespace qimeng_prefill
