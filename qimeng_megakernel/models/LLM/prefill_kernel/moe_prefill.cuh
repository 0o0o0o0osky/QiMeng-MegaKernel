#pragma once

#include "prefill_common.cuh"

#if __has_include(<ATen/ops/_grouped_mm.h>)
#include <ATen/ops/_grouped_mm.h>
#define QIMENG_HAS_GROUPED_MM 1
#else
#define QIMENG_HAS_GROUPED_MM 0
#endif

namespace qimeng_prefill {

// Full multi-layer Shared + Routed MoE prefill + LMHead (Qwen1.5-MoE, ...).
static inline void prefill_moe_forward(
    torch::Tensor hidden_states_seq,
    torch::Tensor prefill_q_seq,
    torch::Tensor k_cache,
    torch::Tensor v_cache,
    torch::Tensor hidden_states_last,
    torch::Tensor logits_out,
    torch::Tensor prompt_lens,
    torch::Tensor attn_norm_weights,
    torch::Tensor qkv_weights,
    std::optional<torch::Tensor> qkv_bias_opt,
    torch::Tensor o_proj_weights,
    torch::Tensor mlp_norm_weights,
    torch::Tensor router_weights,
    torch::Tensor shared_gate_proj_weights,
    torch::Tensor shared_up_proj_weights,
    torch::Tensor shared_down_proj_weights,
    torch::Tensor shared_gate_weights,
    torch::Tensor expert_gate_up_weights,
    torch::Tensor expert_down_weights,
    torch::Tensor lm_head_norm_weights,
    torch::Tensor lm_head_weights,
    torch::Tensor rope_cos,
    torch::Tensor rope_sin,
    std::optional<torch::Tensor> routed_out_last_opt,
    std::optional<torch::Tensor> shared_out_last_opt,
    std::optional<torch::Tensor> expert_indices_last_opt,
    std::optional<torch::Tensor> expert_weights_last_opt,
    int64_t top_k,
    bool norm_topk_prob,
    double rms_norm_eps
) {
    c10::cuda::CUDAGuard device_guard(hidden_states_seq.device());
    cudaStream_t stream = at::cuda::getCurrentCUDAStream().stream();

    const PrefillDims d = validate_common_prefill_tensors(
        hidden_states_seq, prefill_q_seq, k_cache, v_cache, hidden_states_last, logits_out,
        prompt_lens, attn_norm_weights, qkv_weights, o_proj_weights, mlp_norm_weights,
        lm_head_norm_weights, lm_head_weights, rope_cos, rope_sin
    );
    check_bf16_cuda_contig(shared_gate_proj_weights, "shared_gate_proj_weights");
    check_bf16_cuda_contig(shared_up_proj_weights, "shared_up_proj_weights");
    check_bf16_cuda_contig(shared_down_proj_weights, "shared_down_proj_weights");
    check_bf16_cuda_contig(expert_gate_up_weights, "expert_gate_up_weights");
    check_bf16_cuda_contig(expert_down_weights, "expert_down_weights");

    const int64_t E = router_weights.size(1);
    const int64_t I_shared = shared_gate_proj_weights.size(1);
    const int64_t I_moe = expert_down_weights.size(3);
    const float eps = static_cast<float>(rms_norm_eps);

    TORCH_CHECK(top_k > 0 && top_k <= E, "Invalid top_k");
    TORCH_CHECK(expert_gate_up_weights.sizes() == torch::IntArrayRef({d.L, E, 2 * I_moe, d.H}),
                "expert_gate_up_weights shape mismatch");
    TORCH_CHECK(expert_down_weights.sizes() == torch::IntArrayRef({d.L, E, d.H, I_moe}),
                "expert_down_weights shape mismatch");
    if (qkv_bias_opt.has_value()) {
        check_bf16_cuda_contig(qkv_bias_opt.value(), "qkv_bias");
        TORCH_CHECK(qkv_bias_opt.value().sizes() == torch::IntArrayRef({d.L, d.qkv_dim}), "qkv_bias shape mismatch");
    }

    auto opts_bf16 = hidden_states_seq.options();
    auto opts_f32 = opts_bf16.dtype(torch::kFloat32);
    const int64_t up_width = std::max(I_shared, std::max(d.qkv_dim, d.H));

    torch::Tensor norm_2d = torch::empty({d.M, d.H}, opts_bf16);
    torch::Tensor shared_gate_2d = torch::empty({d.M, I_shared}, opts_bf16);
    torch::Tensor scratch_up = torch::empty({d.M, up_width}, opts_bf16);
    torch::Tensor shared_out_2d = torch::empty({d.M, d.H}, opts_bf16);
    torch::Tensor routed_out_f32 = torch::empty({d.M, d.H}, opts_f32);
    torch::Tensor moe_act_buf = torch::empty({d.M * top_k, I_moe}, opts_bf16);
#if !QIMENG_HAS_GROUPED_MM
    torch::Tensor moe_gu_buf = torch::empty({d.M * top_k, 2 * I_moe}, opts_bf16);
    torch::Tensor moe_down_buf = torch::empty({d.M * top_k, d.H}, opts_bf16);
#endif

    torch::Tensor flat_up = scratch_up.view({-1});
    torch::Tensor shared_up_2d = flat_up.slice(0, 0, d.M * I_shared).view({d.M, I_shared});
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
            nullptr, nullptr, hidden_ptr, q_out_ptr,
            k_cache_base + l * k_cache.stride(0), v_cache_base + l * v_cache.stride(0),
            nullptr, nullptr, norm_ptr, mlp_ln_base + l * d.H, cos_ptr, sin_ptr, eps, stream
        );

        // Shared expert + sigmoid gate
        at::mm_out(shared_gate_2d, norm_2d, shared_gate_proj_weights[l].t());
        at::mm_out(shared_up_2d, norm_2d, shared_up_proj_weights[l].t());
        launch_swiglu_inplace(bf16_ptr(shared_gate_2d), bf16_cptr(shared_up_2d), d.M * I_shared, stream);
        at::mm_out(shared_out_2d, shared_gate_2d, shared_down_proj_weights[l].t());

        torch::Tensor norm_f32 = norm_2d.to(torch::kFloat32);
        torch::Tensor sg_scale = at::sigmoid(
            at::mm(norm_f32, shared_gate_weights[l].view({1, d.H}).to(torch::kFloat32).t())
        ).to(torch::kBFloat16);
        shared_out_2d.mul_(sg_scale);

        // Router (FP32) + routed experts
        torch::Tensor routing_probs = at::softmax(
            at::mm(norm_f32, router_weights[l].to(torch::kFloat32).t()), -1
        );
        auto topk_res = at::topk(routing_probs, top_k, -1);
        torch::Tensor top_probs_f32 = std::get<0>(topk_res);
        torch::Tensor selected = std::get<1>(topk_res);
        if (norm_topk_prob) {
            top_probs_f32 = top_probs_f32 / top_probs_f32.sum(-1, true);
        }
        torch::Tensor top_probs = top_probs_f32.to(torch::kBFloat16);

        auto sort_res = at::sort(selected.reshape({-1}));
        torch::Tensor sorted_exp = std::get<0>(sort_res);
        torch::Tensor perm = std::get<1>(sort_res);
        torch::Tensor token_ids = at::div(perm, top_k, "floor");
        torch::Tensor flat_probs = top_probs.reshape({-1}).index_select(0, perm);
        torch::Tensor sorted_norm = norm_2d.index_select(0, token_ids);

        routed_out_f32.zero_();
#if QIMENG_HAS_GROUPED_MM
        torch::Tensor offs = at::bincount(sorted_exp, std::nullopt, E).cumsum(0).to(torch::kInt32);
        torch::Tensor gu_all = at::_grouped_mm(
            sorted_norm, expert_gate_up_weights[l].transpose(1, 2), offs
        );
        launch_swiglu_packed(bf16_cptr(gu_all), bf16_ptr(moe_act_buf), d.M * top_k, I_moe, stream);
        torch::Tensor h_all = at::_grouped_mm(
            moe_act_buf, expert_down_weights[l].transpose(1, 2), offs
        );
        h_all.mul_(flat_probs.unsqueeze(1));
        routed_out_f32.index_add_(0, token_ids, h_all.to(torch::kFloat32));
#else
        torch::Tensor counts_cpu = at::bincount(sorted_exp, std::nullopt, E).to(torch::kCPU);
        const int64_t* counts_ptr = counts_cpu.data_ptr<int64_t>();
        int64_t offset = 0;
        for (int64_t e = 0; e < E; ++e) {
            const int64_t c = counts_ptr[e];
            if (c <= 0) continue;
            torch::Tensor x_e = sorted_norm.slice(0, offset, offset + c);
            torch::Tensor gu_e = moe_gu_buf.slice(0, 0, c);
            torch::Tensor act_e = moe_act_buf.slice(0, 0, c);
            torch::Tensor h_e = moe_down_buf.slice(0, 0, c);
            at::mm_out(gu_e, x_e, expert_gate_up_weights[l][e].t());
            launch_swiglu_packed(bf16_cptr(gu_e), bf16_ptr(act_e), c, I_moe, stream);
            at::mm_out(h_e, act_e, expert_down_weights[l][e].t());
            h_e.mul_(flat_probs.slice(0, offset, offset + c).unsqueeze(1));
            routed_out_f32.index_add_(0, token_ids.slice(0, offset, offset + c), h_e.to(torch::kFloat32));
            offset += c;
        }
#endif

        if (l + 1 == d.L) {
            if (routed_out_last_opt.has_value()) {
                routed_out_last_opt.value().copy_(routed_out_f32[d.M - 1].to(routed_out_last_opt.value().dtype()));
            }
            if (shared_out_last_opt.has_value()) {
                shared_out_last_opt.value().copy_(shared_out_2d[d.M - 1].to(shared_out_last_opt.value().dtype()));
            }
            if (expert_indices_last_opt.has_value()) {
                expert_indices_last_opt.value().copy_(selected[d.M - 1].to(expert_indices_last_opt.value().dtype()));
            }
            if (expert_weights_last_opt.has_value()) {
                expert_weights_last_opt.value().copy_(top_probs[d.M - 1].to(expert_weights_last_opt.value().dtype()));
            }
        }

        shared_out_2d.add_(routed_out_f32.to(torch::kBFloat16));
        if (l + 1 < d.L) {
            launch_fused_residual_add_rmsnorm(
                hidden_ptr, bf16_cptr(shared_out_2d), attn_ln_base + (l + 1) * d.H, norm_ptr, d.M, d.H, eps, stream
            );
        } else {
            launch_residual_add(hidden_ptr, bf16_cptr(shared_out_2d), d.M * d.H, stream);
        }
    }

    torch::Tensor lm_norm_2d = norm_2d.slice(0, 0, d.B);
    run_final_lmhead(
        d, hidden_ptr, prompt_lens, lm_head_norm_weights, lm_head_weights,
        hidden_states_last, lm_norm_2d, logits_out, eps, stream
    );
}

}  // namespace qimeng_prefill
