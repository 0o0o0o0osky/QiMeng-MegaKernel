#pragma once

#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>

#include <algorithm>
#include <cstdint>
#include <optional>
#include "prefill_ops.cuh"

namespace qimeng_prefill {

static inline bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 15u) == 0;
}

static inline bool is_aligned_4(const void* ptr) {
    return (reinterpret_cast<uintptr_t>(ptr) & 3u) == 0;
}

static inline void check_bf16_cuda_contig(const torch::Tensor& t, const char* name) {
    TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
    TORCH_CHECK(t.scalar_type() == torch::kBFloat16, name, " must be bfloat16");
    TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
}

static inline __nv_bfloat16* bf16_ptr(torch::Tensor& t) {
    return reinterpret_cast<__nv_bfloat16*>(t.data_ptr<at::BFloat16>());
}

static inline const __nv_bfloat16* bf16_cptr(const torch::Tensor& t) {
    return reinterpret_cast<const __nv_bfloat16*>(t.data_ptr<at::BFloat16>());
}

static inline void launch_rmsnorm(
    const __nv_bfloat16* inp,
    const __nv_bfloat16* weight,
    __nv_bfloat16* out,
    int64_t M,
    int64_t H,
    float eps,
    cudaStream_t stream
) {
    if (M == 0) return;
    const bool aligned = is_aligned_16(inp) && is_aligned_16(weight) && is_aligned_16(out);
    const unsigned int grid = static_cast<unsigned int>(M);
    if (aligned && H == 2048) {
        rmsnorm_bf16_vec_kernel<2048, 256><<<grid, 256, 0, stream>>>(inp, weight, out, eps);
    } else if (aligned && H == 1024) {
        rmsnorm_bf16_vec_kernel<1024, 128><<<grid, 128, 0, stream>>>(inp, weight, out, eps);
    } else if (aligned && H == 3072) {
        rmsnorm_bf16_vec_kernel<3072, 384><<<grid, 384, 0, stream>>>(inp, weight, out, eps);
    } else if (aligned && H == 4096) {
        rmsnorm_bf16_vec_kernel<4096, 256><<<grid, 256, 0, stream>>>(inp, weight, out, eps);
    } else {
        rmsnorm_bf16_generic_kernel<256><<<grid, 256, 0, stream>>>(inp, weight, out, H, eps);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static inline void launch_fused_residual_add_rmsnorm(
    __nv_bfloat16* hidden,
    const __nv_bfloat16* residual,
    const __nv_bfloat16* weight,
    __nv_bfloat16* norm_out,
    int64_t M,
    int64_t H,
    float eps,
    cudaStream_t stream
) {
    if (M == 0) return;
    const bool aligned =
        is_aligned_16(hidden) && is_aligned_16(residual) &&
        is_aligned_16(weight) && is_aligned_16(norm_out);
    const unsigned int grid = static_cast<unsigned int>(M);
    if (aligned && H == 2048) {
        fused_residual_add_rmsnorm_bf16_vec_kernel<2048, 256><<<grid, 256, 0, stream>>>(
            hidden, residual, weight, norm_out, eps
        );
    } else if (aligned && H == 1024) {
        fused_residual_add_rmsnorm_bf16_vec_kernel<1024, 128><<<grid, 128, 0, stream>>>(
            hidden, residual, weight, norm_out, eps
        );
    } else if (aligned && H == 3072) {
        fused_residual_add_rmsnorm_bf16_vec_kernel<3072, 384><<<grid, 384, 0, stream>>>(
            hidden, residual, weight, norm_out, eps
        );
    } else if (aligned && H == 4096) {
        fused_residual_add_rmsnorm_bf16_vec_kernel<4096, 256><<<grid, 256, 0, stream>>>(
            hidden, residual, weight, norm_out, eps
        );
    } else {
        fused_residual_add_rmsnorm_bf16_generic_kernel<256><<<grid, 256, 0, stream>>>(
            hidden, residual, weight, norm_out, H, eps
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static inline void launch_residual_add(
    __nv_bfloat16* hidden,
    const __nv_bfloat16* residual,
    int64_t numel,
    cudaStream_t stream
) {
    if (numel == 0) return;
    constexpr int kThreads = 256;
    if ((numel & 7) == 0 && is_aligned_16(hidden) && is_aligned_16(residual)) {
        const int64_t num_vec8 = numel / 8;
        const unsigned int blocks = static_cast<unsigned int>((num_vec8 + kThreads - 1) / kThreads);
        residual_add_bf16_vec8_kernel<<<blocks, kThreads, 0, stream>>>(hidden, residual, num_vec8);
    } else {
        const unsigned int blocks = static_cast<unsigned int>((numel + kThreads - 1) / kThreads);
        residual_add_bf16_scalar_kernel<<<blocks, kThreads, 0, stream>>>(hidden, residual, numel);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static inline void launch_split_qkv_rope_write_cache(
    const __nv_bfloat16* qkv,
    const float* rope_cos,
    const float* rope_sin,
    const __nv_bfloat16* q_norm_w,
    const __nv_bfloat16* k_norm_w,
    float qk_norm_eps,
    __nv_bfloat16* q_out,
    __nv_bfloat16* k_cache_layer,
    __nv_bfloat16* v_cache_layer,
    __nv_bfloat16* k_cache_decode_layer,
    __nv_bfloat16* v_cache_decode_layer,
    int64_t B,
    int64_t S,
    int64_t kv_seq_len,
    int64_t n_heads,
    int64_t n_kv_heads,
    int64_t head_dim,
    cudaStream_t stream
) {
    TORCH_CHECK(head_dim == 64 || head_dim == 128,
                "split_qkv_rope_write_cache supports head_dim in {64, 128}, got ", head_dim);
    TORCH_CHECK(is_aligned_4(qkv) && is_aligned_4(q_out) &&
                is_aligned_4(k_cache_layer) && is_aligned_4(v_cache_layer),
                "split_qkv_rope_write_cache requires 4-byte aligned BF16 buffers");

    const bool write_decode = (k_cache_decode_layer != nullptr && v_cache_decode_layer != nullptr);
    const bool has_qk_norm = (q_norm_w != nullptr && k_norm_w != nullptr);
    if (write_decode) {
        TORCH_CHECK(is_aligned_4(k_cache_decode_layer) && is_aligned_4(v_cache_decode_layer),
                    "split_qkv_rope_write_cache requires 4-byte aligned decode KV caches");
    }

    const unsigned int grid = static_cast<unsigned int>(B * S);
    constexpr int kWarps = 8;
    constexpr int kThreads = kWarps * kWarpSize;

    auto dispatch = [&]<int kHD, bool kWD, bool kQN>() {
        split_qkv_rope_write_cache_kernel<kHD, kWD, kQN, kWarps><<<grid, kThreads, 0, stream>>>(
            qkv, rope_cos, rope_sin, q_norm_w, k_norm_w, qk_norm_eps,
            q_out, k_cache_layer, v_cache_layer,
            kWD ? k_cache_decode_layer : nullptr,
            kWD ? v_cache_decode_layer : nullptr,
            S, kv_seq_len, n_heads, n_kv_heads
        );
    };

    if (head_dim == 64) {
        if (write_decode) {
            if (has_qk_norm) dispatch.template operator()<64, true, true>();
            else dispatch.template operator()<64, true, false>();
        } else {
            if (has_qk_norm) dispatch.template operator()<64, false, true>();
            else dispatch.template operator()<64, false, false>();
        }
    } else {
        if (write_decode) {
            if (has_qk_norm) dispatch.template operator()<128, true, true>();
            else dispatch.template operator()<128, true, false>();
        } else {
            if (has_qk_norm) dispatch.template operator()<128, false, true>();
            else dispatch.template operator()<128, false, false>();
        }
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static inline void launch_swiglu_inplace(
    __nv_bfloat16* gate_and_out,
    const __nv_bfloat16* up,
    int64_t numel,
    cudaStream_t stream
) {
    if (numel == 0) return;
    constexpr int kThreads = 256;
    if ((numel & 7) == 0 && is_aligned_16(gate_and_out) && is_aligned_16(up)) {
        const int64_t num_vec8 = numel / 8;
        const unsigned int blocks = static_cast<unsigned int>((num_vec8 + kThreads - 1) / kThreads);
        swiglu_bf16_vec8_kernel<<<blocks, kThreads, 0, stream>>>(gate_and_out, up, num_vec8);
    } else {
        const unsigned int blocks = static_cast<unsigned int>((numel + kThreads - 1) / kThreads);
        swiglu_bf16_scalar_kernel<<<blocks, kThreads, 0, stream>>>(gate_and_out, up, numel);
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static inline void launch_swiglu_packed(
    const __nv_bfloat16* gate_up,
    __nv_bfloat16* out,
    int64_t M,
    int64_t I,
    cudaStream_t stream
) {
    const int64_t total = M * I;
    if (total == 0) return;
    constexpr int kThreads = 256;
    const unsigned int blocks = static_cast<unsigned int>((total + kThreads - 1) / kThreads);
    swiglu_packed_bf16_kernel<<<blocks, kThreads, 0, stream>>>(gate_up, out, M, I);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

static inline void launch_gather_last_rmsnorm(
    const __nv_bfloat16* hidden_seq,
    const int64_t* prompt_lens,
    const __nv_bfloat16* lm_head_norm_weight,
    __nv_bfloat16* hidden_last,
    __nv_bfloat16* norm_out,
    int64_t B,
    int64_t S,
    int64_t H,
    float eps,
    cudaStream_t stream
) {
    if (B == 0) return;
    const bool aligned =
        is_aligned_16(hidden_seq) && is_aligned_16(lm_head_norm_weight) &&
        is_aligned_16(hidden_last) && is_aligned_16(norm_out);
    const unsigned int grid = static_cast<unsigned int>(B);
    if (aligned && H == 2048) {
        gather_last_rmsnorm_bf16_vec_kernel<2048, 256><<<grid, 256, 0, stream>>>(
            hidden_seq, prompt_lens, lm_head_norm_weight, hidden_last, norm_out, S, eps
        );
    } else if (aligned && H == 1024) {
        gather_last_rmsnorm_bf16_vec_kernel<1024, 128><<<grid, 128, 0, stream>>>(
            hidden_seq, prompt_lens, lm_head_norm_weight, hidden_last, norm_out, S, eps
        );
    } else if (aligned && H == 3072) {
        gather_last_rmsnorm_bf16_vec_kernel<3072, 384><<<grid, 384, 0, stream>>>(
            hidden_seq, prompt_lens, lm_head_norm_weight, hidden_last, norm_out, S, eps
        );
    } else if (aligned && H == 4096) {
        gather_last_rmsnorm_bf16_vec_kernel<4096, 256><<<grid, 256, 0, stream>>>(
            hidden_seq, prompt_lens, lm_head_norm_weight, hidden_last, norm_out, S, eps
        );
    } else {
        gather_last_rmsnorm_bf16_generic_kernel<256><<<grid, 256, 0, stream>>>(
            hidden_seq, prompt_lens, lm_head_norm_weight, hidden_last, norm_out, S, H, eps
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// Validated common sequence/attention dimensions shared by dense and MoE prefill.
struct PrefillDims {
    int64_t L, B, S, M, kv_seq_len, H, n_heads, n_kv_heads, head_dim, attn_dim, qkv_dim, V;
};

static inline PrefillDims validate_common_prefill_tensors(
    const torch::Tensor& hidden_states_seq,
    const torch::Tensor& prefill_q_seq,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const torch::Tensor& hidden_states_last,
    const torch::Tensor& logits_out,
    const torch::Tensor& prompt_lens,
    const torch::Tensor& attn_norm_weights,
    const torch::Tensor& qkv_weights,
    const torch::Tensor& o_proj_weights,
    const torch::Tensor& mlp_norm_weights,
    const torch::Tensor& lm_head_norm_weights,
    const torch::Tensor& lm_head_weights,
    const torch::Tensor& rope_cos,
    const torch::Tensor& rope_sin
) {
    check_bf16_cuda_contig(hidden_states_seq, "hidden_states_seq");
    check_bf16_cuda_contig(prefill_q_seq, "prefill_q_seq");
    check_bf16_cuda_contig(k_cache, "k_cache");
    check_bf16_cuda_contig(v_cache, "v_cache");
    check_bf16_cuda_contig(hidden_states_last, "hidden_states_last");
    check_bf16_cuda_contig(logits_out, "logits_out");
    check_bf16_cuda_contig(attn_norm_weights, "attn_norm_weights");
    check_bf16_cuda_contig(qkv_weights, "qkv_weights");
    check_bf16_cuda_contig(o_proj_weights, "o_proj_weights");
    check_bf16_cuda_contig(mlp_norm_weights, "mlp_norm_weights");
    check_bf16_cuda_contig(lm_head_norm_weights, "lm_head_norm_weights");
    check_bf16_cuda_contig(lm_head_weights, "lm_head_weights");
    TORCH_CHECK(rope_cos.is_cuda() && rope_cos.scalar_type() == torch::kFloat32 && rope_cos.is_contiguous(),
                "rope_cos must be contiguous float32 CUDA");
    TORCH_CHECK(rope_sin.is_cuda() && rope_sin.scalar_type() == torch::kFloat32 && rope_sin.is_contiguous(),
                "rope_sin must be contiguous float32 CUDA");
    TORCH_CHECK(prompt_lens.is_cuda() && prompt_lens.scalar_type() == torch::kInt64 && prompt_lens.is_contiguous(),
                "prompt_lens must be contiguous int64 CUDA");
    TORCH_CHECK(k_cache.dim() == 5 && v_cache.dim() == 5 && k_cache.sizes() == v_cache.sizes(),
                "k_cache and v_cache must be matching rank-5 [L, B, kv_seq_len, H_kv, D]");

    PrefillDims d{};
    d.L = k_cache.size(0);
    d.B = k_cache.size(1);
    d.kv_seq_len = k_cache.size(2);
    d.n_kv_heads = k_cache.size(3);
    d.head_dim = k_cache.size(4);
    TORCH_CHECK(d.L > 0 && d.B > 0 && d.n_kv_heads > 0, "Invalid KV cache dimensions");
    TORCH_CHECK(d.head_dim == 64 || d.head_dim == 128,
                "prefill supports head_dim in {64, 128}, got ", d.head_dim);

    TORCH_CHECK(hidden_states_seq.dim() == 2 || hidden_states_seq.dim() == 3,
                "hidden_states_seq must be [S, H] or [B, S, H]");
    if (hidden_states_seq.dim() == 2) {
        TORCH_CHECK(d.B == 1, "2D hidden_states_seq requires B == 1");
    } else {
        TORCH_CHECK(hidden_states_seq.size(0) == d.B, "hidden_states_seq batch dim must match k_cache");
    }
    d.S = (hidden_states_seq.dim() == 2) ? hidden_states_seq.size(0) : hidden_states_seq.size(1);
    d.H = hidden_states_seq.size(-1);
    d.M = d.B * d.S;
    TORCH_CHECK(d.S > 0 && d.H > 0 && d.kv_seq_len >= d.S, "Invalid seq_len/hidden_size/kv_seq_len");

    TORCH_CHECK(prefill_q_seq.dim() == 3 || prefill_q_seq.dim() == 4,
                "prefill_q_seq must be [S, H_q, D] or [B, S, H_q, D]");
    if (prefill_q_seq.dim() == 3) {
        TORCH_CHECK(d.B == 1 && prefill_q_seq.size(0) == d.S && prefill_q_seq.size(2) == d.head_dim,
                    "3D prefill_q_seq shape mismatch");
    } else {
        TORCH_CHECK(prefill_q_seq.size(0) == d.B && prefill_q_seq.size(1) == d.S &&
                    prefill_q_seq.size(3) == d.head_dim, "4D prefill_q_seq shape mismatch");
    }
    d.n_heads = prefill_q_seq.size(-2);
    d.attn_dim = d.n_heads * d.head_dim;
    d.qkv_dim = qkv_weights.size(1);
    d.V = lm_head_weights.size(0);
    TORCH_CHECK(d.n_heads > 0 && (d.n_heads % d.n_kv_heads) == 0,
                "n_heads must be a positive multiple of n_kv_heads");
    TORCH_CHECK(d.qkv_dim == (d.n_heads + 2 * d.n_kv_heads) * d.head_dim, "qkv_weights out dim mismatch");

    TORCH_CHECK(attn_norm_weights.sizes() == torch::IntArrayRef({d.L, d.H}), "attn_norm_weights shape mismatch");
    TORCH_CHECK(qkv_weights.sizes() == torch::IntArrayRef({d.L, d.qkv_dim, d.H}), "qkv_weights shape mismatch");
    TORCH_CHECK(o_proj_weights.sizes() == torch::IntArrayRef({d.L, d.H, d.attn_dim}), "o_proj_weights shape mismatch");
    TORCH_CHECK(mlp_norm_weights.sizes() == torch::IntArrayRef({d.L, d.H}), "mlp_norm_weights shape mismatch");
    TORCH_CHECK(lm_head_norm_weights.sizes() == torch::IntArrayRef({d.H}), "lm_head_norm_weights shape mismatch");
    TORCH_CHECK(lm_head_weights.sizes() == torch::IntArrayRef({d.V, d.H}), "lm_head_weights shape mismatch");
    TORCH_CHECK(prompt_lens.numel() == d.B, "prompt_lens must have B elements");
    TORCH_CHECK(hidden_states_last.numel() == d.B * d.H, "hidden_states_last numel must equal B * H");
    TORCH_CHECK(logits_out.numel() == d.B * d.V, "logits_out numel must equal B * V");
    TORCH_CHECK(rope_cos.dim() == 2 && rope_sin.dim() == 2 &&
                rope_cos.size(0) >= d.S && rope_sin.size(0) >= d.S &&
                rope_cos.size(1) == d.head_dim && rope_sin.size(1) == d.head_dim,
                "rope_cos/rope_sin must have shape [>=S, head_dim]");
    return d;
}

// Shared attention sublayer: QKV(+bias) -> Split(+QK-Norm)+RoPE+KV -> BF16 SDPA -> OProj -> Residual+MLP RMSNorm.
static inline void run_attention_sublayer(
    int64_t l,
    const PrefillDims& d,
    const torch::Tensor& norm_2d,
    torch::Tensor& qkv_2d,
    torch::Tensor& proj_2d,
    const torch::Tensor& q_bhsd,
    const torch::Tensor& k_cache,
    const torch::Tensor& v_cache,
    const torch::Tensor& qkv_weights,
    const std::optional<torch::Tensor>& qkv_bias_opt,
    const torch::Tensor& o_proj_weights,
    const __nv_bfloat16* q_norm_ptr,
    const __nv_bfloat16* k_norm_ptr,
    __nv_bfloat16* hidden_ptr,
    __nv_bfloat16* q_out_ptr,
    __nv_bfloat16* k_layer_ptr,
    __nv_bfloat16* v_layer_ptr,
    __nv_bfloat16* k_dec_ptr,
    __nv_bfloat16* v_dec_ptr,
    __nv_bfloat16* norm_ptr,
    const __nv_bfloat16* mlp_ln_ptr,
    const float* cos_ptr,
    const float* sin_ptr,
    float eps,
    cudaStream_t stream
) {
    if (qkv_bias_opt.has_value()) {
        at::addmm_out(qkv_2d, qkv_bias_opt.value()[l], norm_2d, qkv_weights[l].t());
    } else {
        at::mm_out(qkv_2d, norm_2d, qkv_weights[l].t());
    }

    launch_split_qkv_rope_write_cache(
        bf16_cptr(qkv_2d), cos_ptr, sin_ptr, q_norm_ptr, k_norm_ptr, eps,
        q_out_ptr, k_layer_ptr, v_layer_ptr, k_dec_ptr, v_dec_ptr,
        d.B, d.S, d.kv_seq_len, d.n_heads, d.n_kv_heads, d.head_dim, stream
    );

    torch::Tensor k_bhsd = k_cache[l].slice(1, 0, d.S).transpose(1, 2);
    torch::Tensor v_bhsd = v_cache[l].slice(1, 0, d.S).transpose(1, 2);
    torch::Tensor attn_out = at::scaled_dot_product_attention(
        q_bhsd, k_bhsd, v_bhsd, std::nullopt, 0.0, true, std::nullopt, true
    );
    torch::Tensor attn_2d = attn_out.transpose(1, 2).reshape({d.M, d.attn_dim});
    at::mm_out(proj_2d, attn_2d, o_proj_weights[l].t());

    launch_fused_residual_add_rmsnorm(
        hidden_ptr, bf16_cptr(proj_2d), mlp_ln_ptr, norm_ptr, d.M, d.H, eps, stream
    );
}

// Shared tail: Gather last real token -> final RMSNorm -> LMHead GEMM -> logits_out.
static inline void run_final_lmhead(
    const PrefillDims& d,
    const __nv_bfloat16* hidden_ptr,
    const torch::Tensor& prompt_lens,
    const torch::Tensor& lm_head_norm_weights,
    const torch::Tensor& lm_head_weights,
    torch::Tensor& hidden_states_last,
    torch::Tensor& lm_norm_2d,
    torch::Tensor& logits_out,
    float eps,
    cudaStream_t stream
) {
    launch_gather_last_rmsnorm(
        hidden_ptr,
        prompt_lens.data_ptr<int64_t>(),
        bf16_cptr(lm_head_norm_weights),
        bf16_ptr(hidden_states_last),
        bf16_ptr(lm_norm_2d),
        d.B, d.S, d.H, eps, stream
    );
    torch::Tensor logits_2d = logits_out.view({d.B, d.V});
    at::mm_out(logits_2d, lm_norm_2d, lm_head_weights.t());
}

// Standalone op bindings for direct unit tests.
static inline torch::Tensor rmsnorm_bf16(torch::Tensor inp, torch::Tensor weight, double eps) {
    c10::cuda::CUDAGuard device_guard(inp.device());
    check_bf16_cuda_contig(inp, "inp");
    check_bf16_cuda_contig(weight, "weight");
    TORCH_CHECK(inp.dim() >= 1, "inp must be at least 1D");
    const int64_t H = inp.size(-1);
    TORCH_CHECK(H > 0 && weight.dim() == 1 && weight.size(0) == H,
                "weight must be 1D with size equal to inp.size(-1)");
    auto out = torch::empty_like(inp);
    launch_rmsnorm(
        bf16_cptr(inp), bf16_cptr(weight), bf16_ptr(out),
        inp.numel() / H, H, static_cast<float>(eps),
        at::cuda::getCurrentCUDAStream().stream()
    );
    return out;
}

static inline torch::Tensor fused_residual_add_rmsnorm_bf16(
    torch::Tensor hidden,
    torch::Tensor residual,
    torch::Tensor weight,
    double eps
) {
    c10::cuda::CUDAGuard device_guard(hidden.device());
    check_bf16_cuda_contig(hidden, "hidden");
    check_bf16_cuda_contig(residual, "residual");
    check_bf16_cuda_contig(weight, "weight");
    TORCH_CHECK(hidden.dim() >= 1 && hidden.sizes() == residual.sizes(),
                "hidden and residual must have identical shapes");
    const int64_t H = hidden.size(-1);
    TORCH_CHECK(H > 0 && weight.dim() == 1 && weight.size(0) == H,
                "weight must be 1D with size equal to hidden.size(-1)");
    auto out = torch::empty_like(hidden);
    launch_fused_residual_add_rmsnorm(
        bf16_ptr(hidden), bf16_cptr(residual), bf16_cptr(weight), bf16_ptr(out),
        hidden.numel() / H, H, static_cast<float>(eps),
        at::cuda::getCurrentCUDAStream().stream()
    );
    return out;
}

static inline void swiglu_inplace_bf16(torch::Tensor gate_and_out, torch::Tensor up) {
    c10::cuda::CUDAGuard device_guard(gate_and_out.device());
    check_bf16_cuda_contig(gate_and_out, "gate_and_out");
    check_bf16_cuda_contig(up, "up");
    TORCH_CHECK(gate_and_out.sizes() == up.sizes(), "gate_and_out and up must have matching shapes");
    launch_swiglu_inplace(
        bf16_ptr(gate_and_out), bf16_cptr(up), gate_and_out.numel(),
        at::cuda::getCurrentCUDAStream().stream()
    );
}

}  // namespace qimeng_prefill
