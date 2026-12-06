#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdint>

namespace qimeng_prefill {

static constexpr int kWarpSize = 32;

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_xor_sync(0xffffffffu, val, offset);
    }
    return val;
}

template <int kThreads>
__device__ __forceinline__ float block_reduce_sum(float val) {
    static_assert(kThreads % kWarpSize == 0);
    constexpr int kWarps = kThreads / kWarpSize;
    static_assert(kWarps <= kWarpSize, "block_reduce_sum supports up to 1024 threads");
    __shared__ float smem[kWarps];

    const int lane = threadIdx.x & (kWarpSize - 1);
    const int wid = threadIdx.x >> 5;
    val = warp_reduce_sum(val);
    if (lane == 0) {
        smem[wid] = val;
    }
    __syncthreads();

    float total = 0.0f;
    if (wid == 0) {
        total = (lane < kWarps) ? smem[lane] : 0.0f;
        total = warp_reduce_sum(total);
        if (lane == 0) {
            smem[0] = total;
        }
    }
    __syncthreads();
    return smem[0];
}

// ---------------------------------------------------------------------------
// 1. Fused RMSNorm (BF16)
// Exact HF/PyTorch rounding: FP32 variance & rsqrt -> round (x * rstd) to BF16 ->
// multiply by BF16 weight -> BF16 output.
// Single-pass register-resident vectorized kernel for common hidden sizes
// (1024, 2048, 3072, 4096) plus generic fallback for any hidden size/alignment.
// ---------------------------------------------------------------------------
template <int kHidden, int kThreads = 256>
__global__ void rmsnorm_bf16_vec_kernel(
    const __nv_bfloat16* __restrict__ inp,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    float eps
) {
    static_assert(kHidden % (kThreads * 8) == 0);
    constexpr int kChunks = kHidden / (kThreads * 8);
    constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t tid = static_cast<int64_t>(threadIdx.x);
    const int64_t row_base = row * kHidden;

    float xf[kChunks][8];
    float local_sq = 0.0f;
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
        const int64_t col = (static_cast<int64_t>(c) * kThreads + tid) * 8;
        const uint4 x_vec = *reinterpret_cast<const uint4*>(inp + row_base + col);
        const __nv_bfloat16* x_bf16 = reinterpret_cast<const __nv_bfloat16*>(&x_vec);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            xf[c][i] = __bfloat162float(x_bf16[i]);
            local_sq += xf[c][i] * xf[c][i];
        }
    }

    const float total_sq = block_reduce_sum<kThreads>(local_sq);
    const float rstd = rsqrtf(total_sq * kInvHidden + eps);

#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
        const int64_t col = (static_cast<int64_t>(c) * kThreads + tid) * 8;
        const uint4 w_vec = *reinterpret_cast<const uint4*>(weight + col);
        const __nv_bfloat16* w_bf16 = reinterpret_cast<const __nv_bfloat16*>(&w_vec);

        uint4 y_vec;
        __nv_bfloat16* y_bf16 = reinterpret_cast<__nv_bfloat16*>(&y_vec);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __nv_bfloat16 normed = __float2bfloat16(xf[c][i] * rstd);
            y_bf16[i] = __float2bfloat16(__bfloat162float(w_bf16[i]) * __bfloat162float(normed));
        }
        *reinterpret_cast<uint4*>(out + row_base + col) = y_vec;
    }
}

template <int kThreads = 256>
__global__ void rmsnorm_bf16_generic_kernel(
    const __nv_bfloat16* __restrict__ inp,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ out,
    int64_t H,
    float eps
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t tid = static_cast<int64_t>(threadIdx.x);
    const __nv_bfloat16* x_row = inp + row * H;
    __nv_bfloat16* y_row = out + row * H;

    float local_sq = 0.0f;
    for (int64_t j = tid; j < H; j += kThreads) {
        const float v = __bfloat162float(x_row[j]);
        local_sq += v * v;
    }
    const float total_sq = block_reduce_sum<kThreads>(local_sq);
    const float rstd = rsqrtf(total_sq / static_cast<float>(H) + eps);

    for (int64_t j = tid; j < H; j += kThreads) {
        const __nv_bfloat16 normed = __float2bfloat16(__bfloat162float(x_row[j]) * rstd);
        y_row[j] = __float2bfloat16(__bfloat162float(weight[j]) * __bfloat162float(normed));
    }
}

// ---------------------------------------------------------------------------
// 2. Fused Residual Add + RMSNorm (BF16)
// Computes in one global memory pass:
//   hidden[m, j] = bf16(hidden[m, j] + residual[m, j])
//   norm_out[m, j] = rmsnorm(hidden[m, :], weight, eps)
// Matches PyTorch exact BF16 boundary between residual add and RMSNorm.
// ---------------------------------------------------------------------------
template <int kHidden, int kThreads = 256>
__global__ void fused_residual_add_rmsnorm_bf16_vec_kernel(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ norm_out,
    float eps
) {
    static_assert(kHidden % (kThreads * 8) == 0);
    constexpr int kChunks = kHidden / (kThreads * 8);
    constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);

    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t tid = static_cast<int64_t>(threadIdx.x);
    const int64_t row_base = row * kHidden;

    float hf[kChunks][8];
    float local_sq = 0.0f;
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
        const int64_t col = (static_cast<int64_t>(c) * kThreads + tid) * 8;
        const uint4 h_vec = *reinterpret_cast<const uint4*>(hidden + row_base + col);
        const uint4 r_vec = *reinterpret_cast<const uint4*>(residual + row_base + col);
        const __nv_bfloat16* h_bf16 = reinterpret_cast<const __nv_bfloat16*>(&h_vec);
        const __nv_bfloat16* r_bf16 = reinterpret_cast<const __nv_bfloat16*>(&r_vec);

        uint4 h_new_vec;
        __nv_bfloat16* h_new_bf16 = reinterpret_cast<__nv_bfloat16*>(&h_new_vec);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __nv_bfloat16 s = __float2bfloat16(
                __bfloat162float(h_bf16[i]) + __bfloat162float(r_bf16[i])
            );
            h_new_bf16[i] = s;
            hf[c][i] = __bfloat162float(s);
            local_sq += hf[c][i] * hf[c][i];
        }
        *reinterpret_cast<uint4*>(hidden + row_base + col) = h_new_vec;
    }

    const float total_sq = block_reduce_sum<kThreads>(local_sq);
    const float rstd = rsqrtf(total_sq * kInvHidden + eps);

#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
        const int64_t col = (static_cast<int64_t>(c) * kThreads + tid) * 8;
        const uint4 w_vec = *reinterpret_cast<const uint4*>(weight + col);
        const __nv_bfloat16* w_bf16 = reinterpret_cast<const __nv_bfloat16*>(&w_vec);

        uint4 y_vec;
        __nv_bfloat16* y_bf16 = reinterpret_cast<__nv_bfloat16*>(&y_vec);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __nv_bfloat16 normed = __float2bfloat16(hf[c][i] * rstd);
            y_bf16[i] = __float2bfloat16(__bfloat162float(w_bf16[i]) * __bfloat162float(normed));
        }
        *reinterpret_cast<uint4*>(norm_out + row_base + col) = y_vec;
    }
}

template <int kThreads = 256>
__global__ void fused_residual_add_rmsnorm_bf16_generic_kernel(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ residual,
    const __nv_bfloat16* __restrict__ weight,
    __nv_bfloat16* __restrict__ norm_out,
    int64_t H,
    float eps
) {
    const int64_t row = static_cast<int64_t>(blockIdx.x);
    const int64_t tid = static_cast<int64_t>(threadIdx.x);
    __nv_bfloat16* h_row = hidden + row * H;
    const __nv_bfloat16* r_row = residual + row * H;
    __nv_bfloat16* y_row = norm_out + row * H;

    float local_sq = 0.0f;
    for (int64_t j = tid; j < H; j += kThreads) {
        const __nv_bfloat16 s = __float2bfloat16(
            __bfloat162float(h_row[j]) + __bfloat162float(r_row[j])
        );
        h_row[j] = s;
        const float v = __bfloat162float(s);
        local_sq += v * v;
    }
    const float total_sq = block_reduce_sum<kThreads>(local_sq);
    const float rstd = rsqrtf(total_sq / static_cast<float>(H) + eps);

    for (int64_t j = tid; j < H; j += kThreads) {
        const __nv_bfloat16 normed = __float2bfloat16(__bfloat162float(h_row[j]) * rstd);
        y_row[j] = __float2bfloat16(__bfloat162float(weight[j]) * __bfloat162float(normed));
    }
}

// ---------------------------------------------------------------------------
// 3. In-place residual add (BF16) for final layer: vectorized + scalar fallback
// ---------------------------------------------------------------------------
__global__ void residual_add_bf16_vec8_kernel(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ residual,
    int64_t num_vec8
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_vec8) return;

    uint4 h_vec = reinterpret_cast<const uint4*>(hidden)[idx];
    const uint4 r_vec = reinterpret_cast<const uint4*>(residual)[idx];
    __nv_bfloat16* h_bf16 = reinterpret_cast<__nv_bfloat16*>(&h_vec);
    const __nv_bfloat16* r_bf16 = reinterpret_cast<const __nv_bfloat16*>(&r_vec);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        h_bf16[i] = __float2bfloat16(
            __bfloat162float(h_bf16[i]) + __bfloat162float(r_bf16[i])
        );
    }
    reinterpret_cast<uint4*>(hidden)[idx] = h_vec;
}

__global__ void residual_add_bf16_scalar_kernel(
    __nv_bfloat16* __restrict__ hidden,
    const __nv_bfloat16* __restrict__ residual,
    int64_t numel
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;
    hidden[idx] = __float2bfloat16(
        __bfloat162float(hidden[idx]) + __bfloat162float(residual[idx])
    );
}

// ---------------------------------------------------------------------------
// 4. Fused Split-QKV + Interleaved RoPE + Direct KV Cache & Decode-Cache Write
//
// Input:
//   qkv:      [B * S, (n_heads + 2 * n_kv_heads) * kHeadDim] (bf16)
//   rope_cos: [max_pos, kHeadDim] (fp32, interleaved)
//   rope_sin: [max_pos, kHeadDim] (fp32, interleaved)
//
// Outputs:
//   q_out:               [B, S, n_heads, kHeadDim] (bf16, contiguous)
//   k_cache_layer:       [B, kv_seq_len, n_kv_heads, kHeadDim] (bf16)
//   v_cache_layer:       [B, kv_seq_len, n_kv_heads, kHeadDim] (bf16)
//   k_cache_decode_layer (optional, non-null when kWriteDecodeCache):
//                        [BATCH_CAP, n_kv_heads, kv_seq_len, kHeadDim] (bf16)
//   v_cache_decode_layer (optional, non-null when kWriteDecodeCache):
//                        [BATCH_CAP, n_kv_heads, kv_seq_len, kHeadDim] (bf16)
//
// Supports kHeadDim = 64 (1 pair/lane) and kHeadDim = 128 (2 pairs/lane).
// Optional per-head RMSNorm (kHasQKNorm, e.g. Qwen3) runs in FP32 in registers
// immediately before interleaved RoPE with zero extra memory traffic.
// Every read and write is a 100% coalesced 128-byte aligned warp transaction.
// ---------------------------------------------------------------------------
template <int kHeadDim, bool kWriteDecodeCache, bool kHasQKNorm = false, int kWarps = 8>
__global__ void split_qkv_rope_write_cache_kernel(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ rope_cos,
    const float* __restrict__ rope_sin,
    const __nv_bfloat16* __restrict__ q_norm_w,
    const __nv_bfloat16* __restrict__ k_norm_w,
    float qk_norm_eps,
    __nv_bfloat16* __restrict__ q_out,
    __nv_bfloat16* __restrict__ k_cache_layer,
    __nv_bfloat16* __restrict__ v_cache_layer,
    __nv_bfloat16* __restrict__ k_cache_decode_layer,
    __nv_bfloat16* __restrict__ v_cache_decode_layer,
    int64_t seq_len,
    int64_t kv_seq_len,
    int64_t n_heads,
    int64_t n_kv_heads
) {
    static_assert(kHeadDim == 64 || kHeadDim == 128);
    static_assert(kWarps * kWarpSize >= kHeadDim);
    constexpr int kPairsPerLane = (kHeadDim / 2) / kWarpSize;
    constexpr float kInvHeadDim = 1.0f / static_cast<float>(kHeadDim);

    const int64_t token_idx = static_cast<int64_t>(blockIdx.x);  // 0 .. B*S - 1
    const int64_t b = token_idx / seq_len;
    const int64_t s = token_idx - b * seq_len;

    __shared__ float s_cos[kHeadDim];
    __shared__ float s_sin[kHeadDim];
    __shared__ float s_qn[kHasQKNorm ? kHeadDim : 1];
    __shared__ float s_kn[kHasQKNorm ? kHeadDim : 1];
    if (threadIdx.x < kHeadDim) {
        const int64_t rope_off = s * kHeadDim + static_cast<int64_t>(threadIdx.x);
        s_cos[threadIdx.x] = rope_cos[rope_off];
        s_sin[threadIdx.x] = rope_sin[rope_off];
        if constexpr (kHasQKNorm) {
            s_qn[threadIdx.x] = __bfloat162float(q_norm_w[threadIdx.x]);
            s_kn[threadIdx.x] = __bfloat162float(k_norm_w[threadIdx.x]);
        }
    }
    __syncthreads();

    const int lane = threadIdx.x & (kWarpSize - 1);
    const int wid = threadIdx.x >> 5;  // 0 .. kWarps - 1

    float c0[kPairsPerLane], c1[kPairsPerLane], sn0[kPairsPerLane], sn1[kPairsPerLane];
    float qn0[kPairsPerLane], qn1[kPairsPerLane], kn0[kPairsPerLane], kn1[kPairsPerLane];
#pragma unroll
    for (int p = 0; p < kPairsPerLane; ++p) {
        const int pair = (lane + p * kWarpSize) * 2;
        c0[p] = s_cos[pair];
        c1[p] = s_cos[pair + 1];
        sn0[p] = s_sin[pair];
        sn1[p] = s_sin[pair + 1];
        if constexpr (kHasQKNorm) {
            qn0[p] = s_qn[pair];
            qn1[p] = s_qn[pair + 1];
            kn0[p] = s_kn[pair];
            kn1[p] = s_kn[pair + 1];
        }
    }

    const int64_t total_heads = n_heads + 2 * n_kv_heads;
    const int64_t qkv_stride = total_heads * kHeadDim;
    const __nv_bfloat16* qkv_tok = qkv + token_idx * qkv_stride;

    // 1. Q heads: 0 .. n_heads - 1 -> q_out[token_idx, h, :]
    __nv_bfloat16* q_tok = q_out + token_idx * (n_heads * kHeadDim);
    for (int64_t h = wid; h < n_heads; h += kWarps) {
        const int64_t h_off = h * kHeadDim;
        float x0[kPairsPerLane], x1[kPairsPerLane];
        float sq = 0.0f;
#pragma unroll
        for (int p = 0; p < kPairsPerLane; ++p) {
            const int64_t off = h_off + static_cast<int64_t>((lane + p * kWarpSize) * 2);
            const __nv_bfloat162 x = *reinterpret_cast<const __nv_bfloat162*>(qkv_tok + off);
            x0[p] = __bfloat162float(__low2bfloat16(x));
            x1[p] = __bfloat162float(__high2bfloat16(x));
            if constexpr (kHasQKNorm) {
                sq += x0[p] * x0[p] + x1[p] * x1[p];
            }
        }
        float rstd = 1.0f;
        if constexpr (kHasQKNorm) {
            rstd = rsqrtf(warp_reduce_sum(sq) * kInvHeadDim + qk_norm_eps);
        }
#pragma unroll
        for (int p = 0; p < kPairsPerLane; ++p) {
            const int64_t off = h_off + static_cast<int64_t>((lane + p * kWarpSize) * 2);
            float vx0 = x0[p];
            float vx1 = x1[p];
            if constexpr (kHasQKNorm) {
                vx0 = (vx0 * rstd) * qn0[p];
                vx1 = (vx1 * rstd) * qn1[p];
            }
            const float o0 = vx0 * c0[p] - vx1 * sn0[p];
            const float o1 = vx1 * c1[p] + vx0 * sn1[p];
            *reinterpret_cast<__nv_bfloat162*>(q_tok + off) =
                __floats2bfloat162_rn(o0, o1);
        }
    }

    // 2. K heads: 0 .. n_kv_heads - 1 -> k_cache[b, s, h, :] (+ k_cache_decode[b, h, s, :])
    const int64_t k_base_qkv = n_heads * kHeadDim;
    const int64_t kv_bs_base = (b * kv_seq_len + s) * (n_kv_heads * kHeadDim);
    for (int64_t h = wid; h < n_kv_heads; h += kWarps) {
        const int64_t h_off = h * kHeadDim;
        const int64_t dec_head_base = ((b * n_kv_heads + h) * kv_seq_len + s) * kHeadDim;
        float x0[kPairsPerLane], x1[kPairsPerLane];
        float sq = 0.0f;
#pragma unroll
        for (int p = 0; p < kPairsPerLane; ++p) {
            const int64_t pair = static_cast<int64_t>((lane + p * kWarpSize) * 2);
            const __nv_bfloat162 x =
                *reinterpret_cast<const __nv_bfloat162*>(qkv_tok + k_base_qkv + h_off + pair);
            x0[p] = __bfloat162float(__low2bfloat16(x));
            x1[p] = __bfloat162float(__high2bfloat16(x));
            if constexpr (kHasQKNorm) {
                sq += x0[p] * x0[p] + x1[p] * x1[p];
            }
        }
        float rstd = 1.0f;
        if constexpr (kHasQKNorm) {
            rstd = rsqrtf(warp_reduce_sum(sq) * kInvHeadDim + qk_norm_eps);
        }
#pragma unroll
        for (int p = 0; p < kPairsPerLane; ++p) {
            const int64_t pair = static_cast<int64_t>((lane + p * kWarpSize) * 2);
            float vx0 = x0[p];
            float vx1 = x1[p];
            if constexpr (kHasQKNorm) {
                vx0 = (vx0 * rstd) * kn0[p];
                vx1 = (vx1 * rstd) * kn1[p];
            }
            const float o0 = vx0 * c0[p] - vx1 * sn0[p];
            const float o1 = vx1 * c1[p] + vx0 * sn1[p];
            const __nv_bfloat162 out_val = __floats2bfloat162_rn(o0, o1);

            *reinterpret_cast<__nv_bfloat162*>(k_cache_layer + kv_bs_base + h_off + pair) = out_val;
            if constexpr (kWriteDecodeCache) {
                *reinterpret_cast<__nv_bfloat162*>(k_cache_decode_layer + dec_head_base + pair) = out_val;
            }
        }
    }

    // 3. V heads: 0 .. n_kv_heads - 1 -> v_cache[b, s, h, :] (+ v_cache_decode[b, h, s, :])
    const int64_t v_base_qkv = (n_heads + n_kv_heads) * kHeadDim;
    for (int64_t h = wid; h < n_kv_heads; h += kWarps) {
        const int64_t h_off = h * kHeadDim;
        const int64_t dec_head_base = ((b * n_kv_heads + h) * kv_seq_len + s) * kHeadDim;
#pragma unroll
        for (int p = 0; p < kPairsPerLane; ++p) {
            const int64_t pair = static_cast<int64_t>((lane + p * kWarpSize) * 2);
            const __nv_bfloat162 v_val =
                *reinterpret_cast<const __nv_bfloat162*>(qkv_tok + v_base_qkv + h_off + pair);
            *reinterpret_cast<__nv_bfloat162*>(v_cache_layer + kv_bs_base + h_off + pair) = v_val;
            if constexpr (kWriteDecodeCache) {
                *reinterpret_cast<__nv_bfloat162*>(v_cache_decode_layer + dec_head_base + pair) = v_val;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Fused SwiGLU (BF16, in-place into gate): vectorized + scalar fallback
// Exact HF/PyTorch BF16 boundary: bf16(bf16(silu(gate)) * up).
// ---------------------------------------------------------------------------
__global__ void swiglu_bf16_vec8_kernel(
    __nv_bfloat16* __restrict__ gate_and_out,
    const __nv_bfloat16* __restrict__ up,
    int64_t num_vec8
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= num_vec8) return;

    uint4 g_vec = reinterpret_cast<const uint4*>(gate_and_out)[idx];
    const uint4 u_vec = reinterpret_cast<const uint4*>(up)[idx];
    __nv_bfloat16* g_bf16 = reinterpret_cast<__nv_bfloat16*>(&g_vec);
    const __nv_bfloat16* u_bf16 = reinterpret_cast<const __nv_bfloat16*>(&u_vec);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float g = __bfloat162float(g_bf16[i]);
        const float u = __bfloat162float(u_bf16[i]);
        const __nv_bfloat16 sg = __float2bfloat16(g / (1.0f + __expf(-g)));
        g_bf16[i] = __float2bfloat16(__bfloat162float(sg) * u);
    }
    reinterpret_cast<uint4*>(gate_and_out)[idx] = g_vec;
}

__global__ void swiglu_bf16_scalar_kernel(
    __nv_bfloat16* __restrict__ gate_and_out,
    const __nv_bfloat16* __restrict__ up,
    int64_t numel
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= numel) return;

    const float g = __bfloat162float(gate_and_out[idx]);
    const float u = __bfloat162float(up[idx]);
    const __nv_bfloat16 sg = __float2bfloat16(g / (1.0f + __expf(-g)));
    gate_and_out[idx] = __float2bfloat16(__bfloat162float(sg) * u);
}

// Packed [M, 2 * I] -> [M, I] BF16 SwiGLU for MoE routed experts (avoids split copies).
__global__ void swiglu_packed_bf16_kernel(
    const __nv_bfloat16* __restrict__ gate_up,
    __nv_bfloat16* __restrict__ out,
    int64_t M,
    int64_t I
) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = M * I;
    if (idx >= total) return;
    const int64_t r = idx / I;
    const int64_t c = idx - r * I;
    const int64_t row_base = r * (2 * I);
    const float g = __bfloat162float(gate_up[row_base + c]);
    const float u = __bfloat162float(gate_up[row_base + I + c]);
    const __nv_bfloat16 sg = __float2bfloat16(g / (1.0f + __expf(-g)));
    out[idx] = __float2bfloat16(__bfloat162float(sg) * u);
}

// ---------------------------------------------------------------------------
// 6. Fused Gather Last Real Token + Final RMSNorm (BF16)
// For each batch row b in [0, B):
//   pos = clamp(prompt_lens[b] - 1, 0, seq_len - 1)
//   hidden_last[b, :] = hidden_seq[b, pos, :]
//   norm_out[b, :]    = rmsnorm(hidden_last[b, :], lm_head_norm_w, eps)
// ---------------------------------------------------------------------------
template <int kHidden, int kThreads = 256>
__global__ void gather_last_rmsnorm_bf16_vec_kernel(
    const __nv_bfloat16* __restrict__ hidden_seq,
    const int64_t* __restrict__ prompt_lens,
    const __nv_bfloat16* __restrict__ lm_head_norm_weight,
    __nv_bfloat16* __restrict__ hidden_last,
    __nv_bfloat16* __restrict__ norm_out,
    int64_t seq_len,
    float eps
) {
    static_assert(kHidden % (kThreads * 8) == 0);
    constexpr int kChunks = kHidden / (kThreads * 8);
    constexpr float kInvHidden = 1.0f / static_cast<float>(kHidden);

    const int64_t b = static_cast<int64_t>(blockIdx.x);
    const int64_t tid = static_cast<int64_t>(threadIdx.x);

    int64_t pos = prompt_lens[b] - 1;
    if (pos < 0) pos = 0;
    if (pos >= seq_len) pos = seq_len - 1;

    const int64_t src_row_base = (b * seq_len + pos) * kHidden;
    const int64_t dst_row_base = b * kHidden;

    float xf[kChunks][8];
    float local_sq = 0.0f;
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
        const int64_t col = (static_cast<int64_t>(c) * kThreads + tid) * 8;
        const uint4 x_vec = *reinterpret_cast<const uint4*>(hidden_seq + src_row_base + col);
        *reinterpret_cast<uint4*>(hidden_last + dst_row_base + col) = x_vec;
        const __nv_bfloat16* x_bf16 = reinterpret_cast<const __nv_bfloat16*>(&x_vec);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            xf[c][i] = __bfloat162float(x_bf16[i]);
            local_sq += xf[c][i] * xf[c][i];
        }
    }

    const float total_sq = block_reduce_sum<kThreads>(local_sq);
    const float rstd = rsqrtf(total_sq * kInvHidden + eps);

#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
        const int64_t col = (static_cast<int64_t>(c) * kThreads + tid) * 8;
        const uint4 w_vec = *reinterpret_cast<const uint4*>(lm_head_norm_weight + col);
        const __nv_bfloat16* w_bf16 = reinterpret_cast<const __nv_bfloat16*>(&w_vec);

        uint4 y_vec;
        __nv_bfloat16* y_bf16 = reinterpret_cast<__nv_bfloat16*>(&y_vec);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __nv_bfloat16 normed = __float2bfloat16(xf[c][i] * rstd);
            y_bf16[i] = __float2bfloat16(__bfloat162float(w_bf16[i]) * __bfloat162float(normed));
        }
        *reinterpret_cast<uint4*>(norm_out + dst_row_base + col) = y_vec;
    }
}

template <int kThreads = 256>
__global__ void gather_last_rmsnorm_bf16_generic_kernel(
    const __nv_bfloat16* __restrict__ hidden_seq,
    const int64_t* __restrict__ prompt_lens,
    const __nv_bfloat16* __restrict__ lm_head_norm_weight,
    __nv_bfloat16* __restrict__ hidden_last,
    __nv_bfloat16* __restrict__ norm_out,
    int64_t seq_len,
    int64_t H,
    float eps
) {
    const int64_t b = static_cast<int64_t>(blockIdx.x);
    const int64_t tid = static_cast<int64_t>(threadIdx.x);

    int64_t pos = prompt_lens[b] - 1;
    if (pos < 0) pos = 0;
    if (pos >= seq_len) pos = seq_len - 1;

    const __nv_bfloat16* src_row = hidden_seq + (b * seq_len + pos) * H;
    __nv_bfloat16* last_row = hidden_last + b * H;
    __nv_bfloat16* out_row = norm_out + b * H;

    float local_sq = 0.0f;
    for (int64_t j = tid; j < H; j += kThreads) {
        const __nv_bfloat16 x = src_row[j];
        last_row[j] = x;
        const float xf = __bfloat162float(x);
        local_sq += xf * xf;
    }
    const float total_sq = block_reduce_sum<kThreads>(local_sq);
    const float rstd = rsqrtf(total_sq / static_cast<float>(H) + eps);

    for (int64_t j = tid; j < H; j += kThreads) {
        const __nv_bfloat16 normed = __float2bfloat16(__bfloat162float(last_row[j]) * rstd);
        out_row[j] = __float2bfloat16(
            __bfloat162float(lm_head_norm_weight[j]) * __bfloat162float(normed)
        );
    }
}

}  // namespace qimeng_prefill
