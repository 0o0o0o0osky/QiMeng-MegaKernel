#pragma once

#include <cstddef>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <megakernel/common/tensor_view.cuh>

// ============================================================================
// sm80/attention.cuh: Shared Ampere (SM80) single-batch SplitKV decode
// attention and deterministic reduction primitives.
// ============================================================================

namespace qimeng_megakernel::ampere::attention {

using qimeng_megakernel::ampere::bf16;

constexpr float kLog2E = 1.4426950408889634f;

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, d));
    }
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, d);
    }
    return v;
}

template <int HeadDim, int GqaRatio, int NumThreads>
__device__ __forceinline__ void write_empty_partial(
        float *attn_out_inter, float *attn_lse_inter,
        int lse_cols, int q_head_base, int part) {
    for (int i = threadIdx.x; i < GqaRatio * HeadDim; i += NumThreads) {
        const int h = i / HeadDim;
        const int d = i % HeadDim;
        const int slot = (q_head_base + h) * lse_cols + part;
        attn_out_inter[size_t(slot) * HeadDim + d] = 0.0f;
        if (d == 0) {
            attn_lse_inter[slot] = -CUDART_INF_F;
        }
    }
}

template <int HeadDim, int CacheRows, int CacheStride, int NumThreads>
__device__ __forceinline__ int preload_kv_history(
        uint4 (*k_smem)[CacheStride], uint4 (*v_smem)[CacheStride],
        const bf16 *k_base, const bf16 *v_base,
        size_t kv_tok_stride, int begin, int end, int pos_id) {
    const int preload_rows = min(CacheRows, max(0, min(end, pos_id) - begin));
    if (preload_rows <= 0) {
        return 0;
    }
    constexpr int kVecsPerRow = HeadDim / 8;
    const int total_vecs = preload_rows * kVecsPerRow;
    for (int i = threadIdx.x; i < total_vecs; i += NumThreads) {
        const int r = i / kVecsPerRow;
        const int p = i % kVecsPerRow;
        const size_t g_off = size_t(r) * kv_tok_stride + size_t(p) * 8;
        const uint32_t k_dst =
            static_cast<uint32_t>(__cvta_generic_to_shared(&k_smem[r][p]));
        const uint32_t v_dst =
            static_cast<uint32_t>(__cvta_generic_to_shared(&v_smem[r][p]));
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;"
                     :: "r"(k_dst), "l"(k_base + g_off) : "memory");
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;"
                     :: "r"(v_dst), "l"(v_base + g_off) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    return preload_rows;
}

// ----------------------------------------------------------------------------
// Deterministic SplitKV partial reductions (1 element/thread and 1 float4/lane)
// ----------------------------------------------------------------------------

template <int HeadDim, int ReductionHeads, int NumThreads>
__device__ __forceinline__ void reduce_partials_1elem(
        int head_start, int used, int lse_cols, const int *indices,
        const float *lse_inter, float *lse_inter_mut,
        const float *out_inter, float *out_inter_mut,
        bf16 *attn_out, bool is_terminal, int output_partial_idx) {
    static_assert(HeadDim % 32 == 0 && ReductionHeads * HeadDim <= NumThreads,
                  "Expected head_dim multiple of 32 and 1 thread per (head, dim)");
    const int tid = threadIdx.x;
    if constexpr (ReductionHeads * HeadDim < NumThreads) {
        if (tid >= ReductionHeads * HeadDim) {
            return;
        }
    }
    const int lane = tid & 31;
    const int h = tid / HeadDim;
    const int d = tid % HeadDim;
    const int q_head = head_start + h;
    const int base = q_head * lse_cols;

    const int slot_lane = (lane < used) ? indices[lane] : 0;
    const float lse = (lane < used) ? lse_inter[base + slot_lane] : -CUDART_INF_F;
    const float max_lse = warp_max(lse);
    float w = (lane < used) ? exp2f(lse - max_lse) : 0.0f;
    const float denom = fmaxf(warp_sum(w), 1e-12f);
    w /= denom;

    const float *out_col = out_inter + size_t(base) * HeadDim + d;
    float out = 0.0f;
    for (int p = 0; p < used; ++p) {
        const float wp = __shfl_sync(0xffffffffu, w, p);
        const int part_slot = __shfl_sync(0xffffffffu, slot_lane, p);
        out = fmaf(wp, out_col[size_t(part_slot) * HeadDim], out);
    }

    if (is_terminal) {
        attn_out[q_head * HeadDim + d] = __float2bfloat16_rn(out);
    } else {
        const int dst_slot = base + output_partial_idx;
        out_inter_mut[size_t(dst_slot) * HeadDim + d] = out;
        if (d == 0) {
            lse_inter_mut[dst_slot] = logf(denom);
        }
    }
}

template <int HeadDim, int Threads, bool NonTerminalLog2PlusMax>
__device__ __forceinline__ void reduce_partials_warp_float4(
        int first_head, int heads, int count, const int *indices, int lse_cols,
        const float *lse_inter, float *lse_inter_mut,
        const float *out_inter, float *out_inter_mut,
        bf16 *attn_out, bool terminal, int target) {
    static_assert(HeadDim == 32 * 4, "One float4 per warp lane");
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int local = warp; local < heads; local += Threads / 32) {
        const int head = first_head + local;
        const int base = head * lse_cols;
        const int slot = (lane < count) ? indices[lane] : 0;
        const float local_lse = (lane < count) ? lse_inter[base + slot] : -CUDART_INF_F;
        const float max_lse = warp_max(local_lse);
        float factor = (lane < count) ? exp2f(local_lse - max_lse) : 0.0f;
        const float denom = warp_sum(factor);
        factor /= denom;

        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int i = 0; i < count; ++i) {
            const int p = __shfl_sync(0xffffffffu, slot, i);
            const float f = __shfl_sync(0xffffffffu, factor, i);
            const float4 value = reinterpret_cast<const float4 *>(
                out_inter + size_t(base + p) * HeadDim)[lane];
            sum.x = fmaf(f, value.x, sum.x);
            sum.y = fmaf(f, value.y, sum.y);
            sum.z = fmaf(f, value.z, sum.z);
            sum.w = fmaf(f, value.w, sum.w);
        }
        if (terminal) {
            auto *dst = reinterpret_cast<__nv_bfloat162 *>(attn_out + head * HeadDim);
            dst[2 * lane] = __floats2bfloat162_rn(sum.x, sum.y);
            dst[2 * lane + 1] = __floats2bfloat162_rn(sum.z, sum.w);
        } else {
            reinterpret_cast<float4 *>(
                out_inter_mut + size_t(base + target) * HeadDim)[lane] = sum;
            if (lane == 0) {
                lse_inter_mut[base + target] =
                    NonTerminalLog2PlusMax ? (log2f(denom) + max_lse) : logf(denom);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Llama-style CUDA SplitKV core (HeadDim = 64 or 128, 8 lanes/row QK, warp SM)
// ----------------------------------------------------------------------------

template <int HeadDim, int GqaRatio, int CacheRows, int ScoreTile, int NumThreads>
struct alignas(128) SplitKvCudaScratch {
    static constexpr int kPvGroups = NumThreads / (HeadDim / 2);
    alignas(128) uint4 kv_cache[2][CacheRows][HeadDim / 8];
    alignas(16) bf16 q_smem[GqaRatio][HeadDim];
    alignas(16) float score[GqaRatio][ScoreTile];
    alignas(16) float pv_partial[kPvGroups][GqaRatio][HeadDim];
    alignas(16) float out_acc[GqaRatio][HeadDim];
    alignas(16) float running_max[GqaRatio];
    alignas(16) float running_sum[GqaRatio];
    alignas(16) float rescale[GqaRatio];
};

template <int HeadDim, int GqaRatio, int CacheRows, int ScoreTile, int NumThreads, class Step>
__device__ __forceinline__ void cached_attention_cuda(
        const Step &g, int q_head_start, int rows, int part, bool terminal,
        SplitKvCudaScratch<HeadDim, GqaRatio, CacheRows, ScoreTile, NumThreads> &sp) {
    constexpr int kRowWidth = 8;
    constexpr int kChunks = HeadDim / 64;
    constexpr int kColsPerHalf = HeadDim / 2;
    constexpr int kPvGroups = NumThreads / kColsPerHalf;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float scale_log2 = g.attn_scale * kLog2E;

    const int lane_in_8 = tid & (kRowWidth - 1);
    const int p0 = lane_in_8 * kChunks;
    const unsigned mask8 = 0xffu << (lane & ~7);

    for (int r = tid >> 3; r < rows; r += NumThreads / kRowWidth) {
        float dot[GqaRatio] = {};
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
            const uint4 k4 = sp.kv_cache[0][r][p0 + c];
            const auto *k2 = reinterpret_cast<const __nv_bfloat162 *>(&k4);
#pragma unroll
            for (int h = 0; h < GqaRatio; ++h) {
                const uint4 q4 = reinterpret_cast<const uint4 *>(sp.q_smem[h])[p0 + c];
                const auto *q2 = reinterpret_cast<const __nv_bfloat162 *>(&q4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 kf = __bfloat1622float2(k2[j]);
                    const float2 qf = __bfloat1622float2(q2[j]);
                    dot[h] = fmaf(kf.x, qf.x, dot[h]);
                    dot[h] = fmaf(kf.y, qf.y, dot[h]);
                }
            }
        }
#pragma unroll
        for (int h = 0; h < GqaRatio; ++h) {
#pragma unroll
            for (int d = kRowWidth / 2; d > 0; d >>= 1) {
                dot[h] += __shfl_down_sync(mask8, dot[h], d, kRowWidth);
            }
            if (lane_in_8 == 0) {
                sp.score[h][r] = dot[h] * scale_log2;
            }
        }
    }
    __syncthreads();

    if (warp < GqaRatio) {
        float local_max = -CUDART_INF_F;
        for (int r = lane; r < rows; r += 32) {
            local_max = fmaxf(local_max, sp.score[warp][r]);
        }
        const float max_s = warp_max(local_max);

        float denom = 0.0f;
        for (int r = lane; r < rows; r += 32) {
            const float p = exp2f(sp.score[warp][r] - max_s);
            sp.score[warp][r] = p;
            denom += p;
        }
        denom = warp_sum(denom);
        const float inv_denom = 1.0f / denom;
        for (int r = lane; r < rows; r += 32) {
            sp.score[warp][r] *= inv_denom;
        }
        if (!terminal && lane == 0) {
            g.attn_lse_intermediates.raw_ptr[
                (q_head_start + warp) * g.attn_lse_intermediates.cols() + part] =
                max_s + log2f(denom);
        }
    }
    __syncthreads();

    const int col2 = tid & (kColsPerHalf - 1);
    const int grp = tid / kColsPerHalf;
    float2 acc[GqaRatio] = {};
#pragma unroll 4
    for (int r = grp; r < rows; r += kPvGroups) {
        const float2 vv = __bfloat1622float2(
            reinterpret_cast<const __nv_bfloat162 *>(sp.kv_cache[1][r])[col2]);
#pragma unroll
        for (int h = 0; h < GqaRatio; ++h) {
            const float w = sp.score[h][r];
            acc[h].x = fmaf(w, vv.x, acc[h].x);
            acc[h].y = fmaf(w, vv.y, acc[h].y);
        }
    }
#pragma unroll
    for (int h = 0; h < GqaRatio; ++h) {
        reinterpret_cast<float2 *>(sp.pv_partial[grp][h])[col2] = acc[h];
    }
    __syncthreads();

    if (tid < GqaRatio * HeadDim) {
        const int h = tid / HeadDim;
        const int d = tid % HeadDim;
        float sum_v = 0.0f;
#pragma unroll
        for (int g_idx = 0; g_idx < kPvGroups; ++g_idx) {
            sum_v += sp.pv_partial[g_idx][h][d];
        }
        if (terminal) {
            g.attn_out.raw_ptr[(q_head_start + h) * HeadDim + d] = __float2bfloat16_rn(sum_v);
        } else {
            const int slot = (q_head_start + h) * g.attn_lse_intermediates.cols() + part;
            g.attn_out_intermediates.raw_ptr[size_t(slot) * HeadDim + d] = sum_v;
        }
    }
}

template <int HeadDim, int GqaRatio, int CacheRows, int ScoreTile, int NumThreads, class Step>
__device__ __forceinline__ void streaming_attention_cuda(
        const Step &g, int layer, int kv_head, int q_head_start,
        int begin, int end, int preload_rows, int part, bool terminal,
        SplitKvCudaScratch<HeadDim, GqaRatio, CacheRows, ScoreTile, NumThreads> &sp) {
    constexpr int kRowWidth = 8;
    constexpr int kChunks = HeadDim / 64;
    constexpr int kColsPerHalf = HeadDim / 2;
    constexpr int kPvGroups = NumThreads / kColsPerHalf;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float scale_log2 = g.attn_scale * kLog2E;

    if (tid < GqaRatio * HeadDim) {
        sp.out_acc[tid / HeadDim][tid % HeadDim] = 0.0f;
    }
    if (tid < GqaRatio) {
        sp.running_max[tid] = -CUDART_INF_F;
        sp.running_sum[tid] = 0.0f;
    }
    __syncthreads();

    const int lane_in_8 = tid & (kRowWidth - 1);
    const int p0 = lane_in_8 * kChunks;
    const unsigned mask8 = 0xffu << (lane & ~7);
    const int col2 = tid & (kColsPerHalf - 1);
    const int grp = tid / kColsPerHalf;

    for (int tile_start = begin; tile_start < end; tile_start += ScoreTile) {
        const int tile_len = min(ScoreTile, end - tile_start);
        const bool use_cache = (tile_start == begin);

        for (int r = tid >> 3; r < tile_len; r += NumThreads / kRowWidth) {
            const int tok = tile_start + r;
            const uint4 *k_src = (use_cache && r < preload_rows)
                ? sp.kv_cache[0][r]
                : reinterpret_cast<const uint4 *>(g.k_cache.ptr(layer, tok, kv_head, 0));
            float dot[GqaRatio] = {};
#pragma unroll
            for (int c = 0; c < kChunks; ++c) {
                const uint4 k4 = k_src[p0 + c];
                const auto *k2 = reinterpret_cast<const __nv_bfloat162 *>(&k4);
#pragma unroll
                for (int h = 0; h < GqaRatio; ++h) {
                    const uint4 q4 = reinterpret_cast<const uint4 *>(sp.q_smem[h])[p0 + c];
                    const auto *q2 = reinterpret_cast<const __nv_bfloat162 *>(&q4);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 kf = __bfloat1622float2(k2[j]);
                        const float2 qf = __bfloat1622float2(q2[j]);
                        dot[h] = fmaf(kf.x, qf.x, dot[h]);
                        dot[h] = fmaf(kf.y, qf.y, dot[h]);
                    }
                }
            }
#pragma unroll
            for (int h = 0; h < GqaRatio; ++h) {
#pragma unroll
                for (int d = kRowWidth / 2; d > 0; d >>= 1) {
                    dot[h] += __shfl_down_sync(mask8, dot[h], d, kRowWidth);
                }
                if (lane_in_8 == 0) {
                    sp.score[h][r] = dot[h] * scale_log2;
                }
            }
        }
        __syncthreads();

        if (warp < GqaRatio) {
            float local_max = -CUDART_INF_F;
            for (int r = lane; r < tile_len; r += 32) {
                local_max = fmaxf(local_max, sp.score[warp][r]);
            }
            const float tile_max = warp_max(local_max);
            const float prev_max = sp.running_max[warp];
            const float new_max = fmaxf(prev_max, tile_max);
            const float alpha = (prev_max == -CUDART_INF_F) ? 0.0f : exp2f(prev_max - new_max);

            float tile_sum = 0.0f;
            for (int r = lane; r < tile_len; r += 32) {
                const float p = exp2f(sp.score[warp][r] - new_max);
                sp.score[warp][r] = p;
                tile_sum += p;
            }
            tile_sum = warp_sum(tile_sum);
            if (lane == 0) {
                sp.running_max[warp] = new_max;
                sp.running_sum[warp] = fmaf(sp.running_sum[warp], alpha, tile_sum);
                sp.rescale[warp] = alpha;
            }
        }
        __syncthreads();

        float2 acc[GqaRatio] = {};
        for (int r = grp; r < tile_len; r += kPvGroups) {
            const int tok = tile_start + r;
            const __nv_bfloat162 *v_src = (use_cache && r < preload_rows)
                ? reinterpret_cast<const __nv_bfloat162 *>(sp.kv_cache[1][r])
                : reinterpret_cast<const __nv_bfloat162 *>(g.v_cache.ptr(layer, tok, kv_head, 0));
            const float2 vv = __bfloat1622float2(v_src[col2]);
#pragma unroll
            for (int h = 0; h < GqaRatio; ++h) {
                const float w = sp.score[h][r];
                acc[h].x = fmaf(w, vv.x, acc[h].x);
                acc[h].y = fmaf(w, vv.y, acc[h].y);
            }
        }
#pragma unroll
        for (int h = 0; h < GqaRatio; ++h) {
            reinterpret_cast<float2 *>(sp.pv_partial[grp][h])[col2] = acc[h];
        }
        __syncthreads();

        if (tid < GqaRatio * HeadDim) {
            const int h = tid / HeadDim;
            const int d = tid % HeadDim;
            float sum_v = 0.0f;
#pragma unroll
            for (int g_idx = 0; g_idx < kPvGroups; ++g_idx) {
                sum_v += sp.pv_partial[g_idx][h][d];
            }
            sp.out_acc[h][d] = fmaf(sp.out_acc[h][d], sp.rescale[h], sum_v);
        }
        __syncthreads();
    }

    if (tid < GqaRatio * HeadDim) {
        const int h = tid / HeadDim;
        const int d = tid % HeadDim;
        const float norm_val = sp.out_acc[h][d] / sp.running_sum[h];
        if (terminal) {
            g.attn_out.raw_ptr[(q_head_start + h) * HeadDim + d] = __float2bfloat16_rn(norm_val);
        } else {
            const int slot = (q_head_start + h) * g.attn_lse_intermediates.cols() + part;
            g.attn_out_intermediates.raw_ptr[size_t(slot) * HeadDim + d] = norm_val;
            if (d == 0) {
                g.attn_lse_intermediates.raw_ptr[slot] =
                    sp.running_max[h] + log2f(sp.running_sum[h]);
            }
        }
    }
}

// ----------------------------------------------------------------------------
// Qwen3 / Qwen1.5-MoE SplitKV kernels (HeadDim=128, cached + 16-lane streaming)
// ----------------------------------------------------------------------------

template <int Rows, int HeadDim, int GqaRatio, int CacheRows, int ScoreTile,
          int NumThreads, class ScoreArray, class NumeratorArray, class Step>
__device__ __forceinline__ void cached_attention_g8(
        const Step &g, int head, int length, int part, bool terminal,
        const uint4 (*k_smem)[HeadDim / 8], const uint4 (*v_smem)[HeadDim / 8],
        const uint2 (*query)[32], ScoreArray &score, NumeratorArray &numerator) {
    constexpr int kWidth = 8;
    constexpr int kPvGroups = NumThreads / (HeadDim / 2);
    static_assert(Rows % 32 == 0 && Rows <= CacheRows && Rows <= ScoreTile);
    static_assert(HeadDim == kWidth * 2 * 8);
    static_assert(NumThreads % (HeadDim / 2) == 0);

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int feature = (tid % kWidth) * (HeadDim / kWidth);
    const float scale = g.attn_scale * kLog2E;

    for (int row = tid / kWidth; row < length; row += NumThreads / kWidth) {
        float dot[GqaRatio] = {};
#pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk) {
            const int packet = feature / 8 + chunk;
            const uint4 key = k_smem[row][packet];
            const auto *kb = reinterpret_cast<const bf16 *>(&key);
#pragma unroll
            for (int h = 0; h < GqaRatio; ++h) {
                const uint4 q = reinterpret_cast<const uint4 *>(query[h])[packet];
                const auto *qb = reinterpret_cast<const bf16 *>(&q);
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    dot[h] = fmaf(__bfloat162float(kb[j]), __bfloat162float(qb[j]), dot[h]);
                }
            }
        }
        const unsigned mask = 0xffu << (lane & ~7);
#pragma unroll
        for (int h = 0; h < GqaRatio; ++h) {
#pragma unroll
            for (int d = kWidth / 2; d > 0; d >>= 1) {
                dot[h] += __shfl_down_sync(mask, dot[h], d, kWidth);
            }
            if ((lane % kWidth) == 0) {
                score[h][row] = dot[h] * scale;
            }
        }
    }
    __syncthreads();

    if (warp < GqaRatio) {
        float values[Rows / 32];
        float maximum = -CUDART_INF_F;
#pragma unroll
        for (int i = 0; i < Rows / 32; ++i) {
            const int t = 32 * i + lane;
            values[i] = t < length ? score[warp][t] : -CUDART_INF_F;
            maximum = fmaxf(maximum, values[i]);
        }
        maximum = warp_max(maximum);
        float denom = 0.0f;
#pragma unroll
        for (int i = 0; i < Rows / 32; ++i) {
            values[i] = exp2f(values[i] - maximum);
            denom += values[i];
        }
        denom = warp_sum(denom);
#pragma unroll
        for (int i = 0; i < Rows / 32; ++i) {
            const int t = 32 * i + lane;
            if (t < length) {
                score[warp][t] = values[i] / denom;
            }
        }
        if (!terminal && lane == 0) {
            g.attn_lse_intermediates.raw_ptr[
                (head + warp) * g.attn_lse_intermediates.cols() + part] =
                maximum + log2f(denom);
        }
    }
    __syncthreads();

    const int column = (tid % (HeadDim / 2)) * 2;
    const int group = tid / (HeadDim / 2);
    float2 accum[GqaRatio] = {};
#pragma unroll 4
    for (int t = group; t < length; t += kPvGroups) {
        const float2 v = __bfloat1622float2(
            reinterpret_cast<const __nv_bfloat162 *>(v_smem[t])[column / 2]);
#pragma unroll
        for (int h = 0; h < GqaRatio; ++h) {
            const float w = score[h][t];
            accum[h].x = fmaf(w, v.x, accum[h].x);
            accum[h].y = fmaf(w, v.y, accum[h].y);
        }
    }
#pragma unroll
    for (int h = 0; h < GqaRatio; ++h) {
        reinterpret_cast<float2 *>(numerator[group][h])[column / 2] = accum[h];
    }
    __syncthreads();

    for (int i = tid; i < GqaRatio * HeadDim; i += NumThreads) {
        const int h = i / HeadDim;
        const int d = i % HeadDim;
        float result = 0.0f;
#pragma unroll
        for (int j = 0; j < kPvGroups; ++j) {
            result += numerator[j][h][d];
        }
        if (terminal) {
            g.attn_out.raw_ptr[head * HeadDim + i] = __float2bfloat16_rn(result);
        } else {
            g.attn_out_intermediates.raw_ptr[
                size_t((head + h) * g.attn_lse_intermediates.cols() + part) * HeadDim + d] = result;
        }
    }
}

template <int HeadDim, int GqaRatio, int CacheRows, int ScoreTile, int NumThreads, int KvHeads,
          class ScoreArray, class NumeratorArray, class Step>
__device__ __forceinline__ void score_and_accumulate_g16(
        const Step &g, int head, size_t cache_offset, int begin, int end,
        int part, bool terminal, int prefetched,
        const uint4 (*k_smem)[16], const uint4 (*v_smem)[16],
        const uint2 (*query)[32], const uint2 *cur_k, const uint2 *cur_v,
        ScoreArray &score, NumeratorArray &numerator,
        float *sum_arr, float *max_arr, float *old_scale_arr) {
    constexpr int kGroup = 16;
    constexpr int kFeatures = HeadDim / kGroup;
    constexpr int kGroups = NumThreads / kGroup;
    const int tid = threadIdx.x;
    const int group = tid / kGroup;
    const int lane = tid % kGroup;
    const unsigned mask = (tid & kGroup) ? 0xffff0000u : 0x0000ffffu;
    const int feature = lane * kFeatures;
    const int warp = tid >> 5;
    const int warp_lane = tid & 31;

    float q_reg[GqaRatio][kFeatures];
    float out[GqaRatio][kFeatures] = {};
#pragma unroll
    for (int h = 0; h < GqaRatio; ++h) {
        const uint4 packed =
            *reinterpret_cast<const uint4 *>(reinterpret_cast<const bf16 *>(query[h]) + feature);
#pragma unroll
        for (int j = 0; j < kFeatures; ++j) {
            q_reg[h][j] = __bfloat162float(reinterpret_cast<const bf16 *>(&packed)[j]);
        }
    }
    if (tid < GqaRatio) {
        sum_arr[tid] = 0.0f;
        max_arr[tid] = -CUDART_INF_F;
    }
    __syncthreads();

    const float scale = g.attn_scale * kLog2E;
    for (int base = begin; base < end; base += ScoreTile) {
        const int length = min(ScoreTile, end - base);
        const size_t off = cache_offset + size_t(base) * (KvHeads * HeadDim) + feature;
#pragma unroll 4
        for (int t = group; t < length; t += kGroups) {
            const uint4 key = (cur_k != nullptr && base + t == g.pos_id)
                ? reinterpret_cast<const uint4 *>(cur_k)[lane]
                : (base == begin && t < prefetched)
                    ? k_smem[t][lane]
                    : *reinterpret_cast<const uint4 *>(
                          g.k_cache.raw_ptr + off + size_t(t) * (KvHeads * HeadDim));
            const auto *kb = reinterpret_cast<const bf16 *>(&key);
#pragma unroll
            for (int h = 0; h < GqaRatio; ++h) {
                float dot = 0.0f;
#pragma unroll
                for (int j = 0; j < kFeatures; ++j) {
                    dot = fmaf(q_reg[h][j], __bfloat162float(kb[j]), dot);
                }
#pragma unroll
                for (int d = kGroup / 2; d > 0; d >>= 1) {
                    dot += __shfl_xor_sync(mask, dot, d, kGroup);
                }
                if (lane == 0) {
                    score[h][t] = dot * scale;
                }
            }
        }
        __syncthreads();

        if (warp < GqaRatio) {
            const float old_max = max_arr[warp];
            float maximum = old_max;
#pragma unroll
            for (int j = 0; j < ScoreTile; j += 32) {
                if (j + warp_lane < length) {
                    maximum = fmaxf(maximum, score[warp][j + warp_lane]);
                }
            }
            maximum = warp_max(maximum);
            const float rescale = (old_max == -CUDART_INF_F) ? 0.0f : exp2f(old_max - maximum);
            float denom = 0.0f;
#pragma unroll
            for (int j = 0; j < ScoreTile; j += 32) {
                if (j + warp_lane < length) {
                    const float w = exp2f(score[warp][j + warp_lane] - maximum);
                    score[warp][j + warp_lane] = w;
                    denom += w;
                }
            }
            denom = warp_sum(denom);
            if (warp_lane == 0) {
                max_arr[warp] = maximum;
                old_scale_arr[warp] = rescale;
                sum_arr[warp] = fmaf(sum_arr[warp], rescale, denom);
            }
        }
        __syncthreads();

        if (base != begin) {
#pragma unroll
            for (int h = 0; h < GqaRatio; ++h) {
                const float rs = old_scale_arr[h];
#pragma unroll
                for (int j = 0; j < kFeatures; ++j) {
                    out[h][j] *= rs;
                }
            }
        }
#pragma unroll 4
        for (int t = group; t < length; t += kGroups) {
            const uint4 val = (cur_v != nullptr && base + t == g.pos_id)
                ? reinterpret_cast<const uint4 *>(cur_v)[lane]
                : (base == begin && t < prefetched)
                    ? v_smem[t][lane]
                    : *reinterpret_cast<const uint4 *>(
                          g.v_cache.raw_ptr + off + size_t(t) * (KvHeads * HeadDim));
            const auto *vb = reinterpret_cast<const bf16 *>(&val);
#pragma unroll
            for (int h = 0; h < GqaRatio; ++h) {
                const float w = score[h][t];
#pragma unroll
                for (int j = 0; j < kFeatures; ++j) {
                    out[h][j] = fmaf(w, __bfloat162float(vb[j]), out[h][j]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int h = 0; h < GqaRatio; ++h) {
#pragma unroll
        for (int j = 0; j < kFeatures; ++j) {
            numerator[group][h][feature + j] = out[h][j];
        }
    }
    __syncthreads();

    if (!terminal && tid < GqaRatio) {
        const float denom = sum_arr[tid];
        g.attn_lse_intermediates.raw_ptr[(head + tid) * g.attn_lse_intermediates.cols() + part] =
            denom > 0.0f ? max_arr[tid] + log2f(denom) : -CUDART_INF_F;
    }
    for (int i = tid; i < GqaRatio * HeadDim; i += NumThreads) {
        const int h = i / HeadDim;
        const int d = i % HeadDim;
        float result = 0.0f;
#pragma unroll
        for (int g_idx = 0; g_idx < kGroups; ++g_idx) {
            result += numerator[g_idx][h][d];
        }
        result = sum_arr[h] > 0.0f ? result / sum_arr[h] : 0.0f;
        if (terminal) {
            g.attn_out.raw_ptr[head * HeadDim + i] = __float2bfloat16_rn(result);
        } else {
            g.attn_out_intermediates.raw_ptr[
                size_t((head + h) * g.attn_lse_intermediates.cols() + part) * HeadDim + d] = result;
        }
    }
}

}  // namespace qimeng_megakernel::ampere::attention