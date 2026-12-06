#pragma once

#include <cstddef>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <megakernel/common/tensor_view.cuh>

// Shared SM90 single-batch SplitKV attention primitives.
namespace qimeng_megakernel::hopper::attention {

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

// CTA-local score and PV workspace for the cooperative GQA path.
template <int HeadDim, int Queries, int Threads, int CacheRows, int ScoreTile>
struct alignas(128) GqaScratch {
    alignas(128) uint4 kv_cache[2][CacheRows][HeadDim / 8];
    alignas(16) bf16 q_smem[Queries][HeadDim];
    alignas(16) float score[Queries][ScoreTile];
    alignas(16) float pv_partial[(Threads / (HeadDim / 2))][Queries][HeadDim];
    alignas(16) float out_acc[Queries][HeadDim];
    alignas(16) float running_max[Queries];
    alignas(16) float running_sum[Queries];
    alignas(16) float rescale[Queries];
};

// Issue async 16-byte copies of strictly historical KV rows `[begin, min(end, pos_id))`
// up to `CacheRows` into `sp.kv_cache` before waiting on current-token QKV barriers.
template <int KVHeads, class Cache, int HeadDim, int Queries, int Threads,
          int CacheRows, int ScoreTile>
__device__ __forceinline__ int preload_gqa_history(
        const Cache &k_cache, const Cache &v_cache, int pos_id,
        int layer, int kv_head, int begin, int end,
        GqaScratch<HeadDim, Queries, Threads, CacheRows, ScoreTile> &sp) {
    const int hist_end = min(end, pos_id);
    const int preload_rows = min(CacheRows, max(0, hist_end - begin));
    if (preload_rows <= 0) {
        return 0;
    }
    constexpr int kVecsPerRow = HeadDim / 8;
    constexpr size_t kTokStride = size_t(KVHeads) * size_t(HeadDim);
    const bf16 *k_base = k_cache.ptr(layer, begin, kv_head, 0);
    const bf16 *v_base = v_cache.ptr(layer, begin, kv_head, 0);

    constexpr int kVecShift = HeadDim == 64 ? 3 : 4;
    const int total_vecs = preload_rows * kVecsPerRow;
    for (int i = threadIdx.x; i < total_vecs; i += Threads) {
        const int r = i >> kVecShift;
        const int p = i & (kVecsPerRow - 1);
        const size_t g_off = size_t(r) * kTokStride + size_t(p) * 8;
        const int k_col = HeadDim == 64 ? p ^ (r & 7) : p;
        const uint32_t k_dst = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sp.kv_cache[0][r][k_col]));
        const uint32_t v_dst = static_cast<uint32_t>(
            __cvta_generic_to_shared(&sp.kv_cache[1][r][p]));
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;"
                     :: "r"(k_dst), "l"(k_base + g_off) : "memory");
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;"
                     :: "r"(v_dst), "l"(v_base + g_off) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    return preload_rows;
}

// Update one head's running base-2 softmax and turn scores into weights.
template <int Tile, bool GuardFirstTile = false>
__device__ __forceinline__ void online_softmax(
        float *score, int length, int lane,
        float &running_max, float &running_sum, float &old_scale) {
    const float old_max = running_max;
    float maximum = old_max;
#pragma unroll
    for (int j = 0; j < Tile; j += 32) {
        if (j + lane < length) {
            maximum = fmaxf(maximum, score[j + lane]);
        }
    }
    maximum = warp_max(maximum);
    const float rescale = GuardFirstTile && old_max == -CUDART_INF_F
        ? 0.0f : exp2f(old_max - maximum);
    float denom = 0.0f;
#pragma unroll
    for (int j = 0; j < Tile; j += 32) {
        if (j + lane < length) {
            const float w = exp2f(score[j + lane] - maximum);
            score[j + lane] = w;
            denom += w;
        }
    }
    denom = warp_sum(denom);
    if (lane == 0) {
        running_max = maximum;
        old_scale = rescale;
        running_sum = fmaf(running_sum, rescale, denom);
    }
}

template <int HeadDim, bool ShuffleIndex = false, class Views>
__device__ __forceinline__ void reduce_partial_element(
        const Views &g, int head, int d, int lane, int used, const int *indices,
        int slot_lane, int lse_cols, bool terminal, int target) {
    const int base = head * lse_cols;
    const float lse = (lane < used)
        ? g.attn_lse_intermediates.raw_ptr[base + slot_lane] : -CUDART_INF_F;
    const float max_lse = warp_max(lse);
    float w = (lane < used) ? exp2f(lse - max_lse) : 0.0f;
    const float denom = fmaxf(warp_sum(w), 1e-12f);
    w /= denom;
    float out = 0.0f;
    for (int p = 0; p < used; ++p) {
        const int slot = indices[p];
        const float weight = __shfl_sync(0xffffffffu, w, p);
        const float value = g.attn_out_intermediates.raw_ptr[size_t(base + slot) * HeadDim + d];
        out = fmaf(weight, value, out);
    }
    if (terminal) {
        g.attn_out.raw_ptr[head * HeadDim + d] = __float2bfloat16_rn(out);
    } else {
        const int dst_slot = base + target;
        g.attn_out_intermediates.raw_ptr[size_t(dst_slot) * HeadDim + d] = out;
        if (d == 0) {
            g.attn_lse_intermediates.raw_ptr[dst_slot] = logf(denom);
        }
    }
}

// Fast single-pass attention when all `rows = end - begin <= kCacheRows` are
// resident in `sp.kv_cache[0/1][0..rows-1]`.
template <class Step, int kHeadDim, int kQueriesPerKV, int kThreads,
          int kCacheRows, int kScoreTile>
__device__ __forceinline__ void cached_gqa_attention(
        const Step &g, int q_head_start, int rows, int part,
        bool terminal, GqaScratch<kHeadDim, kQueriesPerKV, kThreads, kCacheRows, kScoreTile> &sp) {
    static_assert(kHeadDim == 128);
    constexpr int kPvGroups = kThreads / (kHeadDim / 2);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float scale_log2 = g.attn_scale * kLog2E;

    // 1. QK^T scores: 8 lanes per KV row (64 rows in parallel across 512 threads).
    constexpr int kRowWidth = 8;
    const int lane_in_8 = tid & (kRowWidth - 1);
    const int p0 = lane_in_8 * 2;
    const unsigned mask8 = 0xffu << (lane & ~7);

    for (int r = tid >> 3; r < rows; r += kThreads / kRowWidth) {
        float dot[kQueriesPerKV] = {};
#pragma unroll
        for (int c = 0; c < 2; ++c) {
            const uint4 k4 = sp.kv_cache[0][r][p0 + c];
            const auto *k2 = reinterpret_cast<const __nv_bfloat162 *>(&k4);
#pragma unroll
            for (int h = 0; h < kQueriesPerKV; ++h) {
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
        for (int h = 0; h < kQueriesPerKV; ++h) {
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

    // 2. Softmax: 1 warp per query head (warps 0, 1, 2).
    if (warp < kQueriesPerKV) {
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

    // 3. PV accumulation: 8 groups of 64 threads (2 feature columns per thread).
    const int col2 = tid & 63;
    const int grp = tid >> 6;
    float2 acc[kQueriesPerKV] = {};
#pragma unroll 4
    for (int r = grp; r < rows; r += kPvGroups) {
        const float2 vv = __bfloat1622float2(
            reinterpret_cast<const __nv_bfloat162 *>(sp.kv_cache[1][r])[col2]);
#pragma unroll
        for (int h = 0; h < kQueriesPerKV; ++h) {
            const float w = sp.score[h][r];
            acc[h].x = fmaf(w, vv.x, acc[h].x);
            acc[h].y = fmaf(w, vv.y, acc[h].y);
        }
    }
#pragma unroll
    for (int h = 0; h < kQueriesPerKV; ++h) {
        reinterpret_cast<float2 *>(sp.pv_partial[grp][h])[col2] = acc[h];
    }
    __syncthreads();

    // 4. Fixed-order reduction across 8 PV groups & store (384 <= 512 threads).
    if (tid < kQueriesPerKV * kHeadDim) {
        const int h = tid / kHeadDim;
        const int d = tid % kHeadDim;
        float sum_v = 0.0f;
#pragma unroll
        for (int g_idx = 0; g_idx < kPvGroups; ++g_idx) {
            sum_v += sp.pv_partial[g_idx][h][d];
        }
        if (terminal) {
            g.attn_out.raw_ptr[(q_head_start + h) * kHeadDim + d] = __float2bfloat16_rn(sum_v);
        } else {
            const int slot = (q_head_start + h) * g.attn_lse_intermediates.cols() + part;
            g.attn_out_intermediates.raw_ptr[size_t(slot) * kHeadDim + d] = sum_v;
        }
    }
}

// Streaming online-softmax fallback when partition length exceeds `kCacheRows` (256).
template <class Step, int kHeadDim, int kQueriesPerKV, int kThreads,
          int kCacheRows, int kScoreTile>
__device__ __forceinline__ void streaming_gqa_attention(
        const Step &g, int layer, int kv_head, int q_head_start,
        int begin, int end, int preload_rows, int part, bool terminal,
        GqaScratch<kHeadDim, kQueriesPerKV, kThreads, kCacheRows, kScoreTile> &sp) {
    static_assert(kHeadDim == 128);
    constexpr int kPvGroups = kThreads / (kHeadDim / 2);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float scale_log2 = g.attn_scale * kLog2E;

    if (tid < kQueriesPerKV * kHeadDim) {
        sp.out_acc[tid / kHeadDim][tid % kHeadDim] = 0.0f;
    }
    if (tid < kQueriesPerKV) {
        sp.running_max[tid] = -CUDART_INF_F;
        sp.running_sum[tid] = 0.0f;
    }
    __syncthreads();

    constexpr int kRowWidth = 8;
    const int lane_in_8 = tid & (kRowWidth - 1);
    const int p0 = lane_in_8 * 2;
    const unsigned mask8 = 0xffu << (lane & ~7);
    const int col2 = tid & 63;
    const int grp = tid >> 6;

    for (int tile_start = begin; tile_start < end; tile_start += kScoreTile) {
        const int tile_len = min(kScoreTile, end - tile_start);
        const bool use_cache = (tile_start == begin);

        // 1. QK^T scores.
        for (int r = tid >> 3; r < tile_len; r += kThreads / kRowWidth) {
            const int tok = tile_start + r;
            const uint4 *k_src = (use_cache && r < preload_rows)
                ? sp.kv_cache[0][r]
                : reinterpret_cast<const uint4 *>(g.k_cache.ptr(layer, tok, kv_head, 0));
            float dot[kQueriesPerKV] = {};
#pragma unroll
            for (int c = 0; c < 2; ++c) {
                const uint4 k4 = k_src[p0 + c];
                const auto *k2 = reinterpret_cast<const __nv_bfloat162 *>(&k4);
#pragma unroll
                for (int h = 0; h < kQueriesPerKV; ++h) {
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
            for (int h = 0; h < kQueriesPerKV; ++h) {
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

        // 2. Online softmax update.
        if (warp < kQueriesPerKV) {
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

        // 3. PV accumulation with online rescaling.
        float2 acc[kQueriesPerKV] = {};
        for (int r = grp; r < tile_len; r += kPvGroups) {
            const int tok = tile_start + r;
            const __nv_bfloat162 *v_src = (use_cache && r < preload_rows)
                ? reinterpret_cast<const __nv_bfloat162 *>(sp.kv_cache[1][r])
                : reinterpret_cast<const __nv_bfloat162 *>(g.v_cache.ptr(layer, tok, kv_head, 0));
            const float2 vv = __bfloat1622float2(v_src[col2]);
#pragma unroll
            for (int h = 0; h < kQueriesPerKV; ++h) {
                const float w = sp.score[h][r];
                acc[h].x = fmaf(w, vv.x, acc[h].x);
                acc[h].y = fmaf(w, vv.y, acc[h].y);
            }
        }
#pragma unroll
        for (int h = 0; h < kQueriesPerKV; ++h) {
            reinterpret_cast<float2 *>(sp.pv_partial[grp][h])[col2] = acc[h];
        }
        __syncthreads();

        if (tid < kQueriesPerKV * kHeadDim) {
            const int h = tid / kHeadDim;
            const int d = tid % kHeadDim;
            float sum_v = 0.0f;
#pragma unroll
            for (int g_idx = 0; g_idx < kPvGroups; ++g_idx) {
                sum_v += sp.pv_partial[g_idx][h][d];
            }
            sp.out_acc[h][d] = fmaf(sp.out_acc[h][d], sp.rescale[h], sum_v);
        }
        __syncthreads();
    }

    if (tid < kQueriesPerKV * kHeadDim) {
        const int h = tid / kHeadDim;
        const int d = tid % kHeadDim;
        const float norm_val = sp.out_acc[h][d] / sp.running_sum[h];
        if (terminal) {
            g.attn_out.raw_ptr[(q_head_start + h) * kHeadDim + d] = __float2bfloat16_rn(norm_val);
        } else {
            const int slot = (q_head_start + h) * g.attn_lse_intermediates.cols() + part;
            g.attn_out_intermediates.raw_ptr[size_t(slot) * kHeadDim + d] = norm_val;
            if (d == 0) {
                g.attn_lse_intermediates.raw_ptr[slot] =
                    sp.running_max[h] + log2f(sp.running_sum[h]);
            }
        }
    }
}

// Register-PV paths use a separate cache tile for GQA and an in-scratch
// cache tile for MHA. Keep their original shared-memory layouts.
template <int Rows, int Group>
struct KvCacheTile {
    uint4 keys_values[2][Rows][Group];
};

template <int Rows, int Group>
__device__ __forceinline__ KvCacheTile<Rows, Group> &dynamic_kv_cache() {
    extern __shared__ __align__(128) bf16 attention_workspace[];
    return *reinterpret_cast<KvCacheTile<Rows, Group> *>(attention_workspace);
}

template <int kHeadDim, int kThreads, int kScoreTile, int kGroup, int kQueriesPerKV>
struct RegisterGqaScratch {
    alignas(16) uint2 query[kQueriesPerKV][32];
    alignas(16) uint2 current_k[32], current_v[32];
    float score[kQueriesPerKV][kScoreTile];
    float sum[kQueriesPerKV], maximum[kQueriesPerKV], old_scale[kQueriesPerKV];
    alignas(16) float numerator[kThreads / kGroup][kQueriesPerKV][kHeadDim];
};

// An eight-lane group computes both queries' dot product for a single KV row.
// Within this path every KV row is resident, including the current token.
template <int Rows, int kCacheRows, class Step, int kHeadDim, int kThreads, int kScoreTile, int kGroup, int kQueriesPerKV>
__device__ __forceinline__ void cached_register_gqa(const Step &g, int head, int length, int part,
                                                 bool terminal, RegisterGqaScratch<kHeadDim, kThreads, kScoreTile, kGroup, kQueriesPerKV> &s) {
    constexpr int width = 8;
    static_assert(Rows % 32 == 0 && Rows <= kCacheRows && Rows <= kScoreTile);
    static_assert(kHeadDim == width * 2 * 8 && kQueriesPerKV == 2);
    static_assert(kThreads % (kHeadDim / 2) == 0);
    constexpr int pv_groups = kThreads / (kHeadDim / 2);
    const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
    const int feature = (tid % width) * (kHeadDim / width);
    for (int row = tid / width; row < length; row += kThreads / width) {
        float dot[2] = {};
#pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk) {
            const int packet = feature / 8 + chunk;
            const auto key = dynamic_kv_cache<kCacheRows, kGroup>().keys_values[0][row][packet];
#pragma unroll
            for (int h = 0; h < kQueriesPerKV; ++h) {
                const auto q = reinterpret_cast<const uint4 *>(s.query[h])[packet];
#pragma unroll
                for (int j = 0; j < 8; ++j)
                    dot[h] = fmaf(__bfloat162float(reinterpret_cast<const bf16 *>(&key)[j]),
                                  __bfloat162float(reinterpret_cast<const bf16 *>(&q)[j]), dot[h]);
            }
        }
#pragma unroll
        for (int h = 0; h < kQueriesPerKV; ++h) {
            const unsigned mask = 0xffu << (lane & ~7);
#pragma unroll
            for (int d = width / 2; d; d >>= 1)
                dot[h] += __shfl_down_sync(mask, dot[h], d, width);
            if ((lane % width) == 0)
                s.score[h][row] = dot[h] * (g.attn_scale * 1.4426950408889634f);
        }
    }
    __syncthreads();
    if (warp < kQueriesPerKV) {
        float values[Rows / 32], maximum = -CUDART_INF_F;
#pragma unroll
        for (int i = 0; i < Rows / 32; ++i) {
            int t = 32 * i + lane;
            values[i] = t < length ? s.score[warp][t] : -CUDART_INF_F;
            maximum = fmaxf(maximum, values[i]);
        }
        maximum = warp_max(maximum);
        float denom = 0.f;
#pragma unroll
        for (int i = 0; i < Rows / 32; ++i) {
            values[i] = exp2f(values[i] - maximum);
            denom += values[i];
        }
        denom = warp_sum(denom);
#pragma unroll
        for (int i = 0; i < Rows / 32; ++i) {
            int t = i * 32 + lane;
            if (t < length)
                s.score[warp][t] = values[i] / denom;
        }
        if (!terminal && lane == 0)
            g.attn_lse_intermediates
                .raw_ptr[(head + warp) * g.attn_lse_intermediates.cols() + part] =
                maximum + log2f(denom);
    }
    __syncthreads();
    // Each group computes two feature columns per thread for strided tokens.
    const int column = (tid & 63) * 2;
    const int group = tid >> 6;
    float2 accum[kQueriesPerKV] = {};
#pragma unroll 4
    for (int t = group; t < length; t += pv_groups) {
        const float2 v = __bfloat1622float2(
            reinterpret_cast<const __nv_bfloat162 *>(dynamic_kv_cache<kCacheRows, kGroup>().keys_values[1][t])[column / 2]);
#pragma unroll
        for (int h = 0; h < kQueriesPerKV; ++h) {
            const float w = s.score[h][t];
            accum[h].x = fmaf(w, v.x, accum[h].x);
            accum[h].y = fmaf(w, v.y, accum[h].y);
        }
    }
#pragma unroll
    for (int h = 0; h < kQueriesPerKV; ++h)
        reinterpret_cast<float2 *>(s.numerator[group][h])[column / 2] = accum[h];
    __syncthreads();
    for (int i = tid; i < kQueriesPerKV * kHeadDim; i += kThreads) {
        const int h = i / kHeadDim, d = i % kHeadDim;
        float result = 0.f;
#pragma unroll
        for (int j = 0; j < pv_groups; ++j)
            result += s.numerator[j][h][d];
        if (terminal)
            g.attn_out.raw_ptr[head * kHeadDim + i] = __float2bfloat16_rn(result);
        else
            g.attn_out_intermediates
                .raw_ptr[((head + h) * g.attn_lse_intermediates.cols() + part) * kHeadDim + d] =
                result;
    }
}

template <int kKVHeads, int kCacheRows, class Step, int kHeadDim, int kThreads, int kScoreTile, int kGroup, int kQueriesPerKV>
__device__ __forceinline__ void streaming_register_gqa(const Step &g, int head,
                                                     size_t cache_offset, int begin, int end,
                                                     int part, bool terminal, int prefetched,
                                                     RegisterGqaScratch<kHeadDim, kThreads, kScoreTile, kGroup, kQueriesPerKV> &s) {
    constexpr int kFeatures = kHeadDim / kGroup;
    constexpr int kGroups = kThreads / kGroup;
    const int tid = threadIdx.x, group = tid / kGroup, lane = tid % kGroup;
    const unsigned mask = (tid & kGroup) ? 0xffff0000u : 0x0000ffffu;
    const int feature = lane * kFeatures;
    const int warp = tid / 32, warp_lane = tid % 32;
    float query[kQueriesPerKV][kFeatures];
    float out[kQueriesPerKV][kFeatures] = {};
#pragma unroll
    for (int h = 0; h < kQueriesPerKV; ++h) {
        uint4 packed =
            *reinterpret_cast<const uint4 *>(reinterpret_cast<const bf16 *>(s.query[h]) + feature);
#pragma unroll
        for (int j = 0; j < kFeatures; ++j)
            query[h][j] = __bfloat162float(reinterpret_cast<const bf16 *>(&packed)[j]);
    }
    if (tid < kQueriesPerKV) {
        s.sum[tid] = 0.f;
        s.maximum[tid] = -CUDART_INF_F;
    }
    __syncthreads();
    const float scale = g.attn_scale * 1.4426950408889634f;

    // Store scores once per token. The QK and PV loops have independent loads
    // across multiple unrolled rows, and a single softmax serves every value column.
    for (int base = begin; base < end; base += kScoreTile) {
        const int length = min(kScoreTile, end - base);
        const size_t off = cache_offset + size_t(base) * (kKVHeads * kHeadDim) + feature;
#pragma unroll 4
        for (int t = group; t < length; t += kGroups) {
            const uint4 key = (base + t == g.pos_id)
                                  ? reinterpret_cast<const uint4 *>(s.current_k)[lane]
                              : base == begin && t < prefetched
                                  ? dynamic_kv_cache<kCacheRows, kGroup>().keys_values[0][t][lane]
                                  : *reinterpret_cast<const uint4 *>(g.k_cache.raw_ptr + off +
                                                                     t * (kKVHeads * kHeadDim));
#pragma unroll
            for (int h = 0; h < kQueriesPerKV; ++h) {
                float dot = 0.f;
#pragma unroll
                for (int j = 0; j < kFeatures; ++j)
                    dot = fmaf(query[h][j],
                               __bfloat162float(reinterpret_cast<const bf16 *>(&key)[j]), dot);
#pragma unroll
                for (int d = kGroup / 2; d; d >>= 1)
                    dot += __shfl_xor_sync(mask, dot, d, kGroup);
                if (lane == 0)
                    s.score[h][t] = dot * scale;
            }
        }
        __syncthreads();
        if (warp < kQueriesPerKV) {
            online_softmax<kScoreTile>(
                s.score[warp], length, warp_lane, s.maximum[warp], s.sum[warp], s.old_scale[warp]);
        }
        __syncthreads();
        if (base != begin) {
#pragma unroll
            for (int h = 0; h < kQueriesPerKV; ++h)
#pragma unroll
                for (int j = 0; j < kFeatures; ++j)
                    out[h][j] *= s.old_scale[h];
        }
#pragma unroll 4
        for (int t = group; t < length; t += kGroups) {
            const uint4 val = (base + t == g.pos_id)
                                  ? reinterpret_cast<const uint4 *>(s.current_v)[lane]
                              : base == begin && t < prefetched
                                  ? dynamic_kv_cache<kCacheRows, kGroup>().keys_values[1][t][lane]
                                  : *reinterpret_cast<const uint4 *>(g.v_cache.raw_ptr + off +
                                                                     t * (kKVHeads * kHeadDim));
#pragma unroll
            for (int h = 0; h < kQueriesPerKV; ++h) {
                const float w = s.score[h][t];
#pragma unroll
                for (int j = 0; j < kFeatures; ++j)
                    out[h][j] = fmaf(w, __bfloat162float(reinterpret_cast<const bf16 *>(&val)[j]),
                                     out[h][j]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int h = 0; h < kQueriesPerKV; ++h)
#pragma unroll
        for (int j = 0; j < kFeatures; ++j)
            s.numerator[group][h][feature + j] = out[h][j];
    __syncthreads();
    if (!terminal && tid < kQueriesPerKV) {
        const float denom = s.sum[tid];
        g.attn_lse_intermediates.raw_ptr[(head + tid) * g.attn_lse_intermediates.cols() + part] =
            denom > 0.f ? s.maximum[tid] + log2f(denom) : -CUDART_INF_F;
    }
    for (int i = tid; i < kQueriesPerKV * kHeadDim; i += kThreads) {
        const int h = i / kHeadDim, d = i % kHeadDim;
        float result = 0.f;
#pragma unroll
        for (int group_idx = 0; group_idx < kGroups; ++group_idx)
            result += s.numerator[group_idx][h][d];
        result = s.sum[h] > 0.f ? result / s.sum[h] : 0.f;
        if (terminal)
            g.attn_out.raw_ptr[head * kHeadDim + i] = __float2bfloat16_rn(result);
        else
            g.attn_out_intermediates
                .raw_ptr[((head + h) * g.attn_lse_intermediates.cols() + part) * kHeadDim + d] =
                result;
    }
}

template <int kHeadDim, int kThreads, int kScoreTile, int kGroup, int kCacheRows>
struct alignas(128) RegisterMhaScratch {
    // 2 * 128 * 16 * 16 B = 64 KiB resident K/V cache window.
    alignas(128) uint4 keys_values[2][kCacheRows][kGroup];
    alignas(16) uint2 query[32];  // 128 bf16 = 256 B
    alignas(16) float score[kScoreTile];
    float sum;
    float maximum;
    float old_scale;
    alignas(16) float numerator[kThreads / kGroup][kHeadDim];
};

template <int kKVHeads, class Step, int kHeadDim, int kThreads, int kScoreTile, int kGroup, int kCacheRows>
__device__ __forceinline__ void preload_register_mha_history(
        const Step &g, size_t cache_offset, int begin, int end,
        RegisterMhaScratch<kHeadDim, kThreads, kScoreTile, kGroup, kCacheRows> &s) {
    constexpr int kFeatures = kHeadDim / kGroup;
    const int count = max(0, min(kCacheRows, min(g.pos_id, end) - begin));
    for (int i = threadIdx.x; i < count * kGroup; i += kThreads) {
        const int t = i / kGroup;
        const int lane = i % kGroup;
        const size_t src =
            cache_offset + size_t(begin + t) * (kKVHeads * kHeadDim) + lane * kFeatures;
        const uint32_t k_dst =
            static_cast<uint32_t>(__cvta_generic_to_shared(&s.keys_values[0][t][lane]));
        const uint32_t v_dst =
            static_cast<uint32_t>(__cvta_generic_to_shared(&s.keys_values[1][t][lane]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(k_dst), "l"(g.k_cache.raw_ptr + src) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                     :: "r"(v_dst), "l"(g.v_cache.raw_ptr + src) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int Rows, class Step, int kHeadDim, int kThreads, int kScoreTile, int kGroup, int kCacheRows>
__device__ __forceinline__ void cached_register_mha(
        const Step &g, int head, int length, int part, bool terminal,
        RegisterMhaScratch<kHeadDim, kThreads, kScoreTile, kGroup, kCacheRows> &s) {
    constexpr int kWidth = 8;
    static_assert(Rows % 32 == 0 && Rows <= kCacheRows && Rows <= kScoreTile);
    static_assert(kHeadDim == kWidth * 2 * 8);
    static_assert(kThreads % (kHeadDim / 2) == 0);
    constexpr int kPvGroups = kThreads / (kHeadDim / 2);  // 512 / 64 = 8

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int feature = (tid % kWidth) * (kHeadDim / kWidth);
    const float scale = g.attn_scale * kLog2E;

    for (int row = tid / kWidth; row < length; row += kThreads / kWidth) {
        float dot = 0.0f;
#pragma unroll
        for (int chunk = 0; chunk < 2; ++chunk) {
            const int packet = feature / 8 + chunk;
            const uint4 key = s.keys_values[0][row][packet];
            const uint4 q = reinterpret_cast<const uint4 *>(s.query)[packet];
            const bf16 *kb = reinterpret_cast<const bf16 *>(&key);
            const bf16 *qb = reinterpret_cast<const bf16 *>(&q);
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                dot = fmaf(__bfloat162float(kb[j]), __bfloat162float(qb[j]), dot);
            }
        }
        const unsigned mask = 0xffu << (lane & ~7);
#pragma unroll
        for (int d = kWidth / 2; d > 0; d >>= 1) {
            dot += __shfl_down_sync(mask, dot, d, kWidth);
        }
        if ((lane % kWidth) == 0) {
            s.score[row] = dot * scale;
        }
    }
    __syncthreads();

    if (warp == 0) {
        float values[Rows / 32];
        float maximum = -CUDART_INF_F;
#pragma unroll
        for (int i = 0; i < Rows / 32; ++i) {
            const int t = 32 * i + lane;
            values[i] = t < length ? s.score[t] : -CUDART_INF_F;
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
                s.score[t] = values[i] / denom;
            }
        }
        if (!terminal && lane == 0) {
            g.attn_lse_intermediates.raw_ptr[head * g.attn_lse_intermediates.cols() + part] =
                maximum + log2f(denom);
        }
    }
    __syncthreads();

    const int column = (tid & 63) * 2;
    const int group = tid >> 6;
    float2 accum = make_float2(0.0f, 0.0f);
#pragma unroll 4
    for (int t = group; t < length; t += kPvGroups) {
        const float2 v = __bfloat1622float2(
            reinterpret_cast<const __nv_bfloat162 *>(s.keys_values[1][t])[column / 2]);
        const float w = s.score[t];
        accum.x = fmaf(w, v.x, accum.x);
        accum.y = fmaf(w, v.y, accum.y);
    }
    reinterpret_cast<float2 *>(s.numerator[group])[column / 2] = accum;
    __syncthreads();

    for (int d = tid; d < kHeadDim; d += kThreads) {
        float result = 0.0f;
#pragma unroll
        for (int j = 0; j < kPvGroups; ++j) {
            result += s.numerator[j][d];
        }
        if (terminal) {
            g.attn_out.raw_ptr[head * kHeadDim + d] = __float2bfloat16_rn(result);
        } else {
            const int slot = head * g.attn_lse_intermediates.cols() + part;
            g.attn_out_intermediates.raw_ptr[size_t(slot) * kHeadDim + d] = result;
        }
    }
}

template <int kKVHeads, class Step, int kHeadDim, int kThreads, int kScoreTile, int kGroup, int kCacheRows>
__device__ __forceinline__ void streaming_register_mha(
        const Step &g, int head, size_t cache_offset, int begin, int end,
        int part, bool terminal, int prefetched, RegisterMhaScratch<kHeadDim, kThreads, kScoreTile, kGroup, kCacheRows> &s) {
    constexpr int kFeatures = kHeadDim / kGroup;
    constexpr int kGroups = kThreads / kGroup;  // 512 / 16 = 32
    const int tid = threadIdx.x;
    const int group = tid / kGroup;
    const int lane = tid % kGroup;
    const unsigned mask = (tid & kGroup) ? 0xffff0000u : 0x0000ffffu;
    const int feature = lane * kFeatures;
    const int warp = tid >> 5;
    const int warp_lane = tid & 31;

    float q_reg[kFeatures];
    float out[kFeatures] = {};
    const uint4 q_packed =
        *reinterpret_cast<const uint4 *>(reinterpret_cast<const bf16 *>(s.query) + feature);
#pragma unroll
    for (int j = 0; j < kFeatures; ++j) {
        q_reg[j] = __bfloat162float(reinterpret_cast<const bf16 *>(&q_packed)[j]);
    }
    if (tid == 0) {
        s.sum = 0.0f;
        s.maximum = -CUDART_INF_F;
    }
    __syncthreads();

    const float scale = g.attn_scale * kLog2E;
    for (int base = begin; base < end; base += kScoreTile) {
        const int length = min(kScoreTile, end - base);
        const size_t off = cache_offset + size_t(base) * (kKVHeads * kHeadDim) + feature;
#pragma unroll 4
        for (int t = group; t < length; t += kGroups) {
            const uint4 key =
                (base == begin && t < prefetched)
                    ? s.keys_values[0][t][lane]
                    : *reinterpret_cast<const uint4 *>(
                          g.k_cache.raw_ptr + off + size_t(t) * (kKVHeads * kHeadDim));
            const bf16 *kb = reinterpret_cast<const bf16 *>(&key);
            float dot = 0.0f;
#pragma unroll
            for (int j = 0; j < kFeatures; ++j) {
                dot = fmaf(q_reg[j], __bfloat162float(kb[j]), dot);
            }
#pragma unroll
            for (int d = kGroup / 2; d > 0; d >>= 1) {
                dot += __shfl_xor_sync(mask, dot, d, kGroup);
            }
            if (lane == 0) {
                s.score[t] = dot * scale;
            }
        }
        __syncthreads();

        if (warp == 0) {
            online_softmax<kScoreTile, true>(
                s.score, length, warp_lane, s.maximum, s.sum, s.old_scale);
        }
        __syncthreads();

        if (base != begin) {
            const float rs = s.old_scale;
#pragma unroll
            for (int j = 0; j < kFeatures; ++j) {
                out[j] *= rs;
            }
        }
#pragma unroll 4
        for (int t = group; t < length; t += kGroups) {
            const uint4 val =
                (base == begin && t < prefetched)
                    ? s.keys_values[1][t][lane]
                    : *reinterpret_cast<const uint4 *>(
                          g.v_cache.raw_ptr + off + size_t(t) * (kKVHeads * kHeadDim));
            const bf16 *vb = reinterpret_cast<const bf16 *>(&val);
            const float w = s.score[t];
#pragma unroll
            for (int j = 0; j < kFeatures; ++j) {
                out[j] = fmaf(w, __bfloat162float(vb[j]), out[j]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int j = 0; j < kFeatures; ++j) {
        s.numerator[group][feature + j] = out[j];
    }
    __syncthreads();

    if (!terminal && tid == 0) {
        const float denom = s.sum;
        g.attn_lse_intermediates.raw_ptr[head * g.attn_lse_intermediates.cols() + part] =
            denom > 0.0f ? s.maximum + log2f(denom) : -CUDART_INF_F;
    }
    for (int d = tid; d < kHeadDim; d += kThreads) {
        float result = 0.0f;
#pragma unroll
        for (int g_idx = 0; g_idx < kGroups; ++g_idx) {
            result += s.numerator[g_idx][d];
        }
        result = s.sum > 0.0f ? result / s.sum : 0.0f;
        if (terminal) {
            g.attn_out.raw_ptr[head * kHeadDim + d] = __float2bfloat16_rn(result);
        } else {
            const int slot = head * g.attn_lse_intermediates.cols() + part;
            g.attn_out_intermediates.raw_ptr[size_t(slot) * kHeadDim + d] = result;
        }
    }
}

// One warp merges one head in the caller's fixed partial order.
template <int HeadDim, bool Log2Lse, class Step>
__device__ __forceinline__ void reduce_partials_float4(
        const Step &g, int head, int lane, int count, const int *indices,
        bool terminal, int target) {
    static_assert(HeadDim == 32 * 4);
    using Offset = std::conditional_t<Log2Lse, size_t, int>;
    const int base = head * g.attn_lse_intermediates.cols();
    const float *lse = g.attn_lse_intermediates.raw_ptr + base;
    const int slot = lane < count ? indices[lane] : 0;
    const float local_lse = lane < count ? lse[slot] : -CUDART_INF_F;
    const float max_lse = warp_max(local_lse);
    float factor = lane < count ? exp2f(local_lse - max_lse) : 0.0f;
    const float denom = warp_sum(factor);
    factor /= denom;

    float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int i = 0; i < count; ++i) {
        const int p = __shfl_sync(0xffffffffu, slot, i);
        const float f = __shfl_sync(0xffffffffu, factor, i);
        const float4 value = reinterpret_cast<const float4 *>(
            g.attn_out_intermediates.raw_ptr + Offset(base + p) * HeadDim)[lane];
        sum.x = fmaf(f, value.x, sum.x);
        sum.y = fmaf(f, value.y, sum.y);
        sum.z = fmaf(f, value.z, sum.z);
        sum.w = fmaf(f, value.w, sum.w);
    }

    if (terminal) {
        auto *dst = reinterpret_cast<__nv_bfloat162 *>(g.attn_out.raw_ptr + head * HeadDim);
        dst[2 * lane] = __floats2bfloat162_rn(sum.x, sum.y);
        dst[2 * lane + 1] = __floats2bfloat162_rn(sum.z, sum.w);
    } else {
        reinterpret_cast<float4 *>(
            g.attn_out_intermediates.raw_ptr + Offset(base + target) * HeadDim)[lane] = sum;
        if (lane == 0) {
            g.attn_lse_intermediates.raw_ptr[base + target] = Log2Lse ? log2f(denom) + max_lse : logf(denom);
        }
    }
}

// One lane owns a feature. Keep the eight-group summation order: at P=16
// combine partials i and i+8 with FMA before the separately rounded group sum.
template <int Parts, int kMergeGroups, int kQueriesPerKV, int kHeadDim,
          int kAttnIntermediateCols, class Step>
__device__ __forceinline__ void merge_contiguous(const Step &g, int head) {
    static_assert(Parts == kMergeGroups || Parts == 2 * kMergeGroups);
    const int tid = threadIdx.x;
    if (tid >= kQueriesPerKV * kHeadDim)
        return;
    const int lane = tid % 32, h = tid / kHeadDim, feature = tid % kHeadDim;
    const int base = (head + h) * kAttnIntermediateCols;
    const float lse = lane < Parts ? g.attn_lse_intermediates.raw_ptr[base + lane] : -CUDART_INF_F;
    const float max_lse = warp_max(lse);
    float w = lane < Parts ? exp2f(lse - max_lse) : 0.0f;
    const float denom = warp_sum(w);
    w /= denom;
    const float *src = g.attn_out_intermediates.raw_ptr + base * kHeadDim + feature;
    float out = 0.f;
#pragma unroll
    for (int i = 0; i < kMergeGroups; ++i) {
        float value = __fmul_rn(__shfl_sync(0xffffffff, w, i), src[i * kHeadDim]);
        if constexpr (Parts == 2 * kMergeGroups)
            value = fmaf(__shfl_sync(0xffffffff, w, i + kMergeGroups),
                         src[(i + kMergeGroups) * kHeadDim], value);
        out = __fadd_rn(out, value);
    }
    g.attn_out.raw_ptr[(head + h) * kHeadDim + feature] = bf16(out);
}

// Fast single-pass attention when all `rows = end - begin <= kCacheRows` are
// resident in `sp.kv_cache[0/1][0..rows-1]`.
template <class Step, int kHeadDim, int kQueriesPerKV, int kThreads,
          int kCacheRows, int kScoreTile>
__device__ __forceinline__ void cached_gqa64(
        const Step &g, int q_head_start, int rows, int part,
        bool terminal, GqaScratch<kHeadDim, kQueriesPerKV, kThreads, kCacheRows, kScoreTile> &sp) {
    static_assert(kHeadDim == 64 && kQueriesPerKV == 4);
    constexpr int kPvGroups = kThreads / (kHeadDim / 2);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float scale_log2 = g.args.attn_scale * kLog2E;

    // Small split partitions use the scalar core to avoid MMA setup.
    if (rows >= 128 || (terminal && rows >= 64)) {
        // One warp scores 16 keys against the four queries that share this KV head.
        const int row_in_eight = lane >> 2;
        const int k_pair = lane & 3;
        const auto *q = reinterpret_cast<const uint32_t *>(sp.q_smem[row_in_eight & 3]);
        for (int tile = warp * 16; tile < rows; tile += 16 * (kThreads / 32)) {
            const int row = tile + row_in_eight;
            const int load_row = min(tile + (lane & 15), rows - 1);
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
            for (int col = 0; col < kHeadDim / 8; col += 2) {
                const int load_col = (col + (lane >> 4)) ^ (load_row & 7);
                const uint32_t address = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&sp.kv_cache[0][load_row][load_col]));
                uint32_t a0, a1, a2, a3;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                             : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3) : "r"(address));
                const uint32_t b0 = q[4 * col + k_pair];
                const uint32_t b1 = q[4 * (col + 1) + k_pair];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                    : "+f"(s0), "+f"(s1), "+f"(s2), "+f"(s3)
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
            if (k_pair < 2 && row < rows) {
                sp.score[k_pair * 2][row] = s0 * scale_log2;
                sp.score[k_pair * 2 + 1][row] = s1 * scale_log2;
                if (row + 8 < rows) {
                    sp.score[k_pair * 2][row + 8] = s2 * scale_log2;
                    sp.score[k_pair * 2 + 1][row + 8] = s3 * scale_log2;
                }
            }
        }
    } else {
        // 1. QK^T scores: 8 lanes per KV row (1 uint4 = 8 bf16 per lane, 64 rows in parallel).
        constexpr int kRowWidth = 8;
        const int lane_in_8 = tid & (kRowWidth - 1);
        const unsigned mask8 = 0xffu << (lane & ~7);

        for (int r = tid >> 3; r < rows; r += kThreads / kRowWidth) {
            const uint4 k4 = sp.kv_cache[0][r][lane_in_8 ^ (r & 7)];
            const auto *k2 = reinterpret_cast<const __nv_bfloat162 *>(&k4);
            float dot[kQueriesPerKV] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int h = 0; h < kQueriesPerKV; ++h) {
                const uint4 q4 = reinterpret_cast<const uint4 *>(sp.q_smem[h])[lane_in_8];
                const auto *q2 = reinterpret_cast<const __nv_bfloat162 *>(&q4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 kf = __bfloat1622float2(k2[j]);
                    const float2 qf = __bfloat1622float2(q2[j]);
                    dot[h] = fmaf(kf.x, qf.x, dot[h]);
                    dot[h] = fmaf(kf.y, qf.y, dot[h]);
                }
            }
#pragma unroll
            for (int h = 0; h < kQueriesPerKV; ++h) {
#pragma unroll
                for (int d = kRowWidth / 2; d > 0; d >>= 1) {
                    dot[h] += __shfl_down_sync(mask8, dot[h], d, kRowWidth);
                }
                if (lane_in_8 == 0) {
                    sp.score[h][r] = dot[h] * scale_log2;
                }
            }
        }
    }
    __syncthreads();

    // 2. Softmax: 1 warp per query head (warps 0, 1, 2, 3).
    if (warp < kQueriesPerKV) {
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
            g.args.attn_lse_intermediates.raw_ptr[
                (q_head_start + warp) * g.args.attn_lse_intermediates.cols() + part] =
                max_s + log2f(denom);
        }
    }
    __syncthreads();

    // 3. PV accumulation: 16 groups of 32 threads (2 feature columns per thread).
    const int col2 = tid & 31;
    const int grp = tid >> 5;
    float2 acc[kQueriesPerKV] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
#pragma unroll 4
    for (int r = grp; r < rows; r += kPvGroups) {
        const float2 vv = __bfloat1622float2(
            reinterpret_cast<const __nv_bfloat162 *>(sp.kv_cache[1][r])[col2]);
#pragma unroll
        for (int h = 0; h < kQueriesPerKV; ++h) {
            const float w = sp.score[h][r];
            acc[h].x = fmaf(w, vv.x, acc[h].x);
            acc[h].y = fmaf(w, vv.y, acc[h].y);
        }
    }
#pragma unroll
    for (int h = 0; h < kQueriesPerKV; ++h) {
        reinterpret_cast<float2 *>(sp.pv_partial[grp][h])[col2] = acc[h];
    }
    __syncthreads();

    // 4. Fixed-order reduction across 16 PV groups & store (256 <= 512 threads).
    if (tid < kQueriesPerKV * kHeadDim) {
        const int h = tid >> 6;
        const int d = tid & 63;
        float sum_v = 0.0f;
#pragma unroll
        for (int g_idx = 0; g_idx < kPvGroups; ++g_idx) {
            sum_v += sp.pv_partial[g_idx][h][d];
        }
        if (terminal) {
            g.args.attn_out.raw_ptr[(q_head_start + h) * kHeadDim + d] = __float2bfloat16_rn(sum_v);
        } else {
            const int slot = (q_head_start + h) * g.args.attn_lse_intermediates.cols() + part;
            g.args.attn_out_intermediates.raw_ptr[size_t(slot) * kHeadDim + d] = sum_v;
        }
    }
}

// Streaming online-softmax fallback when partition length exceeds `kCacheRows` (512).
template <class Step, int kHeadDim, int kQueriesPerKV, int kThreads,
          int kCacheRows, int kScoreTile>
__device__ __forceinline__ void streaming_gqa64(
        const Step &g, int layer, int kv_head, int q_head_start,
        int begin, int end, int preload_rows, int part, bool terminal,
        GqaScratch<kHeadDim, kQueriesPerKV, kThreads, kCacheRows, kScoreTile> &sp) {
    static_assert(kHeadDim == 64 && kQueriesPerKV == 4);
    constexpr int kPvGroups = kThreads / (kHeadDim / 2);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float scale_log2 = g.args.attn_scale * kLog2E;

    if (tid < kQueriesPerKV * kHeadDim) {
        sp.out_acc[tid >> 6][tid & 63] = 0.0f;
    }
    if (tid < kQueriesPerKV) {
        sp.running_max[tid] = -CUDART_INF_F;
        sp.running_sum[tid] = 0.0f;
    }
    __syncthreads();

    constexpr int kRowWidth = 8;
    const int lane_in_8 = tid & (kRowWidth - 1);
    const unsigned mask8 = 0xffu << (lane & ~7);
    const int col2 = tid & 31;
    const int grp = tid >> 5;

    for (int tile_start = begin; tile_start < end; tile_start += kScoreTile) {
        const int tile_len = min(kScoreTile, end - tile_start);
        const bool use_cache = (tile_start == begin);

        // 1. QK^T scores.
        for (int r = tid >> 3; r < tile_len; r += kThreads / kRowWidth) {
            const int tok = tile_start + r;
            const uint4 *k_src = (use_cache && r < preload_rows)
                ? sp.kv_cache[0][r]
                : reinterpret_cast<const uint4 *>(g.args.k_cache.ptr(layer, tok, kv_head, 0));
            const uint4 k4 = k_src[lane_in_8 ^ (use_cache && r < preload_rows ? (r & 7) : 0)];
            const auto *k2 = reinterpret_cast<const __nv_bfloat162 *>(&k4);
            float dot[kQueriesPerKV] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int h = 0; h < kQueriesPerKV; ++h) {
                const uint4 q4 = reinterpret_cast<const uint4 *>(sp.q_smem[h])[lane_in_8];
                const auto *q2 = reinterpret_cast<const __nv_bfloat162 *>(&q4);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 kf = __bfloat1622float2(k2[j]);
                    const float2 qf = __bfloat1622float2(q2[j]);
                    dot[h] = fmaf(kf.x, qf.x, dot[h]);
                    dot[h] = fmaf(kf.y, qf.y, dot[h]);
                }
            }
#pragma unroll
            for (int h = 0; h < kQueriesPerKV; ++h) {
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

        // 2. Online softmax update.
        if (warp < kQueriesPerKV) {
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

        // 3. PV accumulation with online rescaling.
        float2 acc[kQueriesPerKV] = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
        for (int r = grp; r < tile_len; r += kPvGroups) {
            const int tok = tile_start + r;
            const __nv_bfloat162 *v_src = (use_cache && r < preload_rows)
                ? reinterpret_cast<const __nv_bfloat162 *>(sp.kv_cache[1][r])
                : reinterpret_cast<const __nv_bfloat162 *>(g.args.v_cache.ptr(layer, tok, kv_head, 0));
            const float2 vv = __bfloat1622float2(v_src[col2]);
#pragma unroll
            for (int h = 0; h < kQueriesPerKV; ++h) {
                const float w = sp.score[h][r];
                acc[h].x = fmaf(w, vv.x, acc[h].x);
                acc[h].y = fmaf(w, vv.y, acc[h].y);
            }
        }
#pragma unroll
        for (int h = 0; h < kQueriesPerKV; ++h) {
            reinterpret_cast<float2 *>(sp.pv_partial[grp][h])[col2] = acc[h];
        }
        __syncthreads();

        if (tid < kQueriesPerKV * kHeadDim) {
            const int h = tid >> 6;
            const int d = tid & 63;
            float sum_v = 0.0f;
#pragma unroll
            for (int g_idx = 0; g_idx < kPvGroups; ++g_idx) {
                sum_v += sp.pv_partial[g_idx][h][d];
            }
            sp.out_acc[h][d] = fmaf(sp.out_acc[h][d], sp.rescale[h], sum_v);
        }
        __syncthreads();
    }

    if (tid < kQueriesPerKV * kHeadDim) {
        const int h = tid >> 6;
        const int d = tid & 63;
        const float norm_val = sp.out_acc[h][d] / sp.running_sum[h];
        if (terminal) {
            g.args.attn_out.raw_ptr[(q_head_start + h) * kHeadDim + d] = __float2bfloat16_rn(norm_val);
        } else {
            const int slot = (q_head_start + h) * g.args.attn_lse_intermediates.cols() + part;
            g.args.attn_out_intermediates.raw_ptr[size_t(slot) * kHeadDim + d] = norm_val;
            if (d == 0) {
                g.args.attn_lse_intermediates.raw_ptr[slot] =
                    sp.running_max[h] + log2f(sp.running_sum[h]);
            }
        }
    }
}

// 128-wide GQA reduction with a lane-shuffled explicit partial list.
template <int kHeadDim, class Step>
__device__ __forceinline__ void reduce_partials_128(
        const Step &g, int tid, int head_start, int used, const int *indices,
        int parts, bool terminal, int target) {
    static_assert(kHeadDim == 128);
    // Fixed-order warp-shuffle LSE/O merge (1 thread per (h, d)).
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int h = warp >> 2;                 // 0..3
    const int d = ((warp & 3) << 5) + lane;  // 0..127
    const int lse_cols = g.attn_lse_intermediates.cols();
    const int base = (head_start + h) * lse_cols;

    const int slot = (lane < used) ? indices[lane] : 0;
    if (lane < used && unsigned(slot) >= unsigned(parts)) {
        asm volatile("trap;");
    }
    const float lse = (lane < used)
        ? g.attn_lse_intermediates.raw_ptr[base + slot]
        : -CUDART_INF_F;
    const float max_lse = warp_max(lse);
    float w = (lane < used) ? exp2f(lse - max_lse) : 0.0f;
    const float denom = fmaxf(warp_sum(w), 1e-12f);
    w /= denom;

    const float *out_base =
        g.attn_out_intermediates.raw_ptr + size_t(base) * kHeadDim + d;
    float acc = 0.0f;
    for (int i = 0; i < used; ++i) {
        const int p = __shfl_sync(0xffffffffu, slot, i);
        const float wp = __shfl_sync(0xffffffffu, w, i);
        acc = fmaf(wp, out_base[size_t(p) * kHeadDim], acc);
    }

    if (terminal) {
        g.attn_out.raw_ptr[(head_start + h) * kHeadDim + d] = __float2bfloat16_rn(acc);
    } else {
        g.attn_out_intermediates.raw_ptr[size_t(base + target) * kHeadDim + d] = acc;
        if ((warp & 3) == 0 && lane == 0) {
            g.attn_lse_intermediates.raw_ptr[base + target] = logf(denom);
        }
    }
}

}  // namespace qimeng_megakernel::hopper::attention
