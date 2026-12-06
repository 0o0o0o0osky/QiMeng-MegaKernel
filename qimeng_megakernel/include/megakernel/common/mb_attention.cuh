#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <megakernel/common/tensor_view.cuh>
#include <megakernel/common/warp_projection.cuh>

// ============================================================================
// megakernel/common/mb_attention.cuh: Shared MMA multi-batch decode attention
// primitives (KV tile staging, ldmatrix, Q/K/V MMA online-softmax partials,
// and deterministic warp/CTA partial merging).
// ============================================================================

namespace megakernel::mb_attn {

using megakernel::bf16;

template <int Tokens, int HeadDim>
struct alignas(128) KvTile {
    bf16 data[Tokens][HeadDim];
};

template <int GqaRatio, int HeadDim>
struct AttnPartial {
    float value[GqaRatio][HeadDim];
    float maximum[GqaRatio];
    float denominator[GqaRatio];
};

template <bool BoundRegLifetime = false>
__device__ __forceinline__ int swizzle_col(int row, int chunk) {
    if constexpr (BoundRegLifetime) {
        asm volatile("mov.u32 %0, %0;" : "+r"(row));
    }
    return (chunk ^ (row & 7)) * 8;
}

__device__ __forceinline__ void ldmatrix_x4(uint4 &dst, const void *ptr) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(dst.x), "=r"(dst.y), "=r"(dst.z), "=r"(dst.w)
                 : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint4 &dst, const void *ptr) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(dst.x), "=r"(dst.y), "=r"(dst.z), "=r"(dst.w)
                 : "r"(addr));
}

template <bool Transpose>
__device__ __forceinline__ uint2 ldmatrix_x2(const void *ptr) {
    const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
    uint2 result;
    if constexpr (Transpose) {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                     : "=r"(result.x), "=r"(result.y) : "r"(addr));
    } else {
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(result.x), "=r"(result.y) : "r"(addr));
    }
    return result;
}

template <int HeadDim, int GqaRatio, int Tokens>
__device__ __forceinline__ void load_query(
        uint4 (&q)[HeadDim / 16], const bf16 *base) {
    const int lane = threadIdx.x & 31;
    if constexpr (Tokens == 8) {
        const int row = lane >> 2;
        const auto *pairs = reinterpret_cast<const unsigned *>(
            base + (row < GqaRatio ? row : 0) * HeadDim);
#pragma unroll
        for (int j = 0; j < HeadDim / 16; ++j) {
            const unsigned lo = pairs[j * 8 + (lane & 3)];
            const unsigned hi = pairs[j * 8 + (lane & 3) + 4];
            q[j] = make_uint4(lo, 0u, hi, 0u);
        }
    } else {
        const int row = (lane >> 2) % GqaRatio;
        const auto *pairs = reinterpret_cast<const unsigned *>(base + row * HeadDim);
#pragma unroll
        for (int j = 0; j < HeadDim / 16; ++j) {
            const unsigned lo = pairs[j * 8 + (lane & 3)];
            const unsigned hi = pairs[j * 8 + (lane & 3) + 4];
            q[j] = make_uint4(lo, lo, hi, hi);
        }
    }
}

template <int Tokens, int HeadDim, int KvHeadsPerRow, bool BoundSwizzle = false>
__device__ __forceinline__ void stage_kv(
        KvTile<Tokens, HeadDim> &k_tile, KvTile<Tokens, HeadDim> &v_tile,
        const bf16 *keys, const bf16 *values, int valid) {
    const int lane = threadIdx.x & 31;
    constexpr int kChunks = HeadDim / 8;
    constexpr int kRowsPerIter = 32 / kChunks;
    const int chunk = lane % kChunks;
    const int d = chunk * 8;
#pragma unroll
    for (int i = 0; i < Tokens; i += kRowsPerIter) {
        const int row = i + lane / kChunks;
        const int offset = (row < valid ? row : 0) * KvHeadsPerRow * HeadDim + d;
        const int bytes = row < valid ? 16 : 0;
        const int scol = swizzle_col<BoundSwizzle>(row, chunk);
        const auto kd = static_cast<unsigned>(
            __cvta_generic_to_shared(&k_tile.data[row][scol]));
        const auto vd = static_cast<unsigned>(
            __cvta_generic_to_shared(&v_tile.data[row][scol]));
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(kd), "l"(keys + offset), "r"(bytes) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                     :: "r"(vd), "l"(values + offset), "r"(bytes) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int Tokens, int HeadDim, int GqaRatio, int KvWarps,
          bool OverlapKAndVInRegs, bool ZeroAccZW, bool BoundSwizzle,
          class Scratchpad, class FetchFn>
__device__ __forceinline__ void warp_partial_mma(
        const bf16 *q_base, float attn_scale, int split, int parts, int length,
        Scratchpad &s, FetchFn &&fetch) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int col_pair = (lane & 3) * 2;

    const int tiles = 1 + (length - 1) / Tokens;
    const int begin = tiles * split / parts;
    const int end = tiles * (split + 1) / parts;
    uint4 q[HeadDim / 16];
    load_query<HeadDim, GqaRatio, Tokens>(q, q_base);
    float4 o[HeadDim / 8] = {};
    float maximum = -INFINITY;
    float denom = 0.0f;
    const float scale_log2 = 1.44269504089f * attn_scale;

    if (begin + warp < end) {
        fetch(begin + warp, warp);
    }

    if constexpr (Tokens == 8) {
        const int matrix_row = lane & 7;
        const int matrix_col = (lane >> 3) & 1;
        for (int tile = begin + warp; tile < end; tile += KvWarps) {
            const int valid = min(Tokens, length - tile * Tokens);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();
            float4 scores = {};
            uint2 v_frag[HeadDim / 16];
#pragma unroll
            for (int j = 0; j < HeadDim / 16; ++j) {
                const int col = swizzle_col<BoundSwizzle>(matrix_row, j * 2 + matrix_col);
                const uint2 keys = ldmatrix_x2<false>(&s.keys[warp].data[matrix_row][col]);
                v_frag[j] = ldmatrix_x2<true>(&s.values[warp].data[matrix_row][col]);
                projection::mma_m16n8k16(scores, q[j], keys);
            }
            if (tile + KvWarps < end) {
                __syncwarp();
                fetch(tile + KvWarps, warp);
            }
            const float s0 = col_pair < valid ? scores.x * scale_log2 : -INFINITY;
            const float s1 = col_pair + 1 < valid ? scores.y * scale_log2 : -INFINITY;
            float tile_max = fmaxf(s0, s1);
            tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 1));
            tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 2));
            const float prev = maximum;
            maximum = fmaxf(prev, tile_max);
            const float rescale = exp2f(prev - maximum);
            const float p0 = exp2f(s0 - maximum);
            const float p1 = exp2f(s1 - maximum);
            float tile_sum = p0 + p1;
            tile_sum += __shfl_xor_sync(0xffffffffu, tile_sum, 1);
            tile_sum += __shfl_xor_sync(0xffffffffu, tile_sum, 2);
            denom = fmaf(denom, rescale, tile_sum);
#pragma unroll
            for (int d = 0; d < HeadDim / 8; ++d) {
                o[d].x *= rescale;
                o[d].y *= rescale;
            }
            const __nv_bfloat162 p = __floats2bfloat162_rn(p0, p1);
            const uint4 prob = make_uint4(*reinterpret_cast<const unsigned *>(&p), 0u, 0u, 0u);
#pragma unroll
            for (int j = 0; j < HeadDim / 16; ++j) {
                projection::mma_m16n8k16(o[j * 2], prob, make_uint2(v_frag[j].x, 0u));
                projection::mma_m16n8k16(o[j * 2 + 1], prob, make_uint2(v_frag[j].y, 0u));
            }
        }
    } else {
        const int k_row = (lane >> 4) * 8 + (lane & 7);
        const int k_sub = (lane >> 3) & 1;
        const int v_row = ((lane >> 3) & 1) * 8 + (lane & 7);
        const int v_sub = lane >> 4;
        for (int tile = begin + warp; tile < end; tile += KvWarps) {
            const int valid = min(Tokens, length - tile * Tokens);
            asm volatile("cp.async.wait_group 0;" ::: "memory");
            __syncwarp();

            float4 scores[2] = {};
            if constexpr (OverlapKAndVInRegs) {
                uint4 k_frag[HeadDim / 16], v_frag[HeadDim / 16];
#pragma unroll
                for (int j = 0; j < HeadDim / 16; ++j) {
                    ldmatrix_x4(k_frag[j],
                        &s.keys[warp].data[k_row][swizzle_col<BoundSwizzle>(k_row, j * 2 + k_sub)]);
                    ldmatrix_x4_trans(v_frag[j],
                        &s.values[warp].data[v_row][swizzle_col<BoundSwizzle>(v_row, j * 2 + v_sub)]);
                }
                if (tile + KvWarps < end) {
                    __syncwarp();
                    fetch(tile + KvWarps, warp);
                }
#pragma unroll
                for (int j = 0; j < HeadDim / 16; ++j) {
                    projection::mma_m16n8k16(scores[0], q[j], make_uint2(k_frag[j].x, k_frag[j].y));
                    projection::mma_m16n8k16(scores[1], q[j], make_uint2(k_frag[j].z, k_frag[j].w));
                }
                float s00 = scores[0].x * scale_log2;
                float s01 = scores[0].y * scale_log2;
                float s10 = scores[1].x * scale_log2;
                float s11 = scores[1].y * scale_log2;
                if (valid < Tokens) {
                    if (col_pair >= valid) s00 = -INFINITY;
                    if (col_pair + 1 >= valid) s01 = -INFINITY;
                    if (8 + col_pair >= valid) s10 = -INFINITY;
                    if (8 + col_pair + 1 >= valid) s11 = -INFINITY;
                }
                float tile_max = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
                tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 1));
                tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 2));
                const float prev = maximum;
                maximum = fmaxf(prev, tile_max);
                const float rescale = exp2f(prev - maximum);
                const float p00 = exp2f(s00 - maximum);
                const float p01 = exp2f(s01 - maximum);
                const float p10 = exp2f(s10 - maximum);
                const float p11 = exp2f(s11 - maximum);
                float tile_sum = (p00 + p01) + (p10 + p11);
                tile_sum += __shfl_xor_sync(0xffffffffu, tile_sum, 1);
                tile_sum += __shfl_xor_sync(0xffffffffu, tile_sum, 2);
                denom = fmaf(denom, rescale, tile_sum);
#pragma unroll
                for (int d = 0; d < HeadDim / 8; ++d) {
                    o[d].x *= rescale;
                    o[d].y *= rescale;
                }
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(p00, p01);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(p10, p11);
                const uint4 prob = make_uint4(
                    *reinterpret_cast<const unsigned *>(&b0), 0u,
                    *reinterpret_cast<const unsigned *>(&b1), 0u);
#pragma unroll
                for (int j = 0; j < HeadDim / 16; ++j) {
                    projection::mma_m16n8k16(o[j * 2], prob, make_uint2(v_frag[j].x, v_frag[j].y));
                    projection::mma_m16n8k16(o[j * 2 + 1], prob, make_uint2(v_frag[j].z, v_frag[j].w));
                }
            } else {
#pragma unroll
                for (int j = 0; j < HeadDim / 16; ++j) {
                    uint4 k;
                    ldmatrix_x4(k,
                        &s.keys[warp].data[k_row][swizzle_col<BoundSwizzle>(k_row, j * 2 + k_sub)]);
                    projection::mma_m16n8k16(scores[0], q[j], make_uint2(k.x, k.y));
                    projection::mma_m16n8k16(scores[1], q[j], make_uint2(k.z, k.w));
                }
                float s00 = scores[0].x * scale_log2;
                float s01 = scores[0].y * scale_log2;
                float s10 = scores[1].x * scale_log2;
                float s11 = scores[1].y * scale_log2;
                if (valid < Tokens) {
                    if (col_pair >= valid) s00 = -INFINITY;
                    if (col_pair + 1 >= valid) s01 = -INFINITY;
                    if (8 + col_pair >= valid) s10 = -INFINITY;
                    if (8 + col_pair + 1 >= valid) s11 = -INFINITY;
                }
                float tile_max = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
                tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 1));
                tile_max = fmaxf(tile_max, __shfl_xor_sync(0xffffffffu, tile_max, 2));
                const float prev = maximum;
                maximum = fmaxf(prev, tile_max);
                const float rescale = exp2f(prev - maximum);
                const float p00 = exp2f(s00 - maximum);
                const float p01 = exp2f(s01 - maximum);
                const float p10 = exp2f(s10 - maximum);
                const float p11 = exp2f(s11 - maximum);
                float tile_sum = (p00 + p01) + (p10 + p11);
                tile_sum += __shfl_xor_sync(0xffffffffu, tile_sum, 1);
                tile_sum += __shfl_xor_sync(0xffffffffu, tile_sum, 2);
                denom = fmaf(denom, rescale, tile_sum);
#pragma unroll
                for (int d = 0; d < HeadDim / 8; ++d) {
                    o[d].x *= rescale;
                    o[d].y *= rescale;
                    if constexpr (ZeroAccZW) {
                        o[d].z = o[d].w = 0.0f;
                    }
                }
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(p00, p01);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(p10, p11);
                const uint4 prob = make_uint4(
                    *reinterpret_cast<const unsigned *>(&b0), 0u,
                    *reinterpret_cast<const unsigned *>(&b1), 0u);
#pragma unroll
                for (int j = 0; j < HeadDim / 16; ++j) {
                    uint4 v;
                    ldmatrix_x4_trans(v,
                        &s.values[warp].data[v_row][swizzle_col<BoundSwizzle>(v_row, j * 2 + v_sub)]);
                    projection::mma_m16n8k16(o[j * 2], prob, make_uint2(v.x, v.y));
                    projection::mma_m16n8k16(o[j * 2 + 1], prob, make_uint2(v.z, v.w));
                }
                if (tile + KvWarps < end) {
                    __syncwarp();
                    fetch(tile + KvWarps, warp);
                }
            }
        }
    }

    const int h = lane >> 2;
    if constexpr (GqaRatio == 8) {
        if ((lane & 3) == 0) {
            s.warps[warp].maximum[h] = maximum;
            s.warps[warp].denominator[h] = denom;
        }
#pragma unroll
        for (int d = 0; d < HeadDim / 8; ++d) {
            *reinterpret_cast<float2 *>(&s.warps[warp].value[h][d * 8 + col_pair]) =
                make_float2(o[d].x, o[d].y);
        }
    } else if (h < GqaRatio) {
        if ((lane & 3) == 0) {
            s.warps[warp].maximum[h] = maximum;
            s.warps[warp].denominator[h] = denom;
        }
#pragma unroll
        for (int d = 0; d < HeadDim / 8; ++d) {
            *reinterpret_cast<float2 *>(&s.warps[warp].value[h][d * 8 + col_pair]) =
                make_float2(o[d].x, o[d].y);
        }
    }
}

template <int GqaRatio, int Warps, int ActiveThreads, bool GuardGqa,
          class Partial, class Scratchpad, bool UseActiveMask = false>
__device__ __forceinline__ void merge_weights_subwarp(
        const Partial *src, int count, Scratchpad &s) {
    if (threadIdx.x < ActiveThreads) {
        const int h = threadIdx.x / Warps;
        const int part = threadIdx.x % Warps;
        const bool valid = GuardGqa ? (h < GqaRatio && part < count) : (part < count);
        const float local_max = valid ? src[part].maximum[h] : -INFINITY;
        const unsigned mask = ActiveThreads < 32 ? ((1u << ActiveThreads) - 1u) : 0xffffffffu;
        float maximum = local_max;
#pragma unroll
        for (int shift = Warps / 2; shift > 0; shift >>= 1) {
            maximum = fmaxf(maximum, __shfl_xor_sync(
                UseActiveMask ? __activemask() : mask, maximum, shift, Warps));
        }
        const float weight = (GuardGqa && !valid) ? 0.0f : exp2f(local_max - maximum);
        float sum = valid ? weight * src[part].denominator[h] : 0.0f;
#pragma unroll
        for (int shift = Warps / 2; shift > 0; shift >>= 1) {
            sum += __shfl_xor_sync(UseActiveMask ? __activemask() : mask, sum, shift, Warps);
        }
        if (!GuardGqa || h < GqaRatio) {
            s.weights[h][part] = weight;
            if (part == 0) {
                s.maximum[h] = maximum;
                s.denominator[h] = sum;
            }
        }
    }
    __syncthreads();
}

template <int MaxSplits, class Partial, class Scratchpad>
__device__ __forceinline__ void merge_weights_warps(
        const Partial *src, int count, Scratchpad &s) {
    static_assert(MaxSplits <= 64);
    const int h = threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const float first = lane < count ? src[lane].maximum[h] : -INFINITY;
    float maximum = first;
    float second;
    if constexpr (MaxSplits > 32) {
        second = lane + 32 < count ? src[lane + 32].maximum[h] : -INFINITY;
        maximum = fmaxf(first, second);
    }
#pragma unroll
    for (int shift = 16; shift > 0; shift >>= 1) {
        maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffffu, maximum, shift));
    }
    float sum = 0.0f;
    if (lane < count) {
        const float weight = exp2f(first - maximum);
        s.weights[h][lane] = weight;
        sum = weight * src[lane].denominator[h];
    }
    if constexpr (MaxSplits > 32) {
        if (lane + 32 < count) {
            const float weight = exp2f(second - maximum);
            s.weights[h][lane + 32] = weight;
            sum = fmaf(weight, src[lane + 32].denominator[h], sum);
        }
    }
#pragma unroll
    for (int shift = 16; shift > 0; shift >>= 1) {
        sum += __shfl_xor_sync(0xffffffffu, sum, shift);
    }
    if (lane == 0) {
        s.maximum[h] = maximum;
        s.denominator[h] = sum;
    }
    __syncthreads();
}

template <bool SkipIfSingle = false, class Partial, class Scratchpad>
__device__ __forceinline__ float merge_value(
        const Partial *src, int count, int h, int d, const Scratchpad &s) {
    if constexpr (SkipIfSingle) {
        if (count == 1) {
            return src[0].value[h][d];
        }
    }
    float sum = 0.0f;
    for (int part = 0; part < count; ++part) {
        sum = fmaf(s.weights[h][part], src[part].value[h][d], sum);
    }
    return sum;
}

}  // namespace megakernel::mb_attn
