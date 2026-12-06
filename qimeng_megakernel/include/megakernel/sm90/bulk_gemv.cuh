#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <megakernel/sm90/mbarrier.cuh>
#include <megakernel/common/tensor_view.cuh>

// ============================================================================
// bulk_gemv.cuh: Hopper `cp.async.bulk` (L2 evict-first) + `mbarrier`,
// cooperative SMEM RMSNorm, and FP32 GEMV helpers.
// ============================================================================

namespace qimeng_megakernel::hopper::gemv {

using qimeng_megakernel::hopper::bf16;

// SM90 PTX 8.x L2 evict-first cache policy descriptor: streams single-use
// model weights through L2 without evicting active KV caches, hidden states,
// or cross-SM barrier counters.
inline constexpr uint64_t kL2EvictFirst = 0x12F0000000000000ULL;

// Multi-stage bulk async SMEM tile loader using PTX 8.x `cp.async.bulk` and
// `MbarrierArray<Stages>`. Stored inside each op's dynamic SMEM `scratchpad`.
template <int StageBytes, int Stages = 2>
struct BulkTiles {
    static_assert(StageBytes > 0 && StageBytes % 16 == 0,
                  "StageBytes must be positive and 16-byte aligned");
    static_assert(Stages >= 2, "BulkTiles requires at least 2 stages");
    static constexpr int kStageElems = StageBytes / sizeof(bf16);

    megakernel::MbarrierArray<Stages> mbar;

    __device__ __forceinline__ static bf16 *stage_ptr(unsigned char *stages, int stage) {
        return reinterpret_cast<bf16 *>(stages) + size_t(stage) * kStageElems;
    }

    __device__ __forceinline__ void init() { mbar.init(1); }

    __device__ __forceinline__ void init_leader() {
        if (threadIdx.x == 0) {
            mbar.init_leader(1);
        }
    }

    __device__ __forceinline__ void inval() { mbar.inval(); }

    __device__ __forceinline__ void inval_leader() { mbar.inval_leader(); }

    __device__ __forceinline__ void copy(
            unsigned char *stages, int stage, int elem_offset,
            const bf16 *gmem_src, int elems) {
        const uint32_t dst = static_cast<uint32_t>(
            __cvta_generic_to_shared(stage_ptr(stages, stage) + elem_offset));
        const uint32_t bar = static_cast<uint32_t>(
            __cvta_generic_to_shared(mbar.ptr(stage)));
        asm volatile(
            "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
            " [%0], [%1], %2, [%3], %4;"
            :: "r"(dst), "l"(gmem_src), "r"(elems * 2), "r"(bar), "l"(kL2EvictFirst)
            : "memory");
    }

    __device__ __forceinline__ void expect(int stage, int total_elems) {
        mbar.expect_tx(stage, static_cast<uint32_t>(total_elems * 2));
    }

    __device__ __forceinline__ void load(
            unsigned char *stages, int stage, const bf16 *gmem_src, int elems) {
        if (threadIdx.x == 0) {
            copy(stages, stage, 0, gmem_src, elems);
            expect(stage, elems);
        }
    }

    __device__ __forceinline__ void wait(int stage, int phase) {
        mbar.wait(stage, phase);
    }
};

// Bulk copies using the unhinted instruction or an explicitly created L2 policy.
enum class BulkCache { Unhinted, CreateEvictFirst };

template <int StageBytes, BulkCache Cache>
struct BulkTilesWithCache : BulkTiles<StageBytes> {
    __device__ __forceinline__ void init_no_sync() {
        this->init_leader();
        __syncwarp();
    }

    __device__ __forceinline__ void inval_after_sync() {
        this->mbar.inval_after_sync();
        __syncthreads();
    }

    __device__ __forceinline__ void publish_and_inval(unsigned *ptr, int count) {
        __syncthreads();
        if (threadIdx.x == 0) {
            if (count > 0) {
                megakernel::publish_count_lane(ptr, count);
            }
            this->mbar.inval_leader();
        }
        __syncthreads();
    }

    __device__ __forceinline__ void copy(
            unsigned char *stages, int stage, int elem_offset,
            const bf16 *gmem_src, int elems) {
        const uint32_t dst = static_cast<uint32_t>(
            __cvta_generic_to_shared(this->stage_ptr(stages, stage) + elem_offset));
        const uint32_t bar = static_cast<uint32_t>(
            __cvta_generic_to_shared(this->mbar.ptr(stage)));
        if constexpr (Cache == BulkCache::Unhinted) {
            asm volatile(
                "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes"
                " [%0], [%1], %2, [%3];"
                :: "r"(dst), "l"(gmem_src), "r"(elems * 2), "r"(bar)
                : "memory");
        } else {
            uint64_t policy;
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(policy));
            asm volatile(
                "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint"
                " [%0], [%1], %2, [%3], %4;"
                :: "r"(dst), "l"(gmem_src), "r"(elems * 2), "r"(bar), "l"(policy)
                : "memory");
        }
    }

    __device__ __forceinline__ void load(
            unsigned char *stages, int stage, const bf16 *gmem_src, int elems) {
        if (threadIdx.x == 0) {
            copy(stages, stage, 0, gmem_src, elems);
            this->expect(stage, elems);
        }
    }

    // Load `rows` (<= 32) strided rows of `cols` bf16 elements in parallel
    // across warp 0 lanes into contiguous SMEM.
    __device__ __forceinline__ void load_strided_rows(
            unsigned char *stages, int stage, const bf16 *gmem_src,
            int rows, int cols, int row_stride) {
        if (threadIdx.x < 32) {
            if (threadIdx.x == 0) {
                this->expect(stage, rows * cols);
            }
            __syncwarp();
            if (threadIdx.x < rows) {
                copy(stages, stage, threadIdx.x * cols,
                     gmem_src + size_t(threadIdx.x) * row_stride, cols);
            }
        }
    }

};

template <int StageBytes>
using UnhintedBulkTiles = BulkTilesWithCache<StageBytes, BulkCache::Unhinted>;

// Cooperative 128-bit load of `K` BF16 elements from global memory into SMEM.
template <int K, int NumThreads>
__device__ __forceinline__ void load_vec_bf16_smem(
        bf16 *__restrict__ dst_smem, const bf16 *__restrict__ src_gmem) {
    static_assert(K > 0 && K % 8 == 0);
    constexpr int kVecs = K / 8;
    auto *dst4 = reinterpret_cast<uint4 *>(dst_smem);
    const auto *src4 = reinterpret_cast<const uint4 *>(src_gmem);
    for (int i = threadIdx.x; i < kVecs; i += NumThreads) {
        dst4[i] = src4[i];
    }
}

// Cooperative RMSNorm matching PyTorch BF16's two-step rounding:
//   y_i = bf16( bf16(x_i * rsqrt(mean(x^2) + eps)) * norm_weight_i )
// On entry, `act_smem` already holds preloaded `norm_weight[0..K-1]` (visible
// to the caller after `await_count` or `__syncthreads()`). On exit, `act_smem`
// holds the normalized BF16 activation vector, visible after `__syncthreads()`.
template <int K, int NumThreads>
__device__ __forceinline__ void rmsnorm_inplace_smem(
        bf16 *__restrict__ act_smem,
        const bf16 *__restrict__ hidden_gmem,
        float *__restrict__ warp_partials,
        float eps) {
    static_assert(K > 0 && K % 8 == 0);
    constexpr int kVecs = K / 8;
    constexpr int kWarps = NumThreads / 32;
    static_assert(kVecs <= NumThreads,
                  "rmsnorm_inplace_smem assumes one uint4 per thread (K/8 <= NumThreads)");

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    uint4 x4 = {0u, 0u, 0u, 0u};
    uint4 w4 = {0u, 0u, 0u, 0u};
    float sq = 0.0f;

    if (tid < kVecs) {
        x4 = reinterpret_cast<const uint4 *>(hidden_gmem)[tid];
        w4 = reinterpret_cast<const uint4 *>(act_smem)[tid];
        const auto *x2 = reinterpret_cast<const __nv_bfloat162 *>(&x4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __bfloat1622float2(x2[j]);
            sq = fmaf(xf.x, xf.x, sq);
            sq = fmaf(xf.y, xf.y, sq);
        }
    }

#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, d);
    }
    if (lane == 0) {
        warp_partials[warp] = sq;
    }
    __syncthreads();

    float total_sq = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        total_sq += warp_partials[w];
    }
    const float scale = rsqrtf(total_sq / float(K) + eps);

    if (tid < kVecs) {
        uint4 out4;
        const auto *x2 = reinterpret_cast<const __nv_bfloat162 *>(&x4);
        const auto *w2 = reinterpret_cast<const __nv_bfloat162 *>(&w4);
        auto *o2 = reinterpret_cast<__nv_bfloat162 *>(&out4);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __bfloat1622float2(x2[j]);
            const __nv_bfloat162 normed = __floats2bfloat162_rn(xf.x * scale, xf.y * scale);
            o2[j] = __hmul2(normed, w2[j]);
        }
        reinterpret_cast<uint4 *>(act_smem)[tid] = out4;
    }
    __syncthreads();
}

// Warp-wide FP32 FMA dot product of one SMEM weight row against SMEM BF16
// activation vector using conflict-free 128-bit LDS.128 loads.
// Valid FP32 result is returned in lane 0 of each warp.
template <int K>
__device__ __forceinline__ float dot_bf16_smem(
        const bf16 *__restrict__ act_smem,
        const bf16 *__restrict__ weight_row) {
    static_assert(K > 0 && K % (32 * 8) == 0,
                  "dot_bf16_smem<K> requires K divisible by 256 (32 lanes * 8 bf16)");
    constexpr int kChunks = K / (32 * 8);
    const int lane = threadIdx.x & 31;
    const auto *act_v = reinterpret_cast<const uint4 *>(act_smem);
    const auto *w_v = reinterpret_cast<const uint4 *>(weight_row);

    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
        const int idx = 32 * i + lane;
        const uint4 a4 = act_v[idx];
        const uint4 w4 = w_v[idx];
        const auto *a2 = reinterpret_cast<const __nv_bfloat162 *>(&a4);
        const auto *w2 = reinterpret_cast<const __nv_bfloat162 *>(&w4);
        float partial = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 af = __bfloat1622float2(a2[j]);
            const float2 wf = __bfloat1622float2(w2[j]);
            partial = fmaf(wf.x, af.x, partial);
            partial = fmaf(wf.y, af.y, partial);
        }
        sum += partial;
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, d);
    }
    return sum;
}

struct alignas(16) Vector8 {
    bf16 x[8];
};

// Cooperative CTA-wide RMSNorm into SMEM matching PyTorch's BF16 rounding:
//   y_i = bf16( bf16(x_i * rsqrt(mean(x^2) + eps)) * weight_i )
// Caller preloads `norm_w = reinterpret_cast<const uint2 *>(norm_weights)[tid]`
// before awaiting upstream barriers to hide weight latency at 2 regs/thread.
template <int K, int NumThreads>
__device__ __forceinline__ void rms_norm_to_smem(
        const bf16 *hidden, uint2 norm_w, float eps,
        bf16 *act_smem, float *warp_sq) {
    static_assert(K == NumThreads * 4, "rms_norm_to_smem requires 4 bf16 per thread");
    constexpr int kWarps = NumThreads / 32;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const uint2 raw = reinterpret_cast<const uint2 *>(hidden)[tid];
    const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(&raw);
    const float2 f0 = __bfloat1622float2(x2[0]);
    const float2 f1 = __bfloat1622float2(x2[1]);

    float sq = fmaf(f0.x, f0.x, f0.y * f0.y) + fmaf(f1.x, f1.x, f1.y * f1.y);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        sq += __shfl_down_sync(0xffffffffu, sq, d);
    }
    if (lane == 0) {
        warp_sq[warp] = sq;
    }
    __syncthreads();

    float total_sq = 0.0f;
#pragma unroll
    for (int w = 0; w < kWarps; ++w) {
        total_sq += warp_sq[w];
    }
    const float scale = rsqrtf(total_sq / float(K) + eps);

    const __nv_bfloat162 *nw2 = reinterpret_cast<const __nv_bfloat162 *>(&norm_w);
    __nv_bfloat162 out2[2];
    out2[0] = __hmul2(__floats2bfloat162_rn(f0.x * scale, f0.y * scale), nw2[0]);
    out2[1] = __hmul2(__floats2bfloat162_rn(f1.x * scale, f1.y * scale), nw2[1]);
    reinterpret_cast<uint2 *>(act_smem)[tid] = *reinterpret_cast<const uint2 *>(out2);
    __syncthreads();
}

// Per-lane partial FP32 dot product over K elements (caller performs warp
// reduction after accumulating across K-buckets). All warps reading the same
// SMEM activation vector hit SMEM broadcast with zero register pressure.
template <int K>
__device__ __forceinline__ float dot_stream_partial(
        const bf16 *act_ptr, const bf16 *weight_row) {
    static_assert(K > 0 && K % (32 * 8) == 0,
                  "dot_stream_partial<K> requires K divisible by 256");
    constexpr int kChunks = K / (32 * 8);
    const int lane = threadIdx.x & 31;
    const Vector8 *a_vec = reinterpret_cast<const Vector8 *>(act_ptr);
    const Vector8 *w_vec = reinterpret_cast<const Vector8 *>(weight_row);
    float sum = 0.0f;
#pragma unroll 2
    for (int i = 0; i < kChunks; ++i) {
        const Vector8 a = a_vec[32 * i + lane];
        const Vector8 w = w_vec[32 * i + lane];
        const __nv_bfloat162 *a2 = reinterpret_cast<const __nv_bfloat162 *>(a.x);
        const __nv_bfloat162 *w2 = reinterpret_cast<const __nv_bfloat162 *>(w.x);
        float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 af = __bfloat1622float2(a2[j]);
            const float2 wf = __bfloat1622float2(w2[j]);
            p0 = fmaf(wf.x, af.x, p0);
            p1 = fmaf(wf.y, af.y, p1);
        }
        sum += (p0 + p1);
    }
    return sum;
}

// Full warp-wide FP32 dot product over K elements (valid in lane 0).
template <int K>
__device__ __forceinline__ float dot_warp(
        const bf16 *act_ptr, const bf16 *weight_row) {
    float sum = dot_stream_partial<K>(act_ptr, weight_row);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, d);
    }
    return sum;
}

struct alignas(8) Vector4 {
    bf16 x[4];
};

template <int K, int NumThreads>
__device__ __forceinline__ void load_x_to_smem(bf16 *x_smem, const bf16 *gmem_src) {
    static_assert(K > 0 && K % 4 == 0 && K / 4 <= NumThreads,
                  "K must be divisible by 4 and fit in 1 Vector4 per thread");
    const int tid = threadIdx.x;
    if (tid < K / 4) {
        reinterpret_cast<Vector4 *>(x_smem)[tid] =
            reinterpret_cast<const Vector4 *>(gmem_src)[tid];
    }
    __syncthreads();
}

// Cooperative CTA-wide RMSNorm matching PyTorch BF16's two rounding steps:
//   y_i = bf16( bf16(x_i * rsqrt(mean(x^2) + eps)) * weight_i )
template <int K, int NumThreads>
__device__ __forceinline__ void normalize_x_to_smem(
        bf16 *x_smem, float *warp_partials,
        const bf16 *gmem_src, const bf16 *norm_weights, float eps) {
    static_assert(K == NumThreads * 4, "Cooperative RMSNorm requires four BF16 elements per thread");
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const Vector4 act_v = reinterpret_cast<const Vector4 *>(gmem_src)[tid];
    const Vector4 w_v = reinterpret_cast<const Vector4 *>(norm_weights)[tid];

    float act[4];
    float sq = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        act[j] = __bfloat162float(act_v.x[j]);
        sq = fmaf(act[j], act[j], sq);
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        sq += __shfl_xor_sync(0xffffffffu, sq, d);
    }
    if (lane == 0) {
        warp_partials[warp] = sq;
    }
    __syncthreads();

    float full_sum = 0.0f;
#pragma unroll
    for (int w = 0; w < NumThreads / 32; ++w) {
        full_sum += warp_partials[w];
    }
    const float scale = rsqrtf(full_sum / float(K) + eps);

    Vector4 out_v;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        out_v.x[j] = __hmul(__float2bfloat16_rn(act[j] * scale), w_v.x[j]);
    }
    reinterpret_cast<Vector4 *>(x_smem)[tid] = out_v;
    __syncthreads();
}

// Warp-wide FP32 FMA dot product of one SMEM weight row against SMEM x.
// Valid result is returned in lane 0 of each warp.
template <int K>
__device__ __forceinline__ float dot_smem(const bf16 *weight_row, const bf16 *x_smem) {
    static_assert(K > 0 && K % 128 == 0,
                  "dot_smem<K> requires K divisible by 128 (32 lanes * 4 bf16)");
    constexpr int kVec8Chunks = K / 256;
    constexpr bool kHasVec4Tail = (K % 256) == 128;

    const int lane = threadIdx.x & 31;
    const Vector8 *w8 = reinterpret_cast<const Vector8 *>(weight_row);
    const Vector8 *x8 = reinterpret_cast<const Vector8 *>(x_smem);

    float sum = 0.0f;
#pragma unroll 4
    for (int i = 0; i < kVec8Chunks; ++i) {
        const Vector8 w = w8[32 * i + lane];
        const Vector8 x = x8[32 * i + lane];
        const __nv_bfloat162 *w2 = reinterpret_cast<const __nv_bfloat162 *>(w.x);
        const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(x.x);
        float partial = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 wf = __bfloat1622float2(w2[j]);
            const float2 xf = __bfloat1622float2(x2[j]);
            partial = fmaf(wf.x, xf.x, partial);
            partial = fmaf(wf.y, xf.y, partial);
        }
        sum += partial;
    }
    if constexpr (kHasVec4Tail) {
        const Vector4 w = reinterpret_cast<const Vector4 *>(weight_row + kVec8Chunks * 256)[lane];
        const Vector4 x = reinterpret_cast<const Vector4 *>(x_smem + kVec8Chunks * 256)[lane];
        const __nv_bfloat162 *w2 = reinterpret_cast<const __nv_bfloat162 *>(w.x);
        const __nv_bfloat162 *x2 = reinterpret_cast<const __nv_bfloat162 *>(x.x);
        float partial = 0.0f;
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float2 wf = __bfloat1622float2(w2[j]);
            const float2 xf = __bfloat1622float2(x2[j]);
            partial = fmaf(wf.x, xf.x, partial);
            partial = fmaf(wf.y, xf.y, partial);
        }
        sum += partial;
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, d);
    }
    return sum;
}

// Register-resident input fragments reused across multiple weight rows.
template <int K> struct NormWeights {
    static_assert(K > 0 && K % (32 * 8) == 0);
    Vector8 v[K / 256];
    __device__ explicit NormWeights(const bf16 *data) {
#pragma unroll
        for (int i = 0; i < K / 256; ++i)
            v[i] = reinterpret_cast<const Vector8 *>(data)[32 * i + threadIdx.x % 32];
    }
};

template <int K> struct GemvInput {
    static_assert(K > 0 && K % (32 * 8) == 0);
    static constexpr int chunks = K / (32 * 8);
    float x[chunks][8];

    __device__ __forceinline__ void load(const bf16 *data) {
        const int lane = threadIdx.x % 32;
#pragma unroll
        for (int i = 0; i < chunks; ++i) {
            Vector8 v = reinterpret_cast<const Vector8 *>(data)[32 * i + lane];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                x[i][j] = float(v.x[j]);
        }
    }

    __device__ __forceinline__ void normalize(const bf16 *data, const NormWeights<K> &norm,
                                              float eps) {
        load(data);
        float squares = 0;
#pragma unroll
        for (int i = 0; i < chunks; ++i) {
            float partial = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                partial = fmaf(x[i][j], x[i][j], partial);
            squares += partial;
        }
#pragma unroll
        for (int d = 16; d; d >>= 1)
            squares += __shfl_xor_sync(~0u, squares, d);
        float scale = rsqrtf(squares / K + eps);
#pragma unroll
        for (int i = 0; i < chunks; ++i) {
            Vector8 v = norm.v[i];
#pragma unroll
            for (int j = 0; j < 8; ++j)
                x[i][j] = float(bf16(bf16(x[i][j] * scale) * v.x[j]));
        }
    }

    __device__ __forceinline__ float dot(const bf16 *weights) const {
        float sum = 0;
#pragma unroll
        for (int i = 0; i < chunks; ++i) {
            Vector8 w = reinterpret_cast<const Vector8 *>(weights)[32 * i + threadIdx.x % 32];
            float partial = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j)
                partial = fmaf(float(w.x[j]), x[i][j], partial);
            sum += partial;
        }
#pragma unroll
        for (int d = 16; d; d >>= 1)
            sum += __shfl_down_sync(~0u, sum, d);
        return sum;
    }
};

// Fixed tiles at the base of dynamic SMEM with warp-local barrier setup.
template <int SharedBytes>
struct FixedBulkTiles {
    static constexpr int kStageElems = SharedBytes / (2 * sizeof(bf16));

    alignas(8) uint64_t ready[2];

    __device__ static bf16 *tile(int stage) {
        extern __shared__ __align__(128) bf16 weights[];
        return weights + stage * kStageElems;
    }

    __device__ void init() {
        if (threadIdx.x == 0) {
#pragma unroll
            for (int i = 0; i < 2; ++i)
                megakernel::mbarrier_init(&ready[i], 1);
            megakernel::fence_proxy_async_shared_cta();
        }
    }

    // The caller has synchronized the CTA after the last wait on either stage.
    __device__ void inval() {
        if (threadIdx.x == 0) {
#pragma unroll
            for (int i = 0; i < 2; ++i)
                megakernel::mbarrier_inval(&ready[i]);
        }
    }

    __device__ void copy(int stage, int offset, const bf16 *w, int elems) {
        unsigned dest = __cvta_generic_to_shared(tile(stage) + offset);
        unsigned bar = __cvta_generic_to_shared(&ready[stage]);
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes "
                     "[%0], [%1], %2, [%3];" ::"r"(dest),
                     "l"(w), "r"(elems * 2), "r"(bar)
                     : "memory");
    }

    __device__ void expect(int stage, int elems) {
        megakernel::mbarrier_expect_tx(&ready[stage], uint32_t(elems * 2));
    }

    __device__ void wait(int stage, int phase) {
        megakernel::mbarrier_wait_nonuniform(&ready[stage], phase);
    }

    __device__ void load(int stage, const bf16 *w, int elems) {
        if (threadIdx.x == 0) {
            copy(stage, 0, w, elems);
            expect(stage, elems);
        }
    }
};

}  // namespace qimeng_megakernel::hopper::gemv
