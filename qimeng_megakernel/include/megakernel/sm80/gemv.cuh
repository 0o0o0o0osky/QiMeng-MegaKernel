#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <megakernel/common/barrier.cuh>
#include <megakernel/common/tensor_view.cuh>

// ============================================================================
// sm80/gemv.cuh: Ampere (SM80) GEMV helpers.
//
// Compile-time loader selection on A100:
//   - QIMENG_SM80_GEMV_STREAMING=0: 2-stage SMEM ring via `cp.async.cg.shared.global`
//     (16B vectorized cooperative copy + commit_group / wait_group) + LDS.128 FMA.
//   - QIMENG_SM80_GEMV_STREAMING=1: Direct `ld.global.cs.v4.u32` cache-streaming
//     register-pipelined GEMV (zero weight SMEM ring; only activations in SMEM).
// ============================================================================

#ifndef QIMENG_SM80_GEMV_STREAMING
#define QIMENG_SM80_GEMV_STREAMING 0
#endif

namespace qimeng_megakernel::ampere::gemv {

using qimeng_megakernel::ampere::bf16;

struct alignas(16) Vector8 {
    bf16 x[8];
};

struct alignas(8) Vector4 {
    bf16 x[4];
};

// Multi-stage SM80 async SMEM tile loader using cooperative 16-byte
// `cp.async.cg.shared.global` + `commit_group` / `wait_group`.
template <int StageBytes, int Stages = 2, int NumThreads = 512>
struct CpAsyncTiles {
    static_assert(StageBytes > 0 && StageBytes % 16 == 0,
                  "StageBytes must be positive and 16-byte aligned");
    static_assert(Stages >= 2, "CpAsyncTiles requires at least 2 stages");
    static constexpr int kStageElems = StageBytes / sizeof(bf16);

    __device__ __forceinline__ static bf16 *stage_ptr(unsigned char *stages, int stage) {
        return reinterpret_cast<bf16 *>(stages) + size_t(stage) * kStageElems;
    }

    __device__ __forceinline__ static void load(
            unsigned char *stages, int stage, const bf16 *gmem_src, int elems) {
        const int vecs = elems >> 3;
        auto *dst4 = reinterpret_cast<uint4 *>(stage_ptr(stages, stage));
        const auto *src4 = reinterpret_cast<const uint4 *>(gmem_src);
        for (int i = threadIdx.x; i < vecs; i += NumThreads) {
            const uint32_t smem_addr =
                static_cast<uint32_t>(__cvta_generic_to_shared(dst4 + i));
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;"
                         :: "r"(smem_addr), "l"(src4 + i) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    __device__ __forceinline__ static void load_strided_rows(
            unsigned char *stages, int stage, const bf16 *gmem_src,
            int rows, int cols, int row_stride) {
        const int vecs_per_row = cols >> 3;
        const int total_vecs = rows * vecs_per_row;
        const int stride4 = row_stride >> 3;
        auto *dst4 = reinterpret_cast<uint4 *>(stage_ptr(stages, stage));
        const auto *src4 = reinterpret_cast<const uint4 *>(gmem_src);
        for (int i = threadIdx.x; i < total_vecs; i += NumThreads) {
            const int r = i / vecs_per_row;
            const int c = i % vecs_per_row;
            const uint32_t smem_addr =
                static_cast<uint32_t>(__cvta_generic_to_shared(dst4 + i));
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;"
                         :: "r"(smem_addr), "l"(src4 + size_t(r) * stride4 + c) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    template <int Pending>
    __device__ __forceinline__ static void wait_pending() {
        asm volatile("cp.async.wait_group %0;" :: "n"(Pending) : "memory");
        __syncthreads();
    }

    __device__ __forceinline__ static void wait_all() {
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
    }
};

// Cooperative 64-bit Vector4 load of `K` BF16 elements into SMEM + CTA barrier.
template <int K, int NumThreads = 512>
__device__ __forceinline__ void load_x_to_smem(
        bf16 *__restrict__ x_smem, const bf16 *__restrict__ gmem_src) {
    static_assert(K > 0 && K % 4 == 0 && K / 4 <= NumThreads,
                  "K must be divisible by 4 and fit in 1 Vector4 per thread");
    const int tid = threadIdx.x;
    if (tid < K / 4) {
        reinterpret_cast<Vector4 *>(x_smem)[tid] =
            reinterpret_cast<const Vector4 *>(gmem_src)[tid];
    }
    __syncthreads();
}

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
// On entry, `act_smem` already holds preloaded `norm_weight[0..K-1]`.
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
// activation vector using 2-way pipelined, conflict-free 128-bit LDS.128 loads.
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

    uint4 a_cur = act_v[lane];
    uint4 w_cur = w_v[lane];
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
        uint4 a_next;
        uint4 w_next;
        if (i + 1 < kChunks) {
            const int next_idx = 32 * (i + 1) + lane;
            a_next = act_v[next_idx];
            w_next = w_v[next_idx];
        }
        const auto *a2 = reinterpret_cast<const __nv_bfloat162 *>(&a_cur);
        const auto *w2 = reinterpret_cast<const __nv_bfloat162 *>(&w_cur);
        float partial = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 af = __bfloat1622float2(a2[j]);
            const float2 wf = __bfloat1622float2(w2[j]);
            partial = fmaf(wf.x, af.x, partial);
            partial = fmaf(wf.y, af.y, partial);
        }
        sum += partial;
        a_cur = a_next;
        w_cur = w_next;
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, d);
    }
    return sum;
}

// Direct cache-streaming 128-bit global load helper (`ld.global.cs.v4.u32`).
__device__ __forceinline__ uint4 ld_global_cs_v4(const uint4 *ptr) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(ptr));
    return v;
}

// Warp-wide FP32 FMA dot product streaming one global BF16 weight row via
// `ld.global.cs.v4.u32` (with 2-way register prefetch) against SMEM BF16
// activation vector. Matches `dot_bf16_smem<K>` accumulation order bit-for-bit.
template <int K>
__device__ __forceinline__ float dot_bf16_gmem_cs(
        const bf16 *__restrict__ act_smem,
        const bf16 *__restrict__ weight_row_gmem) {
    static_assert(K > 0 && K % (32 * 8) == 0,
                  "dot_bf16_gmem_cs<K> requires K divisible by 256 (32 lanes * 8 bf16)");
    constexpr int kChunks = K / (32 * 8);
    const int lane = threadIdx.x & 31;
    const auto *act_v = reinterpret_cast<const uint4 *>(act_smem);
    const auto *w_v = reinterpret_cast<const uint4 *>(weight_row_gmem);

    uint4 w_cur = ld_global_cs_v4(w_v + lane);
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < kChunks; ++i) {
        uint4 w_next;
        if (i + 1 < kChunks) {
            w_next = ld_global_cs_v4(w_v + 32 * (i + 1) + lane);
        }
        const uint4 a4 = act_v[32 * i + lane];
        const auto *a2 = reinterpret_cast<const __nv_bfloat162 *>(&a4);
        const auto *w2 = reinterpret_cast<const __nv_bfloat162 *>(&w_cur);
        float partial = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 af = __bfloat1622float2(a2[j]);
            const float2 wf = __bfloat1622float2(w2[j]);
            partial = fmaf(wf.x, af.x, partial);
            partial = fmaf(wf.y, af.y, partial);
        }
        sum += partial;
        w_cur = w_next;
    }
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, d);
    }
    return sum;
}

// Cooperative CTA-wide RMSNorm with preloaded `norm_w` into SMEM (`K == NumThreads * 4`).
template <int K, int NumThreads>
__device__ __forceinline__ void rms_norm_to_smem(
        const bf16 *__restrict__ hidden, uint2 norm_w, float eps,
        bf16 *__restrict__ act_smem, float *__restrict__ warp_sq) {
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

// Cooperative CTA-wide two-step BF16 RMSNorm directly from GMEM pointers.
template <int K, int NumThreads = 512>
__device__ __forceinline__ void normalize_x_to_smem(
        bf16 *__restrict__ x_smem, float *__restrict__ warp_partials,
        const bf16 *__restrict__ gmem_src, const bf16 *__restrict__ norm_weights,
        float eps) {
    static_assert(K == NumThreads * 4, "normalize_x_to_smem requires 4 bf16 per thread");
    constexpr int kWarps = NumThreads / 32;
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
    for (int w = 0; w < kWarps; ++w) {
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

// Per-lane partial FP32 dot product (`#pragma unroll 1` to minimize register pressure).
template <int K>
__device__ __forceinline__ float dot_stream_partial(
        const bf16 *__restrict__ act_ptr, const bf16 *__restrict__ weight_row) {
    static_assert(K > 0 && K % (32 * 8) == 0,
                  "dot_stream_partial<K> requires K divisible by 256");
    constexpr int kChunks = K / (32 * 8);
    const int lane = threadIdx.x & 31;
    const Vector8 *a_vec = reinterpret_cast<const Vector8 *>(act_ptr);
    const Vector8 *w_vec = reinterpret_cast<const Vector8 *>(weight_row);
    float sum = 0.0f;
#pragma unroll 1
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

template <int K>
__device__ __forceinline__ float dot_warp(
        const bf16 *__restrict__ act_ptr, const bf16 *__restrict__ weight_row) {
    float sum = dot_stream_partial<K>(act_ptr, weight_row);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, d);
    }
    return sum;
}

// Warp-wide FP32 dot product supporting K divisible by 128 (with Vector4 tail).
template <int K>
__device__ __forceinline__ float dot_bf16_smem_compact(
        const bf16 *__restrict__ act_smem, const bf16 *__restrict__ weight_row) {
    static_assert(K > 0 && K % 128 == 0,
                  "dot_bf16_smem_compact<K> requires K divisible by 128");
    constexpr int kVec8Chunks = K / 256;
    constexpr bool kHasVec4Tail = (K % 256) == 128;

    const int lane = threadIdx.x & 31;
    const Vector8 *w8 = reinterpret_cast<const Vector8 *>(weight_row);
    const Vector8 *x8 = reinterpret_cast<const Vector8 *>(act_smem);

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
        const Vector4 x = reinterpret_cast<const Vector4 *>(act_smem + kVec8Chunks * 256)[lane];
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

}  // namespace qimeng_megakernel::ampere::gemv
