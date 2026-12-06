#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

namespace projection {

constexpr int MMA_M = 16;
constexpr int MMA_N = 8;
constexpr int MMA_K = 16;
constexpr int WARP_LANES = 32;
constexpr int LANES_PER_ROW = 4;  // PTX accumulator fragment layout.
constexpr int ROWS_PER_HALF = WARP_LANES / LANES_PER_ROW;
constexpr int ROW_HALVES = MMA_M / ROWS_PER_HALF;
constexpr int COLS_PER_LANE = MMA_N / LANES_PER_ROW;
constexpr int MAX_PROJECTIONS = 2;
#ifndef PROJECTION_K_LOOP_UNROLL
#define PROJECTION_K_LOOP_UNROLL 16
#endif
constexpr int K_LOOP_UNROLL = PROJECTION_K_LOOP_UNROLL;
static_assert(ROW_HALVES == 2 && COLS_PER_LANE == 2);

__device__ __forceinline__ void mma_m16n8k16(float4 &c, uint4 a, uint2 b) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w)
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}

// Stream the packed A fragment. The B fragment is reused across output tiles.
__device__ __forceinline__ uint4 load_weight_fragment(const uint4 *ptr) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(ptr));
    return v;
}

template <int Threads, int BATCH_CAPACITY>
struct projection_scratch {
    static constexpr int NUM_THREADS = Threads;
    static constexpr int NUM_WARPS = Threads / WARP_LANES;
    static constexpr int MAX_BATCH_TILES = BATCH_CAPACITY / MMA_N;
    static_assert(Threads % WARP_LANES == 0 && Threads >= MMA_M * BATCH_CAPACITY);
    static_assert(BATCH_CAPACITY % MMA_N == 0 && MAX_BATCH_TILES == 2);
    static_assert(NUM_WARPS >= MAX_PROJECTIONS * MAX_BATCH_TILES * ROW_HALVES);

    float4 partial[MAX_PROJECTIONS][MAX_BATCH_TILES][NUM_WARPS][WARP_LANES];
    float result[MAX_PROJECTIONS][BATCH_CAPACITY][MMA_M];
};

template <int K, int BatchTiles, bool Paired, int KUnroll = K_LOOP_UNROLL, class Scratch>
__device__ __forceinline__ void warp_project(
        const uint4 *weights, const uint4 *second_weights,
        const __nv_bfloat16 *input, Scratch &s) {
    constexpr int K_STEP = MMA_K * Scratch::NUM_WARPS;
    constexpr int PROJECTIONS = Paired ? 2 : 1;
    static_assert(K % K_STEP == 0 && BatchTiles >= 1 && BatchTiles <= Scratch::MAX_BATCH_TILES);
    const int tid = threadIdx.x;
    const int lane = tid % WARP_LANES;
    const int warp = tid / WARP_LANES;
    float4 acc[BatchTiles] = {};
    float4 other[BatchTiles] = {};
    const uint2 *act = reinterpret_cast<const uint2 *>(input) + tid;
#pragma unroll KUnroll
    for (int k = 0; k < K / K_STEP; ++k) {
        const int offset = k * Scratch::NUM_THREADS + tid;
        const uint4 a = load_weight_fragment(weights + offset);
        uint4 a2;
        if constexpr (Paired) a2 = load_weight_fragment(second_weights + offset);
#pragma unroll
        for (int n = 0; n < BatchTiles; ++n) {
            const uint2 b = act[n * (K / MMA_K * WARP_LANES) + k * Scratch::NUM_THREADS];
            mma_m16n8k16(acc[n], a, b);
            if constexpr (Paired) mma_m16n8k16(other[n], a2, b);
        }
    }
#pragma unroll
    for (int n = 0; n < BatchTiles; ++n) {
        s.partial[0][n][warp][lane] = acc[n];
        if constexpr (Paired) s.partial[1][n][warp][lane] = other[n];
    }
    __syncthreads();

    // Each reducing warp owns a projection, a batch tile and one output half.
    if (warp < PROJECTIONS * BatchTiles * ROW_HALVES) {
        const int p = warp / (BatchTiles * ROW_HALVES);
        const int n = (warp / ROW_HALVES) % BatchTiles;
        const int half = warp % ROW_HALVES;
        float v0 = 0.f, v1 = 0.f;
#pragma unroll
        for (int i = 0; i < Scratch::NUM_WARPS; ++i) {
            const float4 part = s.partial[p][n][i][lane];
            v0 += half ? part.z : part.x;
            v1 += half ? part.w : part.y;
        }
        const int row = lane / LANES_PER_ROW + half * ROWS_PER_HALF;
        const int batch = (lane % LANES_PER_ROW) * COLS_PER_LANE + n * MMA_N;
        s.result[p][batch][row] = v0;
        s.result[p][batch + 1][row] = v1;
    }
    __syncthreads();
}

template <int K, bool Paired, int BatchTiles, int KUnroll = K_LOOP_UNROLL, class Scratch, class Store>
__device__ __forceinline__ void project_tiles(
        int begin, int end, int stride, int batch_size,
        const __nv_bfloat16 *weights, const __nv_bfloat16 *second_weights,
        const __nv_bfloat16 *input, Scratch &s, Store store) {
    const int batch = threadIdx.x / MMA_M;
    const int local = threadIdx.x % MMA_M;
    for (int tile = begin; tile < end; tile += stride) {
        const long offset = long(tile) * MMA_M * K;
        const uint4 *w = reinterpret_cast<const uint4 *>(weights + offset);
        const uint4 *w2 = nullptr;
        if constexpr (Paired) w2 = reinterpret_cast<const uint4 *>(second_weights + offset);
        warp_project<K, BatchTiles, Paired, KUnroll>(w, w2, input, s);
        // MMA columns are independent. Padded columns [B, BatchTiles*MMA_N)
        // can hold any value because only logical columns reach the epilogue.
        if (batch < batch_size)
            store(batch, tile * MMA_M + local, local, s.result);
        // Next iteration writes s.partial[] before its own __syncthreads();
        // s.result[] is overwritten only after every lane crosses that barrier.
    }
}

template <int K, bool Paired, int KUnroll = K_LOOP_UNROLL, class Scratch, class Store>
__device__ __forceinline__ int run_projection_tiles(
        int begin, int end, int stride, int batch_size,
        const __nv_bfloat16 *weights, const __nv_bfloat16 *second_weights,
        const __nv_bfloat16 *input, Scratch &s, Store store) {
    if (batch_size <= MMA_N)
        project_tiles<K, Paired, 1, KUnroll>(begin, end, stride, batch_size, weights, second_weights,
                                             input, s, store);
    else
        project_tiles<K, Paired, 2, KUnroll>(begin, end, stride, batch_size, weights, second_weights,
                                             input, s, store);
    return (end - begin + stride - 1) / stride;
}

template <int K>
__device__ __forceinline__ int fragment_index(int batch, int k) {
    return ((batch / 8) * (K / 16) + k / 16) * 128 +
           ((batch % 8) * 4 + (k % 8) / 2) * 4 + (k % 16) / 8 * 2 + k % 2;
}

// Compute two-step BF16 RMSNorm on one row of `hidden_in` and pack into
// MMA-fragment layout at `packed_out` (with contiguous BF16 copy to `norm_out`).
template <int HiddenDim, int Threads>
__device__ __forceinline__ void rmsnorm_pack_row(
        const __nv_bfloat16 *hidden_in, const __nv_bfloat16 *weight,
        __nv_bfloat16 *norm_out, __nv_bfloat16 *packed_out,
        int row, bool active, float eps, float *scratch) {
    static_assert(Threads % 32 == 0 && HiddenDim % 8 == 0);
    constexpr int kWarps = Threads / 32;
    const int tid = threadIdx.x;

    auto reduce_rms = [&](float sum) {
#pragma unroll
        for (int i = 16; i; i >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, i);
        }
        if ((tid & 31) == 0) {
            scratch[tid >> 5] = sum;
        }
        __syncthreads();
        if (tid == 0) {
            float total = 0.0f;
#pragma unroll
            for (int i = 0; i < kWarps; ++i) {
                total += scratch[i];
            }
            scratch[0] = rsqrtf(total / float(HiddenDim) + eps);
        }
        __syncthreads();
    };

    auto store_packed = [&](const __nv_bfloat16 *y, int k_base, int count) {
#pragma unroll
        for (int i = 0; i < count; i += 2) {
            const int dest = fragment_index<HiddenDim>(row, k_base + i);
            *reinterpret_cast<unsigned *>(packed_out + dest) =
                *reinterpret_cast<const unsigned *>(y + i);
        }
    };

    if constexpr (HiddenDim == Threads * 8) {
        const int base = row * HiddenDim + tid * 8;
        const uint4 data = reinterpret_cast<const uint4 *>(hidden_in + base)[0];
        const uint4 gamma = reinterpret_cast<const uint4 *>(weight)[tid];
        const auto *x = reinterpret_cast<const __nv_bfloat16 *>(&data);
        const auto *w = reinterpret_cast<const __nv_bfloat16 *>(&gamma);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sum = fmaf(float(x[i]), float(x[i]), sum);
        }
        reduce_rms(sum);
        uint4 result;
        auto *y = reinterpret_cast<__nv_bfloat16 *>(&result);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __nv_bfloat16 n = __float2bfloat16_rn(float(x[i]) * scratch[0]);
            y[i] = __float2bfloat16_rn(active ? float(n) * float(w[i]) : 0.0f);
        }
        reinterpret_cast<uint4 *>(norm_out + base)[0] = result;
        store_packed(y, tid * 8, 8);
    } else if constexpr (HiddenDim == Threads * 4) {
        const int base = row * HiddenDim + tid * 4;
        const uint2 data = reinterpret_cast<const uint2 *>(hidden_in + base)[0];
        const uint2 gamma = reinterpret_cast<const uint2 *>(weight)[tid];
        const auto *x = reinterpret_cast<const __nv_bfloat16 *>(&data);
        const auto *w = reinterpret_cast<const __nv_bfloat16 *>(&gamma);
        float sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sum = fmaf(float(x[i]), float(x[i]), sum);
        }
        reduce_rms(sum);
        uint2 result;
        auto *y = reinterpret_cast<__nv_bfloat16 *>(&result);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __nv_bfloat16 n = __float2bfloat16_rn(float(x[i]) * scratch[0]);
            y[i] = __float2bfloat16_rn(active ? float(n) * float(w[i]) : 0.0f);
        }
        reinterpret_cast<uint2 *>(norm_out + base)[0] = result;
        store_packed(y, tid * 4, 4);
    } else {
        constexpr int kChunks = HiddenDim / 8;
        const auto *input = reinterpret_cast<const uint4 *>(hidden_in + row * HiddenDim);
        const auto *gamma = reinterpret_cast<const uint4 *>(weight);
        float sum = 0.0f;
#pragma unroll
        for (int chunk = tid; chunk < kChunks; chunk += Threads) {
            const uint4 data = input[chunk];
            const auto *x = reinterpret_cast<const __nv_bfloat16 *>(&data);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sum = fmaf(float(x[i]), float(x[i]), sum);
            }
        }
        reduce_rms(sum);
#pragma unroll
        for (int chunk = tid; chunk < kChunks; chunk += Threads) {
            const uint4 data = input[chunk];
            const uint4 scale = gamma[chunk];
            const auto *x = reinterpret_cast<const __nv_bfloat16 *>(&data);
            const auto *w = reinterpret_cast<const __nv_bfloat16 *>(&scale);
            uint4 result;
            auto *y = reinterpret_cast<__nv_bfloat16 *>(&result);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __nv_bfloat16 n = __float2bfloat16_rn(float(x[i]) * scratch[0]);
                y[i] = __float2bfloat16_rn(active ? float(n) * float(w[i]) : 0.0f);
            }
            reinterpret_cast<uint4 *>(norm_out + row * HiddenDim)[chunk] = result;
            store_packed(y, chunk * 8, 8);
        }
    }
}

}  // namespace projection
