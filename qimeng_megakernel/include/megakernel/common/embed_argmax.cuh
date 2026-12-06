#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <megakernel/common/barrier.cuh>

// ============================================================================
// megakernel/common/embed_argmax.cuh: Shared fused embedding lookup,
// deterministic BF16-parity partial/final argmax, and cross-step sync helpers
// for single-launch multi-step greedy MegaKernels (SM80 & SM90, B=1..16).
// ============================================================================

namespace megakernel {

// Vectorized BF16 embedding row copy: dst[0..HiddenDim-1] = embed[tok_id, :].
template <int HiddenDim, int Threads>
__device__ __forceinline__ void embed_copy_row(
        __nv_bfloat16 *dst, const __nv_bfloat16 *embed_table, int64_t tok_id) {
    static_assert(HiddenDim % 8 == 0, "HiddenDim must be divisible by 8 bf16 (16B)");
    constexpr int kVecs = HiddenDim / 8;
    const uint4 *src_v = reinterpret_cast<const uint4 *>(embed_table + size_t(tok_id) * HiddenDim);
    uint4 *dst_v = reinterpret_cast<uint4 *>(dst);
    for (int i = threadIdx.x; i < kVecs; i += Threads) {
        dst_v[i] = src_v[i];
    }
}

// Deterministic argmax comparator matching PyTorch torch.argmax on BF16 logits:
// strictly higher BF16-rounded value wins; ties break by smaller token index.
__device__ __forceinline__ bool argmax_better(
        float val, int idx, float best_val, int best_idx) {
    return (val > best_val) || (val == best_val && idx < best_idx);
}

// Warp-level argmax reduction across 32 lanes (returns winner in lane 0).
__device__ __forceinline__ void warp_argmax_reduce(float &val, int &idx) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_val = __shfl_down_sync(0xffffffffu, val, offset);
        const int other_idx = __shfl_down_sync(0xffffffffu, idx, offset);
        if (argmax_better(other_val, other_idx, val, idx)) {
            val = other_val;
            idx = other_idx;
        }
    }
}

// CTA-level argmax reduction (Threads must be a multiple of 32, <= 1024).
// Writes CTA winner to (out_val, out_idx) from thread 0.
template <int Threads>
__device__ __forceinline__ void block_argmax_reduce(
        float val, int idx, float *smem_vals, int *smem_idxs,
        float *out_val, int *out_idx) {
    constexpr int kWarps = Threads / 32;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    warp_argmax_reduce(val, idx);
    if (lane == 0) {
        smem_vals[warp] = val;
        smem_idxs[warp] = idx;
    }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < kWarps) ? smem_vals[lane] : -INFINITY;
        int wi = (lane < kWarps) ? smem_idxs[lane] : 0x7fffffff;
        warp_argmax_reduce(wv, wi);
        if (lane == 0) {
            *out_val = wv;
            *out_idx = wi;
        }
    }
}

// Single-CTA final argmax reduction over `NumSMs` partial results for 1 row.
// Must be called by at least 1 warp (lane < 32); returns winner in lane 0.
template <int NumSMs>
__device__ __forceinline__ int final_argmax_reduce_row(
        const float *sm_vals, const int *sm_idxs, int stride_sm) {
    const int lane = threadIdx.x & 31;
    float best_val = -INFINITY;
    int best_idx = 0x7fffffff;
    for (int sm = lane; sm < NumSMs; sm += 32) {
        const float v = sm_vals[sm * stride_sm];
        const int i = sm_idxs[sm * stride_sm];
        if (argmax_better(v, i, best_val, best_idx)) {
            best_val = v;
            best_idx = i;
        }
    }
    warp_argmax_reduce(best_val, best_idx);
    return best_idx;
}

// Monotonic step-completion release store by CTA 0 thread 0.
__device__ __forceinline__ void publish_step_done(unsigned *step_counter, unsigned next_step) {
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("st.release.gpu.global.u32 [%0], %1;"
                     :: "l"(step_counter), "r"(next_step) : "memory");
    }
}

}  // namespace megakernel
