#pragma once

#include "attention_state.cuh"

// ============================================================================
// attention_reduction.cuh: Deterministic fixed-order LSE-weighted SplitKV
// reduction and empty-partial writer for Qwen1.5-MoE MHA decode.
// ============================================================================

namespace qwen_moe::attention {

static_assert(kHeadDim == 32 * 4, "One float4 per warp lane");

__device__ __forceinline__ void write_empty_partial(
        const DecodeStep &g, int head, int part) {
    const int slot = head * g.attn_lse_intermediates.cols() + part;
    for (int d = threadIdx.x; d < kHeadDim; d += kThreads) {
        g.attn_out_intermediates.raw_ptr[size_t(slot) * kHeadDim + d] = 0.0f;
    }
    if (threadIdx.x == 0) {
        g.attn_lse_intermediates.raw_ptr[slot] = -CUDART_INF_F;
    }
}

__device__ __forceinline__ void merge_partials(
        const DecodeStep &g, int head, int count, const int *indices,
        bool terminal, int target) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (warp != 0) {
        return;
    }

    qimeng_megakernel::hopper::attention::reduce_partials_float4<kHeadDim, true>(
        g, head, lane, count, indices, terminal, target);
}

}  // namespace qwen_moe::attention
