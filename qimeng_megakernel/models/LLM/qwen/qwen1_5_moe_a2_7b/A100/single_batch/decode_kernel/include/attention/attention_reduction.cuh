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
    sm80_attn::write_empty_partial<kHeadDim, 1, kThreads>(
        g.attn_out_intermediates.raw_ptr, g.attn_lse_intermediates.raw_ptr,
        g.attn_lse_intermediates.cols(), head, part);
}

__device__ __forceinline__ void merge_partials(
        const DecodeStep &g, int head, int count, const int *indices,
        bool terminal, int target) {
    sm80_attn::reduce_partials_warp_float4<kHeadDim, kThreads, true>(
        head, 1, count, indices, g.attn_lse_intermediates.cols(),
        g.attn_lse_intermediates.raw_ptr, g.attn_lse_intermediates.raw_ptr,
        g.attn_out_intermediates.raw_ptr, g.attn_out_intermediates.raw_ptr,
        g.attn_out.raw_ptr, terminal, target);
}

}  // namespace qwen_moe::attention
