#pragma once
#include "attention_state.cuh"

namespace qwen::attention {

constexpr int kMergeGroups = kWarps / kQueriesPerKV;
static_assert(kHeadDim == 32 * 4);
static_assert(kWarps % kQueriesPerKV == 0);

__device__ __forceinline__ void merge_partials(
        const DecodeStep &g, int first_head, int heads,
        int count, const int *indices, bool terminal, int target) {
    sm80_attn::reduce_partials_warp_float4<kHeadDim, kThreads, false>(
        first_head, heads, count, indices, g.attn_lse_intermediates.cols(),
        g.attn_lse_intermediates.raw_ptr, g.attn_lse_intermediates.raw_ptr,
        g.attn_out_intermediates.raw_ptr, g.attn_out_intermediates.raw_ptr,
        g.attn_out.raw_ptr, terminal, target);
}

// One lane owns a feature. Keep the eight-group summation order: at P=16
// combine partials i and i+8 with FMA before the separately rounded group sum.
template <int Parts>
__device__ __forceinline__ void merge_contiguous(const DecodeStep &g, int head) {
    static_assert(Parts == kMergeGroups || Parts == 2 * kMergeGroups);
    const int tid = threadIdx.x;
    if (tid >= kQueriesPerKV * kHeadDim)
        return;
    const int lane = tid % 32, h = tid / kHeadDim, feature = tid % kHeadDim;
    const int base = (head + h) * g.attn_lse_intermediates.cols();
    const float lse = lane < Parts ? g.attn_lse_intermediates.raw_ptr[base + lane] : -CUDART_INF_F;
    const float max_lse = warp_max(lse);
    float w = lane < Parts ? exp2f(lse - max_lse) : 0.0f;
    const float denom = sum32(w);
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

__device__ __forceinline__ void write_empty_partial(const DecodeStep &g, int head, int part) {
    sm80_attn::write_empty_partial<kHeadDim, kQueriesPerKV, kThreads>(
        g.attn_out_intermediates.raw_ptr, g.attn_lse_intermediates.raw_ptr,
        g.attn_lse_intermediates.cols(), head, part);
}

}  // namespace qwen::attention
