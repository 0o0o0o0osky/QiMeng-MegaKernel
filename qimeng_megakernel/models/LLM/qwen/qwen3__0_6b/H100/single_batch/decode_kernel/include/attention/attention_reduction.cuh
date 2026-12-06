#pragma once
#include "attention_state.cuh"

namespace qwen::attention {

constexpr int kMergeGroups = kWarps / kQueriesPerKV;
static_assert(kHeadDim == 32 * 4); // One float4 per warp lane.
static_assert(kWarps % kQueriesPerKV == 0 && kAttnIntermediateCols >= 32);

// Opcode 3 selects and reduces an explicit list of partials for each head.
__device__ __forceinline__ void merge_partials(const DecodeStep &g, int first_head, int heads,
                                               int count, const int *indices, bool terminal,
                                               int target) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    for (int local = warp; local < heads; local += kThreads / 32) {
        qimeng_megakernel::hopper::attention::reduce_partials_float4<kHeadDim, false>(
            g, first_head + local, lane, count, indices, terminal, target);
    }
}

template <int Parts>
__device__ __forceinline__ void merge_contiguous(const DecodeStep &g, int head) {
    qimeng_megakernel::hopper::attention::merge_contiguous<
        Parts, kMergeGroups, kQueriesPerKV, kHeadDim, kAttnIntermediateCols>(g, head);
}

__device__ __forceinline__ void write_empty_partial(const DecodeStep &g, int head, int part) {
    // Padding partials have no query or cache dependency. Publish their
    // additive identities while the nonempty CTAs are preparing Q/K.
    for (int i = threadIdx.x; i < kQueriesPerKV * kHeadDim; i += kThreads) {
        const int h = i / kHeadDim, feature = i % kHeadDim;
        const int slot = (head + h) * g.attn_lse_intermediates.cols() + part;
        g.attn_out_intermediates.raw_ptr[slot * kHeadDim + feature] = 0.f;
        if (feature == 0)
            g.attn_lse_intermediates.raw_ptr[slot] = -CUDART_INF_F;
    }
}

} // namespace qwen::attention
