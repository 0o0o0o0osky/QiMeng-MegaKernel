#include <megakernel/common/embed_argmax.cuh>

#include "include/gemv/bulk_gemv.cuh"

namespace qwen {
template <bool FusedGreedy>
__device__ __forceinline__ void rms_lmhead_gemv(const DecodeStep &g, const int *ins) {
    if (ins[1] < 0 || ins[2] < ins[1] || ins[2] > kVocab / kTile)
        asm volatile("trap;");
    if (g.Bar.batch() == 2) {
        // Contiguous, disjoint slices. The next grid observes all stores by
        // stream order, including CTAs that finish after CTA 0 advances state.
        megakernel::clear_next_barrier_bank(g.Bar.raw_ptr, g.Bar.stride<0>(), g.parity, kSMs);
    }
    const NormWeights<kHidden> norm(g.lm_head_norm_weights.raw_ptr);
    __shared__ BulkTiles buf;
    constexpr int rows = 32;
    int start = ins[1] * kTile, stop = ins[2] * kTile;
    buf.init();
    auto load_tile = [&](int tile) {
        int base = start + tile * rows;
        buf.load(tile % 2, g.lm_head_weights.raw_ptr + size_t(base) * kHidden,
                 min(rows, stop - base) * kHidden);
    };
    if (start < stop)
        load_tile(0);
    await_count(counter(g, kLayers - 1, DownProj, 0), kDownTotal);
    GemvInput<kHidden> x;
    x.normalize(g.hidden_states.raw_ptr, norm, g.rms_norm_eps);
    float best_val = -INFINITY;
    int best_idx = INT_MAX;
    for (int tile = 0, base = start; base < stop; ++tile, base += rows) {
        if (base + rows < stop)
            load_tile(tile + 1);
        buf.wait(tile % 2, tile / 2 % 2);
        for (int j = threadIdx.x / 32; j < min(rows, stop - base); j += kWarps) {
            float value = x.dot(buf.tile(tile % 2) + j * kHidden);
            if (threadIdx.x % 32 == 0) {
                const int vocab_idx = base + j;
                const bf16 rounded = __float2bfloat16_rn(value);
                if constexpr (FusedGreedy) {
                    const float bf_val = __bfloat162float(rounded);
                    if (megakernel::argmax_better(bf_val, vocab_idx, best_val, best_idx)) {
                        best_val = bf_val;
                        best_idx = vocab_idx;
                    }
                } else {
                    g.logits.raw_ptr[vocab_idx] = rounded;
                }
            }
        }
        __syncthreads();
    }
    // Empty ranges also reached the CTA barrier before the compute loop.
    buf.inval();
    if constexpr (FusedGreedy) {
        float *warp_vals = reinterpret_cast<float *>(BulkTiles::tile(0));
        int *warp_idxs = reinterpret_cast<int *>(warp_vals + KernelConfig::NUM_WARPS);
        megakernel::block_argmax_reduce<KernelConfig::NUM_THREADS>(
            best_val, best_idx, warp_vals, warp_idxs,
            g.argmax_vals + blockIdx.x, g.argmax_idxs + blockIdx.x);
        megakernel::publish_count(counter(g, 0, LmHead, BAR_LMHEAD_DONE), 1);
    }
}
} // namespace qwen
