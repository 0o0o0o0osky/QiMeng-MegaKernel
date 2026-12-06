#pragma once

#include <megakernel/common/embed_argmax.cuh>

#include "include/barrier.cuh"
#include "include/gemv/bulk_gemv.cuh"

// ============================================================================
// rms_lmhead_gemv.cu: Terminal RMSNorm + LMHead bulk GEMV + parallel opposite
// Bar[2] parity bank clear.
// ============================================================================

namespace qwen25 {

template <class Config, class Step>
struct RmsLmHeadGemvOp {
    static constexpr int opcode = LmHead;
    static constexpr bool publishes_barrier = false;

    static constexpr int kStageBytes = kTile * kHidden * sizeof(bf16);
    static_assert(Config::NUM_WARPS == kTile, "1 warp per output row");

    struct alignas(128) scratchpad {
        alignas(128) unsigned char stages[2 * kStageBytes];
        alignas(16) bf16 act_smem[kHidden];
        alignas(16) float warp_sq[Config::NUM_WARPS];
        qimeng_megakernel::hopper::gemv::UnhintedBulkTiles<kStageBytes> buf;
    };

    static_assert(sizeof(scratchpad) <= size_t(Config::DYNAMIC_SHARED_MEMORY) - 1024,
                  "RmsLmHeadGemvOp scratchpad exceeds DYNAMIC_SHARED_MEMORY budget");

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
using qimeng_megakernel::hopper::gemv::UnhintedBulkTiles;
        using qimeng_megakernel::hopper::gemv::dot_warp;
        using qimeng_megakernel::hopper::gemv::rms_norm_to_smem;

        auto &sp = *reinterpret_cast<scratchpad *>(scratch);

        // Slot 1: Parse + bounds validation
        const int begin = ins[1];
        const int end = ins[2];
        if (begin < 0 || end < begin || end > kVocab / kTile) {
            asm volatile("trap;");
        }

        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int num_tiles = end - begin;
        const bf16 *weights = g.lm_head_weights.raw_ptr + size_t(begin) * kTile * kHidden;

        // Slot 2: Pre-wait norm + tile 0 prefetch, overlap opposite Bar[2] bank
        // clear with Layer 35 DownProj arrival + tile 0 bulk fetch.
        sp.buf.init();
        const uint2 norm_w =
            reinterpret_cast<const uint2 *>(g.lm_head_norm_weights.raw_ptr)[tid];
        if (num_tiles > 0) {
            sp.buf.load(sp.stages, 0, weights, kTile * kHidden);
        }
        if (g.Bar.batch() == 2) {
            megakernel::clear_next_barrier_bank(
                g.Bar.raw_ptr, g.Bar.stride(0), g.parity, Config::SM_COUNT);
        }
        megakernel::await_count(
            g.counter(kLayers - 1, BARRIER_ROW(DownProj), 0), kDownTotal);

        // Slot 3: Cooperative RMSNorm into SMEM
        rms_norm_to_smem<kHidden, Config::NUM_THREADS>(
            g.hidden_states.raw_ptr, norm_w, g.rms_norm_eps, sp.act_smem, sp.warp_sq);

        // Slot 4 & 5: Double-buffered bulk GEMV + direct BF16 logits store
        float best_val = -INFINITY;
        int best_idx = INT_MAX;
        for (int tile = 0; tile < num_tiles; ++tile) {
            const int stage = tile & 1;
            const int phase = (tile >> 1) & 1;
            if (tile + 1 < num_tiles) {
                sp.buf.load(sp.stages, (tile + 1) & 1,
                            weights + size_t(tile + 1) * kTile * kHidden,
                            kTile * kHidden);
            }
            sp.buf.wait(stage, phase);
            const bf16 *tile_w = UnhintedBulkTiles<kStageBytes>::stage_ptr(sp.stages, stage);
            const float val = dot_warp<kHidden>(sp.act_smem, tile_w + size_t(warp) * kHidden);
            if (lane == 0) {
                const int vocab_idx = (begin + tile) * kTile + warp;
                const bf16 rounded = __float2bfloat16_rn(val);
                if constexpr (Step::fused_greedy) {
                    const float bf_val = __bfloat162float(rounded);
                    if (megakernel::argmax_better(bf_val, vocab_idx, best_val, best_idx)) {
                        best_val = bf_val;
                        best_idx = vocab_idx;
                    }
                } else {
                    g.logits.raw_ptr[vocab_idx] = rounded;
                }
            }
            if (tile + 1 < num_tiles) {
                __syncthreads();
            }
        }

        // Slot 6: Invalidate CTA-local mbarriers
        sp.buf.inval();
        if constexpr (Step::fused_greedy) {
            float *warp_vals = reinterpret_cast<float *>(sp.stages);
            int *warp_idxs = reinterpret_cast<int *>(warp_vals + KernelConfig::NUM_WARPS);
            megakernel::block_argmax_reduce<KernelConfig::NUM_THREADS>(
                best_val, best_idx, warp_vals, warp_idxs,
                g.argmax_vals + blockIdx.x, g.argmax_idxs + blockIdx.x);
            megakernel::publish_count(g.counter(0, BARRIER_ROW(LmHead), BAR_LMHEAD_DONE), 1);
        }
        return 0;
    }
};

}  // namespace qwen25
