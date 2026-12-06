#pragma once

#include <megakernel/common/embed_argmax.cuh>

#include "include/barrier.cuh"
#include "include/gemv/bulk_gemv.cuh"

// ============================================================================
// Opcode 7 — RMS_LMHead_GEMV (terminal op)
//   ins = [7, start_blk, end_blk, tile_M_gran(1), tile_N_gran(16)]
// ============================================================================

namespace qwen_moe {

template <class Config, class Step>
struct RmsLmHeadOp {
    static constexpr int opcode = LmHead;
    static constexpr bool publishes_barrier = false;

    static constexpr int kStageBytes = kTile * kHidden * int(sizeof(bf16));  // 64 KiB

    struct alignas(128) scratchpad {
        alignas(128) unsigned char stages[2 * kStageBytes];
        alignas(128) bf16 x_smem[kHidden];
        gemv::BulkTiles<kStageBytes> buf;
        alignas(16) float rms_partials[kWarps];
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        auto &sp = *reinterpret_cast<scratchpad *>(scratch);

        // Slot 1: Parse + bounds validation
        const int start_blk = ins[1];
        const int end_blk = ins[2];
        if (start_blk < 0 || end_blk < start_blk || end_blk > kVocabBlocks) {
            asm volatile("trap;");
        }

        // Parallel-clear the opposite parity barrier bank across all SMs.
        if (g.Bar.batch() == 2) {
            megakernel::clear_next_barrier_bank(
                g.Bar.raw_ptr, g.Bar.template stride<0>(), g.parity, Config::SM_COUNT);
        }

        const int num_tiles = end_blk - start_blk;
        const bf16 *weights = g.lm_head_weights.ptr(0, 0, start_blk * kTile, 0);

        // Slot 2: Dual-stage pre-wait prefetch + wait on final layer's MoE combine
        sp.buf.init_no_sync();
        if (num_tiles > 0) {
            sp.buf.load(sp.stages, 0, weights, kTile * kHidden);
        }
        if (num_tiles > 1) {
            sp.buf.load(sp.stages, 1, weights + size_t(kTile * kHidden), kTile * kHidden);
        }
        megakernel::await_count(counter(g, kLayers - 1, MoeCombine, 0), kHiddenBlocks);

        // Slot 3: Cooperative BF16 two-step RMSNorm into SMEM
        gemv::normalize_x_to_smem<kHidden, kThreads>(
            sp.x_smem, sp.rms_partials, g.hidden_states.raw_ptr,
            g.lm_head_norm_weights.raw_ptr, g.rms_norm_eps);

        // Slot 4 & 5: Double-buffered bulk GEMV -> BF16 logits
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;

        float best_val = -INFINITY;
        int best_idx = INT_MAX;
        for (int tile = 0; tile < num_tiles; ++tile) {
            const int stage = tile & 1;
            const int phase = (tile >> 1) & 1;

            sp.buf.wait(stage, phase);
            const bf16 *tile_w = gemv::BulkTiles<kStageBytes>::stage_ptr(sp.stages, stage);
            const float val = gemv::dot_smem<kHidden>(tile_w + size_t(warp) * kHidden, sp.x_smem);
            if (lane == 0) {
                const int row = (start_blk + tile) * kTile + warp;
                if (row < kVocab) {
                    const int vocab_idx = row;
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
            }
            if (tile + 2 < num_tiles) {
                __syncthreads();
                sp.buf.load(sp.stages, stage,
                            weights + size_t(tile + 2) * kTile * kHidden,
                            kTile * kHidden);
            }
        }

        // Slot 6: Terminal op publishes no barrier; invalidate CTA-local mbarriers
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

}  // namespace qwen_moe
