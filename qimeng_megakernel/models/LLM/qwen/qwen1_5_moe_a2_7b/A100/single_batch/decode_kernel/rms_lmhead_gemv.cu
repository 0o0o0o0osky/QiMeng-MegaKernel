#pragma once

#include <megakernel/common/embed_argmax.cuh>

#include "include/barrier.cuh"
#include "include/gemv/sm80_gemv.cuh"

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
        alignas(16) float rms_partials[kWarps];
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using Loader = gemv::CpAsyncTiles<kStageBytes, 2, Config::NUM_THREADS>;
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
        if (num_tiles > 0) {
            Loader::load(sp.stages, 0, weights, kTile * kHidden);
        }
        if (num_tiles > 1) {
            Loader::load(sp.stages, 1, weights + size_t(kTile * kHidden), kTile * kHidden);
        }
        megakernel::await_count(counter(g, kLayers - 1, MoeCombine, 0), kHiddenBlocks);

        // Slot 3: Cooperative BF16 two-step RMSNorm into SMEM
        gemv::normalize_x_to_smem<kHidden>(
            sp.x_smem, sp.rms_partials, g.hidden_states.raw_ptr,
            g.lm_head_norm_weights.raw_ptr, g.rms_norm_eps);

        // Slot 4 & 5: Double-buffered cp.async GEMV -> BF16 logits
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;

        float best_val = -INFINITY;
        int best_idx = 0x7fffffff;
        for (int tile = 0; tile < num_tiles; ++tile) {
            const int stage = tile & 1;

            if (tile + 1 < num_tiles) {
                Loader::template wait_pending<1>();
            } else {
                Loader::wait_all();
            }
            const bf16 *tile_w = Loader::stage_ptr(sp.stages, stage);
            const float val = gemv::dot_smem<kHidden>(tile_w + size_t(warp) * kHidden, sp.x_smem);
            if (lane == 0) {
                const int token = (start_blk + tile) * kTile + warp;
                if (token < kVocab) {
                    const bf16 logit = __float2bfloat16_rn(val);
                    if constexpr (Step::fused_greedy) {
                        const float rounded = __bfloat162float(logit);
                        if (megakernel::argmax_better(rounded, token, best_val, best_idx)) {
                            best_val = rounded;
                            best_idx = token;
                        }
                    } else {
                        g.logits.raw_ptr[token] = logit;
                    }
                }
            }
            if (tile + 2 < num_tiles) {
                __syncthreads();
                Loader::load(sp.stages, stage,
                             weights + size_t(tile + 2) * kTile * kHidden,
                             kTile * kHidden);
            }
        }
        if constexpr (Step::fused_greedy) {
            __syncthreads();
            auto *vals = reinterpret_cast<float *>(scratch);
            auto *idxs = reinterpret_cast<int *>(vals + Config::NUM_WARPS);
            megakernel::block_argmax_reduce<Config::NUM_THREADS>(
                best_val, best_idx, vals, idxs,
                g.argmax_vals + blockIdx.x, g.argmax_idxs + blockIdx.x);
        }
        return 0;
    }
};

}  // namespace qwen_moe
