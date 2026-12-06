#pragma once

#include <megakernel/common/embed_argmax.cuh>

#include "include/gemv/bulk_gemv.cuh"
#include "instruction_list.cuh"

// ============================================================================
// rms_lmhead_gemv.cu: Hopper final RMSNorm + LMHead bulk GEMV for
// Llama-3.2-3B, with parallel opposite-bank Bar[2] clearing at op start.
// ============================================================================

namespace llama3b {

template <class Config, class Step>
struct RmsLmHeadOp {
    static constexpr int opcode = LmHead;
    static constexpr bool publishes_barrier = false;

    static constexpr int kStageBytes = kTile * kHidden * sizeof(bf16);  // 96 KiB

    struct alignas(128) scratchpad {
        alignas(128) unsigned char stages[2 * kStageBytes];
        alignas(16) bf16 act_bf16[kHidden];
        alignas(16) float rms_partials[Config::NUM_WARPS];
        qimeng_megakernel::hopper::gemv::UnhintedBulkTiles<kStageBytes> buf;
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
using qimeng_megakernel::hopper::gemv::UnhintedBulkTiles;
        using qimeng_megakernel::hopper::gemv::dot_bf16_smem;
        using qimeng_megakernel::hopper::gemv::load_vec_bf16_smem;
        using qimeng_megakernel::hopper::gemv::rmsnorm_inplace_smem;

        auto &sp = *reinterpret_cast<scratchpad *>(scratch);

        // Slot 1: Parse & bounds validation.
        // [opcode, start_output_block_idx, end_output_block_idx, ...]
        const int begin = ins[1];
        const int end = ins[2];
        if (begin < 0 || end < begin || end > kVocab / kTile) {
            asm volatile("trap;");
        }

        // Parallel-clear the opposite parity bank of Bar[2] for the next step.
        if (g.Bar.batch() == 2) {
            megakernel::clear_next_barrier_bank(
                g.Bar.raw_ptr, g.Bar.template stride<0>(), g.parity, kSMs);
        }

        const int num_tiles = end - begin;
        const bf16 *weights = g.lm_head_weights.raw_ptr + size_t(begin) * kTile * kHidden;

        // Slot 2: Pre-wait tile-0 weight & norm preload + final layer DownProj wait.
        sp.buf.init();
        if (num_tiles > 0) {
            sp.buf.load(sp.stages, 0, weights, kTile * kHidden);
        }
        load_vec_bf16_smem<kHidden, Config::NUM_THREADS>(
            sp.act_bf16, g.lm_head_norm_weights.raw_ptr);
        megakernel::await_count(
            g.counter(kLayers - 1, BARRIER_ROW(DownProj), 0), kDownProjBarrierCount);

        // Slot 3: Pre-Fusion (cooperative in-place RMSNorm in SMEM).
        rmsnorm_inplace_smem<kHidden, Config::NUM_THREADS>(
            sp.act_bf16, g.hidden_states.raw_ptr, sp.rms_partials, g.rms_norm_eps);

        // Slot 4 & 5: Double-buffered cp.async.bulk GEMV -> logits.
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;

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
            const float value = dot_bf16_smem<kHidden>(
                sp.act_bf16, tile_w + size_t(warp) * kHidden);
            if (lane == 0) {
                const int vocab_idx = (begin + tile) * kTile + warp;
                const bf16 rounded = __float2bfloat16_rn(value);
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

        // Slot 6: Mandatory mbarrier invalidation.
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

}  // namespace llama3b
