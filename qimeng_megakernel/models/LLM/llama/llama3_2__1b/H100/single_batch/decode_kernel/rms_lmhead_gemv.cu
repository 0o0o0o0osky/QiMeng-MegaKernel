#pragma once

#include <megakernel/common/embed_argmax.cuh>

#include "include/gemv/bulk_gemv.cuh"
#include "instruction_list.cuh"

// ============================================================================
// rms_lmhead_gemv.cu: Hopper final RMSNorm + 3-stage LMHead bulk
// GEMV for Llama-3.2-1B, with parallel opposite-bank Bar[2] clearing at start.
// ============================================================================

namespace llama1b {

template <class Config, class Step>
struct RmsLmHeadOp {
    static constexpr int opcode = LmHead;
    static constexpr bool publishes_barrier = false;

    static constexpr int kStages = 3;
    static constexpr int kStageBytes = kTile * kHidden * sizeof(bf16);  // 64 KiB

    struct alignas(128) scratchpad {
        alignas(128) unsigned char stages[kStages * kStageBytes];
        alignas(16) bf16 act_bf16[kHidden];
        alignas(16) float rms_partials[Config::NUM_WARPS];
        alignas(16) int argmax_idxs[Config::NUM_WARPS];
        qimeng_megakernel::hopper::gemv::BulkTiles<kStageBytes, kStages> buf;
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using qimeng_megakernel::hopper::gemv::BulkTiles;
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
        if (g.args.Bar.batch() == 2) {
            megakernel::clear_next_barrier_bank(
                g.args.Bar.raw_ptr, g.args.Bar.template stride<0>(), g.parity, kSMs);
        }

        const int num_tiles = end - begin;
        const bf16 *weights = g.args.lm_head_weights.raw_ptr + size_t(begin) * kTile * kHidden;

        // Slot 2: Pre-wait tiles 0 & 1 weight + norm preload + final layer DownProj wait.
        sp.buf.init_leader();
        if (num_tiles > 0) {
            sp.buf.load(sp.stages, 0, weights, kTile * kHidden);
        }
        if (num_tiles > 1) {
            sp.buf.load(sp.stages, 1, weights + size_t(1) * kTile * kHidden,
                        kTile * kHidden);
        }
        load_vec_bf16_smem<kHidden, Config::NUM_THREADS>(
            sp.act_bf16, g.args.lm_head_norm_weights.raw_ptr);
        megakernel::await_count(
            g.counter(kLayers - 1, BARRIER_ROW(DownProj), 0), kDownProjBarrierCount);

        // Slot 3: Pre-Fusion (cooperative in-place RMSNorm in SMEM).
        rmsnorm_inplace_smem<kHidden, Config::NUM_THREADS>(
            sp.act_bf16, g.args.hidden_states.raw_ptr, sp.rms_partials, g.args.rms_norm_eps);

        // Slot 4 & 5: Zero-division 3-stage cp.async.bulk GEMV -> logits.
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        float best_val = -INFINITY;
        int best_idx = 0x7fffffff;

        int st = 0;
        int ph = 0;
        int pf_st = 2;

        for (int tile = 0; tile < num_tiles; ++tile) {
            if (tile + 2 < num_tiles) {
                sp.buf.load(sp.stages, pf_st,
                            weights + size_t(tile + 2) * kTile * kHidden,
                            kTile * kHidden);
                if (++pf_st == kStages) {
                    pf_st = 0;
                }
            }

            sp.buf.wait(st, ph);
            const bf16 *tile_w = BulkTiles<kStageBytes, kStages>::stage_ptr(
                sp.stages, st);
            const float value = dot_bf16_smem<kHidden>(
                sp.act_bf16, tile_w + size_t(warp) * kHidden);
            if (lane == 0) {
                const int idx = (begin + tile) * kTile + warp;
                const bf16 rounded = __float2bfloat16_rn(value);
                if (g.args.greedy.num_steps == 0) {
                    g.args.logits.raw_ptr[idx] = rounded;
                } else if (megakernel::argmax_better(__bfloat162float(rounded), idx,
                                                    best_val, best_idx)) {
                    best_val = __bfloat162float(rounded);
                    best_idx = idx;
                }
            }
            if (++st == kStages) {
                st = 0;
                ph ^= 1;
            }
            if (tile + 1 < num_tiles) {
                __syncthreads();
            }
        }

        // Slot 6: Mandatory mbarrier invalidation on all exit paths.
        if (g.args.greedy.num_steps == 0) {
            sp.buf.inval();
        } else {
            megakernel::block_argmax_reduce<Config::NUM_THREADS>(
                best_val, best_idx, sp.rms_partials, sp.argmax_idxs,
                g.args.greedy.argmax_vals + blockIdx.x, g.args.greedy.argmax_idxs + blockIdx.x);
            // The reduction's CTA barrier also orders the opposite-bank clear.
            if (threadIdx.x == 0) {
                sp.buf.inval_leader();
                megakernel::publish_count_lane(g.counter(kLayers - 1, BARRIER_ROW(LmHead)), 1);
            }
        }
        return 0;
    }
};

}  // namespace llama1b
