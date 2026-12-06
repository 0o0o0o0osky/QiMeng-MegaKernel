#pragma once

#include <megakernel/common/embed_argmax.cuh>

#include "include/gemv/sm80_gemv.cuh"
#include "instruction_list.cuh"

// ============================================================================
// rms_lmhead_gemv.cu: Ampere final RMSNorm + LMHead GEMV for
// Llama-3.2-1B, with parallel opposite-bank Bar[2] clearing at start.
// ============================================================================

namespace llama1b {

template <class Config, class Step>
struct RmsLmHeadOp {
    static constexpr int opcode = LmHead;
    static constexpr bool publishes_barrier = false;

    static constexpr int kStages = 2;
    static constexpr int kStageBytes = kTile * kHidden * sizeof(bf16);  // 64 KiB

    struct alignas(128) scratchpad {
#if !QIMENG_SM80_GEMV_STREAMING
        alignas(128) unsigned char stages[kStages * kStageBytes];
#endif
        alignas(16) bf16 act_bf16[kHidden];
        alignas(16) float rms_partials[Config::NUM_WARPS];
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using qimeng_megakernel::ampere::gemv::load_vec_bf16_smem;
        using qimeng_megakernel::ampere::gemv::rmsnorm_inplace_smem;
#if !QIMENG_SM80_GEMV_STREAMING
        using Loader = qimeng_megakernel::ampere::gemv::CpAsyncTiles<kStageBytes, kStages, Config::NUM_THREADS>;
        using qimeng_megakernel::ampere::gemv::dot_bf16_smem;
#else
        using qimeng_megakernel::ampere::gemv::dot_bf16_gmem_cs;
#endif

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

        // Slot 2: Pre-wait tile 0 weight + norm preload + final layer DownProj wait.
#if !QIMENG_SM80_GEMV_STREAMING
        if (num_tiles > 0) {
            Loader::load(sp.stages, 0, weights, kTile * kHidden);
        }
#endif
        load_vec_bf16_smem<kHidden, Config::NUM_THREADS>(
            sp.act_bf16, g.lm_head_norm_weights.raw_ptr);
        megakernel::await_count(
            g.counter(kLayers - 1, BARRIER_ROW(DownProj), 0), kDownProjBarrierCount);

        // Slot 3: Pre-Fusion (cooperative in-place RMSNorm in SMEM).
        rmsnorm_inplace_smem<kHidden, Config::NUM_THREADS>(
            sp.act_bf16, g.hidden_states.raw_ptr, sp.rms_partials, g.rms_norm_eps);

        // Slot 4 & 5: GEMV -> logits.
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;

        float best_val = -INFINITY;
        int best_idx = 0x7fffffff;
        for (int tile = 0; tile < num_tiles; ++tile) {
#if !QIMENG_SM80_GEMV_STREAMING
            const int st = tile & 1;
            if (tile + 1 < num_tiles) {
                Loader::load(sp.stages, (tile + 1) & 1,
                             weights + size_t(tile + 1) * kTile * kHidden,
                             kTile * kHidden);
                Loader::template wait_pending<1>();
            } else {
                Loader::wait_all();
            }
            const bf16 *tile_w = Loader::stage_ptr(sp.stages, st);
            const float value = dot_bf16_smem<kHidden>(
                sp.act_bf16, tile_w + size_t(warp) * kHidden);
#else
            const bf16 *tile_w = weights + size_t(tile) * kTile * kHidden;
            const float value = dot_bf16_gmem_cs<kHidden>(
                sp.act_bf16, tile_w + size_t(warp) * kHidden);
#endif
            if (lane == 0) {
                const int token = (begin + tile) * kTile + warp;
                const bf16 logit = __float2bfloat16_rn(value);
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
#if !QIMENG_SM80_GEMV_STREAMING
            if (tile + 1 < num_tiles) {
                __syncthreads();
            }
#endif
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

}  // namespace llama1b
