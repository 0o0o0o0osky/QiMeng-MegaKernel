#pragma once

#include <megakernel/common/embed_argmax.cuh>

#include "include/gemv/sm80_gemv.cuh"
#include "instruction_list.cuh"

// ============================================================================
// rms_lmhead_gemv.cu: Ampere final RMSNorm + LMHead GEMV for
// Llama-3.2-3B, with parallel opposite-bank Bar[2] clearing at op start
// (8-row half-tiles, 48 KiB/stage, 2 stages = 96 KiB).
// ============================================================================

namespace llama3b {

template <class Config, class Step>
struct RmsLmHeadOp {
    static constexpr int opcode = LmHead;
    static constexpr bool publishes_barrier = false;

    static constexpr int kSubTile = 8;
    static constexpr int kHalfK = kHidden / 2;                      // 1536
    static constexpr int kStageElems = kSubTile * kHidden;          // 24576
    static constexpr int kStageBytes = kStageElems * sizeof(bf16);  // 48 KiB
    static constexpr int kStages = 2;

    static_assert(kTile == 2 * kSubTile && Config::NUM_WARPS == kSubTile * 2,
                  "Expected 16 warps = 8 rows x 2 K-halves");

    struct alignas(128) scratchpad {
#if !QIMENG_SM80_GEMV_STREAMING
        alignas(128) unsigned char stages[kStages * kStageBytes];
#endif
        alignas(16) bf16 act_bf16[kHidden];
        alignas(16) float rms_partials[Config::NUM_WARPS];
        alignas(16) float row_partials[kSubTile][2];
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using qimeng_megakernel::ampere::gemv::load_vec_bf16_smem;
        using qimeng_megakernel::ampere::gemv::rmsnorm_inplace_smem;
#if !QIMENG_SM80_GEMV_STREAMING
        using Loader = qimeng_megakernel::ampere::gemv::CpAsyncTiles<
            kStageBytes, kStages, Config::NUM_THREADS>;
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
        const int num_subs = num_tiles * 2;
        const bf16 *weights = g.lm_head_weights.raw_ptr + size_t(begin) * kTile * kHidden;

        // Slot 2: Pre-wait subtile-0 weight & norm preload + final layer DownProj wait.
#if !QIMENG_SM80_GEMV_STREAMING
        if (num_subs > 0) {
            Loader::load(sp.stages, 0, weights, kStageElems);
        }
#endif
        load_vec_bf16_smem<kHidden, Config::NUM_THREADS>(
            sp.act_bf16, g.lm_head_norm_weights.raw_ptr);
        megakernel::await_count(
            g.counter(kLayers - 1, BARRIER_ROW(DownProj), 0), kDownProjBarrierCount);

        // Slot 3: Pre-Fusion (cooperative in-place RMSNorm in SMEM).
        rmsnorm_inplace_smem<kHidden, Config::NUM_THREADS>(
            sp.act_bf16, g.hidden_states.raw_ptr, sp.rms_partials, g.rms_norm_eps);

        // Slot 4 & 5: Double-buffered half-tile GEMV -> logits.
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int r_local = warp >> 1;  // 0..7
        const int kh = warp & 1;        // 0..1

        float best_val = -INFINITY;
        int best_idx = 0x7fffffff;
        for (int sub = 0; sub < num_subs; ++sub) {
#if !QIMENG_SM80_GEMV_STREAMING
            const int stage = sub & 1;
            if (sub + 1 < num_subs) {
                Loader::load(sp.stages, (sub + 1) & 1,
                             weights + size_t(sub + 1) * kStageElems,
                             kStageElems);
                Loader::template wait_pending<1>();
            } else {
                Loader::wait_all();
            }
            const bf16 *sub_w = Loader::stage_ptr(sp.stages, stage);
            const float partial = dot_bf16_smem<kHalfK>(
                sp.act_bf16 + kh * kHalfK,
                sub_w + size_t(r_local) * kHidden + kh * kHalfK);
#else
            const bf16 *sub_w = weights + size_t(sub) * kStageElems;
            const float partial = dot_bf16_gmem_cs<kHalfK>(
                sp.act_bf16 + kh * kHalfK,
                sub_w + size_t(r_local) * kHidden + kh * kHalfK);
#endif
            if (lane == 0) {
                sp.row_partials[r_local][kh] = partial;
            }
            __syncthreads();

            if (threadIdx.x < kSubTile) {
                const int r8 = threadIdx.x;
                const float value = sp.row_partials[r8][0] + sp.row_partials[r8][1];
                const int token = begin * kTile + sub * kSubTile + r8;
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

}  // namespace llama3b
