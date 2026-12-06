#pragma once

#include <megakernel/common/embed_argmax.cuh>

#include "include/barrier.cuh"
#include "include/gemv/sm80_gemv.cuh"

// ============================================================================
// rms_lmhead_gemv.cu: Terminal RMSNorm + LMHead cp.async GEMV + parallel
// opposite Bar[2] parity bank clear.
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
    };

    static_assert(sizeof(scratchpad) <= size_t(Config::DYNAMIC_SHARED_MEMORY),
                  "RmsLmHeadGemvOp scratchpad exceeds DYNAMIC_SHARED_MEMORY budget");

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using Loader = qimeng_megakernel::ampere::gemv::CpAsyncTiles<kStageBytes, 2, Config::NUM_THREADS>;
        using qimeng_megakernel::ampere::gemv::dot_warp;
        using qimeng_megakernel::ampere::gemv::rms_norm_to_smem;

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
        // clear with Layer 35 DownProj arrival + tile 0 fetch.
        const uint2 norm_w =
            reinterpret_cast<const uint2 *>(g.lm_head_norm_weights.raw_ptr)[tid];
        if (num_tiles > 0) {
            Loader::load(sp.stages, 0, weights, kTile * kHidden);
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

        // Slot 4 & 5: Double-buffered cp.async GEMV + direct BF16 logits store
        float best_val = -INFINITY;
        int best_idx = 0x7fffffff;
        for (int tile = 0; tile < num_tiles; ++tile) {
            const int stage = tile & 1;
            if (tile + 1 < num_tiles) {
                Loader::load(sp.stages, (tile + 1) & 1,
                             weights + size_t(tile + 1) * kTile * kHidden,
                             kTile * kHidden);
                Loader::template wait_pending<1>();
            } else {
                Loader::wait_all();
            }
            const bf16 *tile_w = Loader::stage_ptr(sp.stages, stage);
            const float val = dot_warp<kHidden>(sp.act_smem, tile_w + size_t(warp) * kHidden);
            if (lane == 0) {
                const int token = (begin + tile) * kTile + warp;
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
            if (tile + 1 < num_tiles) {
                __syncthreads();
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

}  // namespace qwen25
