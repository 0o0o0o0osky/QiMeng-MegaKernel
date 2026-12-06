#pragma once

#include <megakernel/common/embed_argmax.cuh>

#include "include/gemv/sm80_gemv.cuh"
#include "instruction_list.cuh"

namespace qwen {
struct alignas(128) LmHeadScratch {
    static constexpr int kStageBytes = kStageRingBytes / 2;  // 48 KiB
    alignas(128) unsigned char stages[2 * kStageBytes];
    alignas(16) bf16 act_bf16[kHidden];
    alignas(16) float rms_partials[kWarps];
};

template <class Config, class Step>
struct RmsLmHeadOp {
    static constexpr int opcode = LmHead;
    static constexpr bool publishes_barrier = false;
    using scratchpad = LmHeadScratch;

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch_mem) {
    using qimeng_megakernel::ampere::gemv::dot_bf16_smem;
    using qimeng_megakernel::ampere::gemv::load_vec_bf16_smem;
    using qimeng_megakernel::ampere::gemv::rmsnorm_inplace_smem;
    using Loader = qimeng_megakernel::ampere::gemv::CpAsyncTiles<LmHeadScratch::kStageBytes, 2, kThreads>;
    constexpr int rows = kTile;  // 16 rows x 1024 BF16 = 32 KiB
    static_assert(rows * kHidden * sizeof(bf16) <= LmHeadScratch::kStageBytes);

    if (ins[1] < 0 || ins[2] < ins[1] || ins[2] > kVocab / kTile)
        asm volatile("trap;");
    if (g.Bar.batch() == 2) {
        // Contiguous, disjoint slices. The next grid observes all stores by
        // stream order, including CTAs that finish after CTA 0 advances state.
        megakernel::clear_next_barrier_bank(g.Bar.raw_ptr, g.Bar.template stride<0>(), g.parity, kSMs);
    }

    auto &sp = *reinterpret_cast<LmHeadScratch *>(scratch_mem);
    const int begin = ins[1], end = ins[2];
    const int num_tiles = end - begin;
    const bf16 *weights = g.lm_head_weights.raw_ptr + size_t(begin) * rows * kHidden;
    if (num_tiles > 0)
        Loader::load(sp.stages, 0, weights, rows * kHidden);
    load_vec_bf16_smem<kHidden, kThreads>(sp.act_bf16, g.lm_head_norm_weights.raw_ptr);
    await_count(counter(g, kLayers - 1, DownProj, 0), kDownTotal);
    rmsnorm_inplace_smem<kHidden, kThreads>(
        sp.act_bf16, g.hidden_states.raw_ptr, sp.rms_partials, g.rms_norm_eps);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    float best_val = -INFINITY;
    int best_idx = 0x7fffffff;
    for (int tile = 0; tile < num_tiles; ++tile) {
        const int stage = tile & 1;
        if (tile + 1 < num_tiles) {
            Loader::load(sp.stages, (tile + 1) & 1,
                         weights + size_t(tile + 1) * rows * kHidden,
                         rows * kHidden);
            Loader::template wait_pending<1>();
        } else {
            Loader::wait_all();
        }
        const bf16 *tile_w = Loader::stage_ptr(sp.stages, stage);
        const float value = dot_bf16_smem<kHidden>(sp.act_bf16, tile_w + size_t(warp) * kHidden);
        if (lane == 0) {
            const int token = (begin + tile) * rows + warp;
            const bf16 logit = bf16(value);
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
        if (tile + 1 < num_tiles)
            __syncthreads();
    }
    if constexpr (Step::fused_greedy) {
        __syncthreads();
        auto *vals = reinterpret_cast<float *>(scratch_mem);
        auto *idxs = reinterpret_cast<int *>(vals + kWarps);
        megakernel::block_argmax_reduce<kThreads>(
            best_val, best_idx, vals, idxs,
            g.argmax_vals + blockIdx.x, g.argmax_idxs + blockIdx.x);
    }
    return 0;
}
};
} // namespace qwen
