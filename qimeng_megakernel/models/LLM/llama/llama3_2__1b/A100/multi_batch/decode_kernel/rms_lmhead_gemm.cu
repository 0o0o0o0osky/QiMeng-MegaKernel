#pragma once

#include <megakernel/common/embed_argmax.cuh>

#include "include/gemm/warp_projection.cuh"
#include "utils.cuh"

namespace llama_mb {

template <class Config, class Globals>
struct rms_lmhead_gemm {
    static constexpr int opcode = OPCODE_LMHEAD;
    static constexpr bool publishes_barrier = false;
    using scratchpad = projection::projection_scratch<Config::NUM_THREADS, BATCH_CAPACITY>;

    static __device__ __forceinline__ int run(
            const Globals &g, const int *ins, unsigned char *scratch) {
        if (g.Bar.batch() == 2) {
            megakernel::clear_next_barrier_bank(
                g.Bar.raw_ptr, g.Bar.template stride<0>(), g.parity, A100_SM_COUNT);
        }
        const int layer = ins[1];
        normalize_rows(g, ins[2], layer, BAR_RMS_LMHEAD, g.lm_head_norm_weights.raw_ptr,
                       g.lm_head_rms_out.raw_ptr, scratch);
        const bf16 *weights = g.lm_head_weights.raw_ptr;

        float best_val = -INFINITY;
        int best_idx = 0x7fffffff;
        auto store = [&](int batch, int row, int local, const auto &result) {
            const float value = g.row_active(batch) ? result[0][batch][local] : -1.e9f;
            const int token = row;
            const bf16 logit = __float2bfloat16_rn(value);
            if constexpr (Globals::fused_greedy) {
                const float rounded = __bfloat162float(logit);
                if (megakernel::argmax_better(rounded, token, best_val, best_idx)) {
                    best_val = rounded;
                    best_idx = token;
                }
            } else {
                g.logits.raw_ptr[batch * VOCAB_SIZE + row] = logit;
            }
        };
        projection::run_projection_tiles<HIDDEN_DIM, false>(
            ins[2], ins[3], ins[4], g.batch_size, weights, nullptr, packed_norm(g),
            *reinterpret_cast<scratchpad *>(scratch), store);
        if constexpr (Globals::fused_greedy) {
            // Each 16-lane group owns one batch row of the projection epilogue.
            const int row = threadIdx.x / projection::MMA_M;
            if (row < g.batch_size) {
                for (int delta = projection::MMA_M / 2; delta > 0; delta >>= 1) {
                    const float v = __shfl_down_sync(0xffffu << (threadIdx.x & 16),
                                                     best_val, delta, projection::MMA_M);
                    const int i = __shfl_down_sync(0xffffu << (threadIdx.x & 16),
                                                   best_idx, delta, projection::MMA_M);
                    if (megakernel::argmax_better(v, i, best_val, best_idx)) {
                        best_val = v;
                        best_idx = i;
                    }
                }
                if (threadIdx.x % projection::MMA_M == 0) {
                    const int i = blockIdx.x * BATCH_CAPACITY + row;
                    g.argmax_vals[i] = best_val;
                    g.argmax_idxs[i] = best_idx;
                }
            }
        }
        return 0;  // Logits have no downstream queue dependency.
    }
};

}  // namespace llama_mb
