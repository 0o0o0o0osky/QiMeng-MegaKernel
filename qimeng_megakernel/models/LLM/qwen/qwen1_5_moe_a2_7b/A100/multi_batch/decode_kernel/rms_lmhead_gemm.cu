#pragma once

#include "include/gemm/warp_projection.cuh"
#include "utils.cuh"
#include <megakernel/common/embed_argmax.cuh>

namespace qwen_moe_mb {

template <class Config, class Globals>
struct rms_lmhead_gemm {
    static constexpr int opcode = OPCODE_LMHEAD;
    static constexpr bool publishes_barrier = false;
    using scratchpad = projection::projection_scratch<Config::NUM_THREADS, BATCH_CAPACITY>;

    static __device__ __forceinline__ int run(
            const Globals &g, const int *ins, unsigned char *scratch) {
        if (g.Bar.batch() == 2) {
            megakernel::clear_next_barrier_bank(g.Bar.raw_ptr, g.Bar.template stride<0>(),
                                               g.parity, A100_SM_COUNT);
        }
        const int layer = ins[1];
        normalize_rows(g, ins[2], layer, BAR_RMS_LMHEAD, g.lm_head_norm_weights.raw_ptr,
                       g.lm_head_rms_out.raw_ptr, scratch);
        const bf16 *weights = g.lm_head_weights.raw_ptr;

        float best_val = -INFINITY;
        int best_idx = INT_MAX;
        auto store = [&](int batch, int row, int local, const auto &result) {
            if constexpr (Globals::fused_greedy) {
                const float v = __bfloat162float(__float2bfloat16_rn(result[0][batch][local]));
                if (megakernel::argmax_better(v, row, best_val, best_idx)) {
                    best_val = v;
                    best_idx = row;
                }
            } else {
                const float value = g.row_active(batch) ? result[0][batch][local] : -1.e9f;
                g.logits.raw_ptr[batch * VOCAB_SIZE + row] = __float2bfloat16_rn(value);
            }
        };
        projection::run_projection_tiles<HIDDEN_DIM, false>(
            ins[2], ins[3], ins[4], g.batch_size, weights, nullptr, packed_norm(g),
            *reinterpret_cast<scratchpad *>(scratch), store);
        if constexpr (Globals::fused_greedy) {
            static_assert(projection::MMA_M == 16 && Config::NUM_THREADS == 16 * BATCH_CAPACITY);
#pragma unroll
            for (int offset = 8; offset; offset >>= 1) {
                const float v = __shfl_xor_sync(0xffffffffu, best_val, offset, 16);
                const int idx = __shfl_xor_sync(0xffffffffu, best_idx, offset, 16);
                if (megakernel::argmax_better(v, idx, best_val, best_idx)) {
                    best_val = v;
                    best_idx = idx;
                }
            }
            const int batch = threadIdx.x / 16;
            if ((threadIdx.x % 16) == 0 && batch < g.batch_size) {
                const int i = blockIdx.x * BATCH_CAPACITY + batch;
                g.argmax_vals[i] = best_val;
                g.argmax_idxs[i] = best_idx;
            }
            publish_count(counter(g, 0, BAR_RMS_LMHEAD, BAR_LMHEAD_DONE), 1);
        }
        return 0;
    }
};

}  // namespace qwen_moe_mb
