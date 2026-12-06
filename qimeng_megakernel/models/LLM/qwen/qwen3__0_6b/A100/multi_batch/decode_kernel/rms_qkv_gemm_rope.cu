#pragma once

#include <megakernel/common/warp_projection.cuh>
#include "utils.cuh"

namespace qwen_mb {

template <class Config, class Globals>
struct rms_qkv_gemm_rope {
    static constexpr int opcode = OPCODE_QKV;
    static constexpr bool publishes_barrier = true;
    using scratchpad = projection::projection_scratch<Config::NUM_THREADS, BATCH_CAPACITY>;

    static __device__ __forceinline__ int run(
            const Globals &g, const int *ins, unsigned char *scratch) {
        const int layer = ins[1];
        if constexpr (Globals::fused_greedy) {
            if (layer == 0)
                await_count(counter(g, 0, BAR_RMS_LMHEAD, BAR_EMBED), g.batch_size);
        }
        normalize_rows(g, ins[2], layer, BAR_RMS_ATTN,
                       g.attn_norm_weights.raw_ptr + layer * HIDDEN_DIM,
                       g.attn_rms_out.raw_ptr, scratch);
        const bf16 *weights = g.qkv_weights.raw_ptr + long(layer) * QKV_OUT_DIM * HIDDEN_DIM;

        auto store = [&](int batch, int row, int local, const auto &result) {
            g.qkv_raw.raw_ptr[batch * QKV_OUT_DIM + row] =
                __float2bfloat16_rn(result[0][batch][local]);
        };
        return projection::run_projection_tiles<HIDDEN_DIM, false>(
            ins[2], ins[3], ins[4], g.batch_size, weights, nullptr, packed_norm(g),
            *reinterpret_cast<scratchpad *>(scratch), store);
    }
};

}  // namespace qwen_mb
