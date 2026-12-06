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

        // The loader gives Q/K bias the same pair ordering as the weight
        // rows. V bias follows V rows in their original order.
        const bf16 *bias = g.qkv_bias.raw_ptr + layer * QKV_OUT_DIM;
        auto biased_projection = [&](float value, int row) {
            // Land the biased GEMM in BF16 as in Qwen's dense prefill.
            return float(__float2bfloat16_rn(value + float(bias[row])));
        };
        auto store = [&](int batch, int row, int local, const auto &result) {
            const long pos = g.position(batch);
            const bool valid = g.row_active(batch) && pos >= 0 && pos < g.max_seq_len;
            const bool query = row < HIDDEN_DIM;
            const bool key = !query && row < HIDDEN_DIM + NUM_KV_HEADS * HEAD_DIM;
            float value = biased_projection(result[0][batch][local], row);
            if (valid && (query || key)) {
                const long index = pos * HEAD_DIM + ((row % HEAD_DIM) & ~1);
                const float cosine = g.rope_cos.raw_ptr[index];
                const float sine = g.rope_sin.raw_ptr[index];
                const float adjacent = biased_projection(result[0][batch][local ^ 1], row ^ 1);
                value = fmaf((row & 1) ? adjacent : -adjacent, sine, cosine * value);
            }
            if (query) {
                g.q_post_rope.raw_ptr[batch * HIDDEN_DIM + row] =
                    __float2bfloat16_rn(valid ? value : 0.f);
            } else if (valid) {
                const int head = ((row - HIDDEN_DIM) / HEAD_DIM) % NUM_KV_HEADS;
                const long index = g.kv_index(layer, batch, pos, head, row % HEAD_DIM);
                (key ? g.k_cache.raw_ptr : g.v_cache.raw_ptr)[index] = __float2bfloat16_rn(value);
            }
        };
        return projection::run_projection_tiles<HIDDEN_DIM, false>(
            ins[2], ins[3], ins[4], g.batch_size, weights, nullptr, packed_norm(g),
            *reinterpret_cast<scratchpad *>(scratch), store);
    }
};

}  // namespace qwen_mb
