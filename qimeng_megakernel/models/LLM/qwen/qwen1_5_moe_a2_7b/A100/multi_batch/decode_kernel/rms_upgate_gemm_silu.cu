#pragma once

#include "include/gemm/warp_projection.cuh"
#include "utils.cuh"

namespace qwen_moe_mb {

template <class Config, class Globals>
struct rms_upgate_gemm_silu {
    static constexpr int opcode = OPCODE_UPGATE;
    static constexpr bool publishes_barrier = true;
    using scratchpad = projection::projection_scratch<Config::NUM_THREADS, BATCH_CAPACITY>;

    static __device__ __forceinline__ int run(
            const Globals &g, const int *ins, unsigned char *scratch) {
        const int layer = ins[1];
        normalize_rows(g, ins[2], layer, BAR_RMS_MLP,
                       g.mlp_norm_weights.raw_ptr + layer * HIDDEN_DIM,
                       g.mlp_rms_out.raw_ptr, scratch);
        const long offset = long(layer) * INTERMEDIATE_DIM * HIDDEN_DIM;
        const bf16 *weights = g.shared_expert_up_proj_weights.raw_ptr + offset;
        const bf16 *gate = g.shared_expert_gate_proj_weights.raw_ptr + offset;

        auto store = [&](int batch, int row, int local, const auto &result) {
            const float up = float(__float2bfloat16_rn(result[0][batch][local]));
            const float gate_value = float(__float2bfloat16_rn(result[1][batch][local]));
            const bf16 silu = __float2bfloat16_rn(gate_value / (1.f + __expf(-gate_value)));
            const bf16 out = __float2bfloat16_rn(g.row_active(batch) ? up * float(silu) : 0.f);
            g.silu_out.raw_ptr[batch * INTERMEDIATE_DIM + row] = out;
            packed_input(g)[fragment_index<INTERMEDIATE_DIM>(batch, row)] = out;
        };
        return projection::run_projection_tiles<HIDDEN_DIM, true>(
            ins[2], ins[3], ins[4], g.batch_size, weights, gate, packed_norm(g),
            *reinterpret_cast<scratchpad *>(scratch), store);
    }
};

}  // namespace qwen_moe_mb
