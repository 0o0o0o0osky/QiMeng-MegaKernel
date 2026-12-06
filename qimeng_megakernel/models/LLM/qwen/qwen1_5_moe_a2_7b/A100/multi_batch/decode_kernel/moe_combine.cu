#pragma once

#include "include/gemm/warp_projection.cuh"
#include "utils.cuh"

namespace qwen_moe_mb {

template <class Config, class Globals>
struct moe_combine {
    static constexpr int opcode = 14;
    static constexpr bool publishes_barrier = true;

    static __device__ __forceinline__ int run(
            const Globals &g, const int *ins, unsigned char *) {
        constexpr int TILE = projection::MMA_M;
        constexpr int SHARED_DOWN_ROW = 4;
        await_count(counter(g, ins[1], SHARED_DOWN_ROW), HIDDEN_DIM / TILE);
        const int b = threadIdx.x / TILE;
        const int col = threadIdx.x % TILE;
        for (int tile = ins[2]; tile < ins[3]; tile += ins[4]) {
            if (g.row_active(b)) {
                const int row = tile * TILE + col;
                float routed = 0.f;
#pragma unroll
                for (int k = 0; k < TOP_K; ++k) {
                    const int slot = b * TOP_K + k;
                    const float out = float(g.routed_out_partials.raw_ptr[slot * HIDDEN_DIM + row]);
                    routed = __fadd_rn(routed, __fmul_rn(g.expert_weights.raw_ptr[slot], out));
                }
                const int idx = b * HIDDEN_DIM + row;
                const bf16 gate = __float2bfloat16_rn(g.shared_scale.raw_ptr[b]);
                const bf16 shared = __hmul(g.shared_out.raw_ptr[idx], gate);
                const bf16 hidden = __hadd(g.hidden_states.raw_ptr[idx], __float2bfloat16_rn(routed));
                g.hidden_states.raw_ptr[idx] = __hadd(hidden, shared);
            }
        }
        return (ins[3] - ins[2] + ins[4] - 1) / ins[4];
    }
};

}  // namespace qwen_moe_mb
