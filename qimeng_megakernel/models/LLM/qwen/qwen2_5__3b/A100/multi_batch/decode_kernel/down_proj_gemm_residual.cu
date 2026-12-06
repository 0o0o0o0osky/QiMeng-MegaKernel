#pragma once

#include <megakernel/common/warp_projection.cuh>
#include "utils.cuh"

namespace qwen_mb {

template <class Config, class Globals>
struct down_proj_gemm_residual {
    static constexpr int opcode = OPCODE_DOWN;
    static constexpr bool publishes_barrier = true;
    using scratchpad = projection::projection_scratch<Config::NUM_THREADS, BATCH_CAPACITY>;

    static __device__ __noinline__ int run(
            const Globals &g, const int *ins, unsigned char *scratch) {
        const int layer = ins[1];
        const long offset = long(layer) * HIDDEN_DIM * INTERMEDIATE_DIM;
        const bf16 *weights = g.down_proj_weights.raw_ptr + offset;

        auto store = [&](int batch, int row, int local, const auto &result) {
            if (g.row_active(batch)) {
                bf16 &residual = g.hidden_states.raw_ptr[batch * HIDDEN_DIM + row];
                const bf16 projected = __float2bfloat16_rn(result[0][batch][local]);
                residual = __float2bfloat16_rn(float(residual) + float(projected));
            }
        };
        return projection::run_projection_tiles<INTERMEDIATE_DIM, false>(
            ins[2], ins[3], ins[4], g.batch_size, weights, nullptr, packed_input(g),
            *reinterpret_cast<scratchpad *>(scratch), store);
    }
};

}  // namespace qwen_mb
