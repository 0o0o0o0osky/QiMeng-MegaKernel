#pragma once

#include "router.cu"

namespace qwen_moe_mb {

template <class Config, class Globals, bool UpGate>
struct routed_projection {
    static constexpr int opcode = UpGate ? 11 : 12;
    static constexpr bool publishes_barrier = true;
    static constexpr int M = UpGate ? EXPERT_DIM : HIDDEN_DIM;
    static constexpr int K = UpGate ? HIDDEN_DIM : EXPERT_DIM;
    static constexpr int TILES = M / projection::MMA_M;
    using scratchpad = projection::projection_scratch<Config::NUM_THREADS, BATCH_CAPACITY>;

    static __device__ __forceinline__ int run(
            const Globals &g, const int *ins, unsigned char *scratch) {
        const int *table = g.route_table.raw_ptr;
        const int *slots = table + ROUTE_SLOT_OFFSET;
        const int work = table[0] * TILES;
        auto &s = *reinterpret_cast<scratchpad *>(scratch);

        // Assign the flattened (active expert, output tile) space round-robin.
        // Every worker gets floor(work / SMs) or ceil(work / SMs) tiles.
        for (int item = ins[2]; item < work; item += ins[4]) {
            const int descriptor = table[1 + item / TILES];
            const int expert = descriptor & ((1 << EXPERT_ID_BITS) - 1);
            const int halves = descriptor >> EXPERT_ID_BITS;
            const int first = halves == 2 ? projection::MMA_N : 0;
            const int rows = min(g.batch_size - first,
                                 halves == 3 ? BATCH_CAPACITY : projection::MMA_N);
            const int tile = item % TILES;
            const long matrix = long(ins[1]) * NUM_EXPERTS + expert;
            bf16 *silu = g.expert_silu_packed.raw_ptr +
                         long(expert) * BATCH_CAPACITY * EXPERT_DIM;
            const bf16 *weight;
            const bf16 *second = nullptr;
            const bf16 *input;
            if constexpr (UpGate) {
                weight = g.expert_gate_up_proj_weights.raw_ptr + matrix * 2 * M * K;
                second = weight + M * K;
                input = packed_norm(g);
            } else {
                weight = g.expert_down_proj_weights.raw_ptr + matrix * M * K;
                input = silu;
            }

            auto store = [&](int local_batch, int row, int local, const auto &result) {
                const int b = first + local_batch;
                const int slot = slots[expert * BATCH_CAPACITY + b];
                if (slot < 0) return;
                if constexpr (UpGate) {
                    const float gate = float(__float2bfloat16_rn(result[0][local_batch][local]));
                    const float up = float(__float2bfloat16_rn(result[1][local_batch][local]));
                    silu[fragment_index<EXPERT_DIM>(b, row)] =
                        __float2bfloat16_rn(up * (gate / (1.f + __expf(-gate))));
                } else {
                    const long output = (b * TOP_K + slot) * HIDDEN_DIM + row;
                    g.routed_out_partials.raw_ptr[output] =
                        __float2bfloat16_rn(result[0][local_batch][local]);
                }
            };
            projection::run_projection_tiles<K, UpGate>(
                tile, tile + 1, 1, rows, weight, second, input + first * K, s, store);
        }
        return 1;  // All 108 CTAs retire this phase, even with no active row.
    }
};

template <class Config, class Globals>
using routed_upgate = routed_projection<Config, Globals, true>;

template <class Config, class Globals>
using routed_down = routed_projection<Config, Globals, false>;

}  // namespace qwen_moe_mb
