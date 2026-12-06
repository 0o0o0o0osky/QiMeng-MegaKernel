#pragma once

#include "include/gemm/warp_projection.cuh"
#include "utils.cuh"

namespace qwen_moe_mb {

constexpr int ROUTER_ROWS = 64;

// Pack the shared-expert gate directly after the 60 router rows so the
// two projections share the same normalized input, weight layout and launch.
template <class Config, class Globals>
struct router_projection {
    static constexpr int opcode = 8;
    static constexpr bool publishes_barrier = true;
    using scratchpad = projection::projection_scratch<Config::NUM_THREADS, BATCH_CAPACITY>;

    static __device__ __forceinline__ int run(
            const Globals &g, const int *ins, unsigned char *scratch) {
        const bf16 *weight = g.router_gate_weights.raw_ptr +
                             long(ins[1]) * ROUTER_ROWS * HIDDEN_DIM;
        auto store = [&](int b, int row, int local, const auto &result) {
            const float value = result[0][b][local];
            if (row < NUM_EXPERTS)
                g.router_logits_buf.raw_ptr[b * NUM_EXPERTS + row] = value;
            else if (row == NUM_EXPERTS)
                g.shared_scale.raw_ptr[b] = 1.f / (1.f + __expf(-value));
        };
        return projection::run_projection_tiles<HIDDEN_DIM, false>(
            ins[2], ins[3], ins[4], g.batch_size, weight, nullptr,
            packed_norm(g), *reinterpret_cast<scratchpad *>(scratch), store);
    }
};

template <class Config, class Globals>
struct router_topk {
    static constexpr int opcode = 9;
    static constexpr bool publishes_barrier = true;
    static_assert(NUM_EXPERTS > 32 && NUM_EXPERTS <= 64);

    static __device__ __forceinline__ int run(
            const Globals &g, const int *ins, unsigned char *) {
        const int b = ins[2];
        const int lane = threadIdx.x;
        if (lane < 32) {
            const unsigned mask = 0xffffffff;
            const float *logits = g.router_logits_buf.raw_ptr + b * NUM_EXPERTS;
            const float lo = logits[lane];
            const float hi = lane + 32 < NUM_EXPERTS ? logits[lane + 32] : -INFINITY;
            float maximum = fmaxf(lo, hi);
#pragma unroll
            for (int d = 16; d; d >>= 1)
                maximum = fmaxf(maximum, __shfl_xor_sync(mask, maximum, d));
            float p0 = __expf(lo - maximum);
            float p1 = __expf(hi - maximum);
            float denominator = p0 + p1;
#pragma unroll
            for (int d = 16; d; d >>= 1)
                denominator += __shfl_xor_sync(mask, denominator, d);
            // norm_topk_prob=false: retain the full 60-way denominator.
            if (lane + 32 >= NUM_EXPERTS) p1 = -1.f;
#pragma unroll
            for (int k = 0; k < TOP_K; ++k) {
                int index = p0 >= p1 ? lane : lane + 32;
                float best = fmaxf(p0, p1);
#pragma unroll
                for (int d = 16; d; d >>= 1) {
                    const float value = __shfl_xor_sync(mask, best, d);
                    const int other = __shfl_xor_sync(mask, index, d);
                    if (value > best || (value == best && other < index)) {
                        best = value;
                        index = other;
                    }
                }
                if (lane == 0) {
                    g.expert_indices.raw_ptr[b * TOP_K + k] = index;
                    g.expert_weights.raw_ptr[b * TOP_K + k] = best / denominator;
                }
                if (index == lane) p0 = -1.f;
                if (index == lane + 32) p1 = -1.f;
            }
        }
        return 1;
    }
};

// Descriptor bits [5:0] identify the expert. Bits [7:6] indicate which
// 8-column activation fragments contain at least one selected token.
constexpr int EXPERT_ID_BITS = 6;
static_assert(NUM_EXPERTS <= (1 << EXPERT_ID_BITS) && BATCH_CAPACITY == 16);
constexpr int ROUTE_SLOT_OFFSET = 1 + NUM_EXPERTS;

template <class Config, class Globals>
struct group_experts {
    static constexpr int opcode = 10;
    static constexpr bool publishes_barrier = true;

    static __device__ __forceinline__ int run(
            const Globals &g, const int *, unsigned char *scratch) {
        const int tid = threadIdx.x;
        int *halves = reinterpret_cast<int *>(scratch);
        int *table = g.route_table.raw_ptr;
        int *slots = table + ROUTE_SLOT_OFFSET;
        if (tid < NUM_EXPERTS) halves[tid] = 0;
        for (int i = tid; i < NUM_EXPERTS * BATCH_CAPACITY; i += Config::NUM_THREADS)
            slots[i] = -1;
        __syncthreads();

        if (tid < g.batch_size * TOP_K) {
            const int b = tid / TOP_K;
            if (g.row_active(b)) {
                const int expert = g.expert_indices.raw_ptr[tid];
                slots[expert * BATCH_CAPACITY + b] = tid % TOP_K;
                atomicOr(halves + expert, 1 << (b / projection::MMA_N));
            }
        }
        __syncthreads();

        // One ballot per 32 experts gives a stable expert-ID ordered list.
        if (tid < 32) {
            unsigned count = 0;
#pragma unroll
            for (int base = 0; base < NUM_EXPERTS; base += 32) {
                const int expert = base + tid;
                const int active_halves = expert < NUM_EXPERTS ? halves[expert] : 0;
                const unsigned live = __ballot_sync(0xffffffff, active_halves != 0);
                if (active_halves) {
                    const unsigned rank = __popc(live & ((1u << tid) - 1));
                    table[1 + count + rank] = expert | (active_halves << EXPERT_ID_BITS);
                }
                count += __popc(live);
            }
            if (tid == 0) table[0] = count;
        }
        return 1;
    }
};

}  // namespace qwen_moe_mb
