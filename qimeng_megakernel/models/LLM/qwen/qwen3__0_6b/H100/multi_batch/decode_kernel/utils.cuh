#pragma once

#include "globals.cuh"
#include "instruction_list.cuh"
#include "include/barrier.cuh"
#include "include/gemm/warp_projection.cuh"

namespace qwen_mb {

__device__ __forceinline__ unsigned *counter(const decode_step &g, int layer,
                                              int row, int slot = 0) {
    return g.active_barriers + (layer * BARRIER_ROWS + row) * BARRIER_SLOTS + slot;
}

__device__ __forceinline__ void await_count(unsigned *ptr, int expected) {
    megakernel::await_count(ptr, unsigned(expected));
}

__device__ __forceinline__ void publish_count(unsigned *ptr, int delta) {
    megakernel::publish_count(ptr, delta);
}

using qimeng_megakernel::hopper::bf16;
using projection::fragment_index;

// The low region holds either normalized rows or split-KV records.  The
// high region holds packed attention / SiLU while other heads finish.
constexpr int PACKED_INPUT_OFFSET = DOWN_SPLIT_K * BATCH_CAPACITY * HIDDEN_DIM *
                                    sizeof(float) / sizeof(bf16) - BATCH_CAPACITY * INTERMEDIATE_DIM;
static_assert(PACKED_INPUT_OFFSET >= BATCH_CAPACITY * HIDDEN_DIM);

__device__ __forceinline__ bf16 *packed_norm(const globals &g) {
    return reinterpret_cast<bf16 *>(g.down_partials.raw_ptr);
}

__device__ __forceinline__ bf16 *packed_input(const globals &g) {
    return packed_norm(g) + PACKED_INPUT_OFFSET;
}

__device__ __forceinline__ void normalize_rows(
        const decode_step &g, int row, int layer, int barrier_row,
        const bf16 *weight, bf16 *output, unsigned char *scratch) {
    auto *ready = counter(g, layer, barrier_row);
    if (row < g.batch_size) {
        projection::rmsnorm_pack_row<HIDDEN_DIM, h100_mb16_config::NUM_THREADS>(
            g.hidden_states.raw_ptr, weight, output, packed_norm(g),
            row, g.row_active(row), g.rms_norm_eps, reinterpret_cast<float *>(scratch));
        publish_count(ready, 1);
    }
    await_count(ready, g.batch_size);
}

} // namespace qwen_mb
