#pragma once

#include "globals.cuh"
#include "instruction_list.cuh"
#include "include/barrier.cuh"
#include "include/gemm/warp_projection.cuh"

namespace llama_mb {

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

// down_partials backs two 256 KiB scratch regions. Its lower half alternates
// between packed RMS output and split attention records (QKV completes
// before attention). The disjoint upper half holds packed attention or SiLU
// output for the next projection, including while other heads finish.
constexpr int PROJECTION_SCRATCH_HALF = BATCH_CAPACITY * INTERMEDIATE_DIM;
static_assert(2 * PROJECTION_SCRATCH_HALF * sizeof(bf16) <=
              DOWN_SPLIT_K * BATCH_CAPACITY * HIDDEN_DIM * sizeof(float));

__device__ __forceinline__ bf16 *packed_norm(const globals &g) {
    return reinterpret_cast<bf16 *>(g.down_partials.raw_ptr);
}

__device__ __forceinline__ bf16 *packed_input(const globals &g) {
    return packed_norm(g) + PROJECTION_SCRATCH_HALF;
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

} // namespace llama_mb
