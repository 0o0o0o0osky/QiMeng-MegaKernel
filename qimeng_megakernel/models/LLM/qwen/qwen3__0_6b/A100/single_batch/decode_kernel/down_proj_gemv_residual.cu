#pragma once

#include "include/gemv/sm80_gemv.cuh"
#include "instruction_list.cuh"

namespace qwen {
struct alignas(128) DownProjScratch {
    static constexpr int kStageBytes = kStageRingBytes / 2;  // 48 KiB
    alignas(128) unsigned char stages[2 * kStageBytes];
    alignas(16) bf16 act_bf16[kIntermediate];
    alignas(16) float partials[kWarps];
};

template <class Config, class Step>
struct DownProjOp {
    static constexpr int opcode = DownProj;
    static constexpr bool publishes_barrier = false;
    using scratchpad = DownProjScratch;

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch_mem) {
    using qimeng_megakernel::ampere::gemv::dot_bf16_smem;
    using qimeng_megakernel::ampere::gemv::load_vec_bf16_smem;
    using Loader = qimeng_megakernel::ampere::gemv::CpAsyncTiles<DownProjScratch::kStageBytes, 2, kThreads>;
    static_assert(kDownTile * kIntermediate * sizeof(bf16) <= DownProjScratch::kStageBytes);

    const int layer = ins[1], begin = ins[3], end = ins[4];
    if (unsigned(layer) >= kLayers || ins[2] != 0 || begin < 0 || end < begin ||
        end > kHidden / kDownTile || ins[5] != 0)
        asm volatile("trap;");

    auto &sp = *reinterpret_cast<DownProjScratch *>(scratch_mem);
    const bf16 *weights = g.down_weights.raw_ptr +
                          (size_t(layer) * kHidden + size_t(begin) * kDownTile) * kIntermediate;
    const int num_tiles = end - begin;
    if (num_tiles > 0)
        Loader::load(sp.stages, 0, weights, kDownTile * kIntermediate);
    await_count(counter(g, layer, UpGate, 0), kIntermediate / kTile);
    load_vec_bf16_smem<kIntermediate, kThreads>(sp.act_bf16, g.silu_out.raw_ptr);
    __syncthreads();
    constexpr int slices = kWarps / kDownTile;
    constexpr int slice_width = kIntermediate / slices;
    static_assert(slices == 4);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = warp % kDownTile;
    const int offset = (warp / kDownTile) * slice_width;
    for (int i = 0; i < num_tiles; ++i) {
        const int stage = i & 1;
        if (i + 1 < num_tiles) {
            Loader::load(sp.stages, (i + 1) & 1,
                         weights + size_t(i + 1) * kDownTile * kIntermediate,
                         kDownTile * kIntermediate);
            Loader::template wait_pending<1>();
        } else {
            Loader::wait_all();
        }
        const bf16 *tile_w = Loader::stage_ptr(sp.stages, stage);
        const float part = dot_bf16_smem<slice_width>(
            sp.act_bf16 + offset, tile_w + size_t(row) * kIntermediate + offset);
        if (lane == 0)
            sp.partials[warp] = part;
        __syncthreads();
        if (threadIdx.x < kDownTile) {
            const int j = threadIdx.x;
            const float sum =
                (sp.partials[j] + sp.partials[kDownTile + j]) +
                (sp.partials[2 * kDownTile + j] + sp.partials[3 * kDownTile + j]);
            g.hidden_states.raw_ptr[(begin + i) * kDownTile + j] += bf16(sum);
        }
        if (i + 1 < num_tiles)
            __syncthreads();
    }
    publish_count(counter(g, layer, DownProj, 0), num_tiles);
    return 0;
}
};
} // namespace qwen
