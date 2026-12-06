#pragma once

#include "include/gemv/sm80_gemv.cuh"
#include "instruction_list.cuh"

namespace qwen {
struct alignas(128) QkvScratch {
    static constexpr int kStageBytes = kStageRingBytes / 2;  // 48 KiB
    alignas(128) unsigned char stages[2 * kStageBytes];
    alignas(16) bf16 act_bf16[kHidden];
    alignas(16) float rms_partials[kWarps];
};

template <class Config, class Step>
struct RmsQkvOp {
    static constexpr int opcode = Qkv;
    static constexpr bool publishes_barrier = false;
    using scratchpad = QkvScratch;

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch_mem) {
    using qimeng_megakernel::ampere::gemv::dot_bf16_smem;
    using qimeng_megakernel::ampere::gemv::load_vec_bf16_smem;
    using qimeng_megakernel::ampere::gemv::rmsnorm_inplace_smem;
    using Loader = qimeng_megakernel::ampere::gemv::CpAsyncTiles<QkvScratch::kStageBytes, 2, kThreads>;
    static_assert(kTile * kHidden * sizeof(bf16) <= QkvScratch::kStageBytes);

    int layer = ins[1], begin = ins[3], end = ins[4];
    if (unsigned(layer) >= kLayers || ins[2] != 0 || begin < 0 || end < begin ||
        end > kQkv / kTile)
        asm volatile("trap;");

    auto &sp = *reinterpret_cast<QkvScratch *>(scratch_mem);
    const bf16 *source =
        g.qkv_weights.raw_ptr + (size_t(layer) * kQkv + size_t(begin) * kTile) * kHidden;
    const int num_tiles = end - begin;
    if (num_tiles > 0)
        Loader::load(sp.stages, 0, source, kTile * kHidden);
    load_vec_bf16_smem<kHidden, kThreads>(
        sp.act_bf16, g.attn_norm_weights.raw_ptr + size_t(layer) * kHidden);
    if (layer)
        await_count(counter(g, layer - 1, DownProj, 0), kDownTotal);
    else if constexpr (Step::fused_greedy)
        megakernel::await_count(g.step_sync, g.step + 1);
    else
        __syncthreads();
    rmsnorm_inplace_smem<kHidden, kThreads>(
        sp.act_bf16, g.hidden_states.raw_ptr, sp.rms_partials, g.rms_norm_eps);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int i = 0; i < num_tiles; ++i) {
        const int stage = i & 1;
        if (i + 1 < num_tiles) {
            Loader::load(sp.stages, (i + 1) & 1,
                         source + size_t(i + 1) * kTile * kHidden,
                         kTile * kHidden);
            Loader::template wait_pending<1>();
        } else {
            Loader::wait_all();
        }
        const bf16 *tile_w = Loader::stage_ptr(sp.stages, stage);
        const float value = dot_bf16_smem<kHidden>(sp.act_bf16, tile_w + size_t(warp) * kHidden);
        if (lane == 0)
            g.qkv_raw.raw_ptr[(begin + i) * kTile + warp] = bf16(value);
        if (i + 1 < num_tiles)
            __syncthreads();
    }
    // A range can straddle a Q/K/V head boundary.
    for (int block = begin; block < end;) {
        int head = block / (kHeadDim / kTile);
        int stop = min(end, (head + 1) * (kHeadDim / kTile));
        publish_count(counter(g, layer, Qkv, head), stop - block);
        block = stop;
    }
    return 0;
}
};
} // namespace qwen
