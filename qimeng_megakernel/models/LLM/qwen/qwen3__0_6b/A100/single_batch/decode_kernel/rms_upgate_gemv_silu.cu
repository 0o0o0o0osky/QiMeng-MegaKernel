#pragma once

#include "include/gemv/sm80_gemv.cuh"
#include "instruction_list.cuh"

namespace qwen {
struct alignas(128) UpGateScratch {
    static constexpr int kStageBytes = kStageRingBytes / 2;  // 48 KiB
    alignas(128) unsigned char stages[2 * kStageBytes];
    alignas(16) bf16 act_bf16[kHidden];
    alignas(16) float rms_partials[kWarps];
};

template <class Config, class Step>
struct RmsUpGateOp {
    static constexpr int opcode = UpGate;
    static constexpr bool publishes_barrier = false;
    using scratchpad = UpGateScratch;

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch_mem) {
    using qimeng_megakernel::ampere::gemv::dot_bf16_smem;
    using qimeng_megakernel::ampere::gemv::load_vec_bf16_smem;
    using qimeng_megakernel::ampere::gemv::rmsnorm_inplace_smem;
    using Loader = qimeng_megakernel::ampere::gemv::CpAsyncTiles<UpGateScratch::kStageBytes, 2, kThreads>;
    static_assert(kTile * kHidden * sizeof(bf16) <= UpGateScratch::kStageBytes);

    int layer = ins[1], count = ins[3];
    if (unsigned(layer) >= kLayers || ins[2] != 0 || count < 0 || count > kInstructionWidth - 4)
        asm volatile("trap;");

    auto &sp = *reinterpret_cast<UpGateScratch *>(scratch_mem);
    const size_t layer_off = size_t(layer) * kIntermediate * kHidden;
    const bf16 *up_base = g.up_weights.raw_ptr + layer_off;
    const bf16 *gate_base = g.gate_weights.raw_ptr + layer_off;

    auto load_block = [&](int stage, const bf16 *base, int block) {
        if (unsigned(block) >= kIntermediate / kTile)
            asm volatile("trap;");
        Loader::load(sp.stages, stage, base + size_t(block) * kTile * kHidden, kTile * kHidden);
    };

    if (count > 0)
        load_block(0, up_base, ins[4]);
    load_vec_bf16_smem<kHidden, kThreads>(
        sp.act_bf16, g.mlp_norm_weights.raw_ptr + size_t(layer) * kHidden);
    await_count(counter(g, layer, OProj, 0), kHidden / kOTile);
    rmsnorm_inplace_smem<kHidden, kThreads>(
        sp.act_bf16, g.hidden_states.raw_ptr, sp.rms_partials, g.rms_norm_eps);
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    for (int i = 0; i < count; ++i) {
        const int block = ins[4 + i];
        // Stage 0 holds up[i]; issue gate[i] into stage 1 and wait for up[i].
        load_block(1, gate_base, block);
        Loader::template wait_pending<1>();
        const bf16 *up_w = Loader::stage_ptr(sp.stages, 0);
        const bf16 up(dot_bf16_smem<kHidden>(sp.act_bf16, up_w + size_t(warp) * kHidden));
        __syncthreads();  // Release stage 0 before loading up[i + 1].

        if (i + 1 < count) {
            load_block(0, up_base, ins[4 + i + 1]);
            Loader::template wait_pending<1>();
        } else {
            Loader::wait_all();
        }
        const bf16 *gate_w = Loader::stage_ptr(sp.stages, 1);
        const bf16 gate(dot_bf16_smem<kHidden>(sp.act_bf16, gate_w + size_t(warp) * kHidden));
        if (lane == 0) {
            const bf16 silu(float(gate) / (1.0f + expf(-float(gate))));
            g.silu_out.raw_ptr[block * kTile + warp] = silu * up;
        }
        if (i + 1 < count)
            __syncthreads();  // Release stage 1 before loading gate[i + 1].
    }
    publish_count(counter(g, layer, UpGate, 0), count);
    return 0;
}
};
} // namespace qwen
