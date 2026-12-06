#pragma once

#include "include/gemv/sm80_gemv.cuh"
#include "instruction_list.cuh"

// ============================================================================
// rms_upgate_gemv_silu.cu: Ampere RMSNorm + Up/Gate GEMV +
// BF16-boundary SiLU multiply for Llama-3.2-1B with per-bucket publish.
// ============================================================================

namespace llama1b {

template <class Config, class Step>
struct RmsUpGateOp {
    static constexpr int opcode = UpGate;
    static constexpr bool publishes_barrier = false;

    static constexpr int kStages = 2;
    static constexpr int kStageBytes = kTile * kHidden * sizeof(bf16);  // 64 KiB

    struct alignas(128) scratchpad {
#if !QIMENG_SM80_GEMV_STREAMING
        alignas(128) unsigned char stages[kStages * kStageBytes];
#endif
        alignas(16) bf16 act_bf16[kHidden];
        alignas(16) float rms_partials[Config::NUM_WARPS];
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using qimeng_megakernel::ampere::gemv::load_vec_bf16_smem;
        using qimeng_megakernel::ampere::gemv::rmsnorm_inplace_smem;
#if !QIMENG_SM80_GEMV_STREAMING
        using Loader = qimeng_megakernel::ampere::gemv::CpAsyncTiles<kStageBytes, kStages, Config::NUM_THREADS>;
        using qimeng_megakernel::ampere::gemv::dot_bf16_smem;
#else
        using qimeng_megakernel::ampere::gemv::dot_bf16_gmem_cs;
#endif

        auto &sp = *reinterpret_cast<scratchpad *>(scratch);

        // Slot 1: Parse & bounds validation.
        // [opcode, layer_idx, tile_M_idx, num_blocks, block0, block1, ...]
        const int layer = ins[1];
        const int count = ins[3];
        if (unsigned(layer) >= unsigned(kLayers) || ins[2] != 0 ||
            count < 0 || count > kInstructionWidth - 4) {
            asm volatile("trap;");
        }

        const size_t layer_off = size_t(layer) * kIntermediate * kHidden;
        const bf16 *up_base = g.up_weights.raw_ptr + layer_off;
        const bf16 *gate_base = g.gate_weights.raw_ptr + layer_off;

#if !QIMENG_SM80_GEMV_STREAMING
        auto load_block = [&](int stage, const bf16 *base, int block) {
            if (unsigned(block) >= unsigned(kIntermediate / kTile)) {
                asm volatile("trap;");
            }
            Loader::load(sp.stages, stage, base + size_t(block) * kTile * kHidden,
                         kTile * kHidden);
        };

        // Slot 2: Pre-wait weight (up[0]) / norm preload + upstream OProj wait.
        if (count > 0) {
            load_block(0, up_base, ins[4]);
        }
#endif
        load_vec_bf16_smem<kHidden, Config::NUM_THREADS>(
            sp.act_bf16, g.mlp_norm_weights.raw_ptr + size_t(layer) * kHidden);
        megakernel::await_count(
            g.counter(layer, BARRIER_ROW(OProj), 0), kHidden / kTile);

        // Slot 3: Pre-Fusion (cooperative in-place RMSNorm in SMEM).
        rmsnorm_inplace_smem<kHidden, Config::NUM_THREADS>(
            sp.act_bf16, g.hidden_states.raw_ptr, sp.rms_partials, g.rms_norm_eps);

        // Slot 4 & 5: Paired Up/Gate GEMV + BF16-boundary SiLU.
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;

        for (int b = 0; b < count; ++b) {
            const int block = ins[4 + b];
            if (unsigned(block) >= unsigned(kIntermediate / kTile)) {
                asm volatile("trap;");
            }

#if !QIMENG_SM80_GEMV_STREAMING
            // Stage 0 holds up[b]; issue gate[b] into stage 1 and wait for up[b].
            load_block(1, gate_base, block);
            Loader::template wait_pending<1>();
            const bf16 *up_w = Loader::stage_ptr(sp.stages, 0);
            const float up_val = dot_bf16_smem<kHidden>(
                sp.act_bf16, up_w + size_t(warp) * kHidden);
            __syncthreads();  // Release stage 0 before loading up[b+1].

            if (b + 1 < count) {
                load_block(0, up_base, ins[4 + b + 1]);
                Loader::template wait_pending<1>();
            } else {
                Loader::wait_all();
            }
            const bf16 *gate_w = Loader::stage_ptr(sp.stages, 1);
            const float gate_val = dot_bf16_smem<kHidden>(
                sp.act_bf16, gate_w + size_t(warp) * kHidden);
#else
            const size_t blk_off = size_t(block) * kTile * kHidden + size_t(warp) * kHidden;
            const float up_val = dot_bf16_gmem_cs<kHidden>(sp.act_bf16, up_base + blk_off);
            const float gate_val = dot_bf16_gmem_cs<kHidden>(sp.act_bf16, gate_base + blk_off);
#endif
            if (lane == 0) {
                const float up_bf = __bfloat162float(__float2bfloat16_rn(up_val));
                const float gate_bf = __bfloat162float(__float2bfloat16_rn(gate_val));
                const float silu_bf = __bfloat162float(
                    __float2bfloat16_rn(gate_bf / (1.0f + __expf(-gate_bf))));
                g.silu_out.raw_ptr[block * kTile + warp] = __float2bfloat16_rn(silu_bf * up_bf);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                megakernel::publish_count_lane(
                    g.counter(layer, BARRIER_ROW(opcode), block / kUpGateBucketTiles), 1);
            }
        }
        return 0;
    }
};

}  // namespace llama1b
