#pragma once

#include "include/gemv/bulk_gemv.cuh"
#include "instruction_list.cuh"

// ============================================================================
// rms_upgate_gemv_silu.cu: Hopper RMSNorm + Up/Gate bulk GEMV +
// SiLU multiply for Llama-3.2-3B with bucketed DownProj Split-K signaling.
// ============================================================================

namespace llama3b {

template <class Config, class Step>
struct RmsUpGateOp {
    static constexpr int opcode = UpGate;
    static constexpr bool publishes_barrier = false;

    static constexpr int kStageBytes = kTile * kHidden * sizeof(bf16);  // 96 KiB

    struct alignas(128) scratchpad {
        alignas(128) unsigned char stages[2 * kStageBytes];
        alignas(16) bf16 act_bf16[kHidden];
        alignas(16) float rms_partials[Config::NUM_WARPS];
        qimeng_megakernel::hopper::gemv::UnhintedBulkTiles<kStageBytes> buf;
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
using qimeng_megakernel::hopper::gemv::UnhintedBulkTiles;
        using qimeng_megakernel::hopper::gemv::dot_bf16_smem;
        using qimeng_megakernel::hopper::gemv::load_vec_bf16_smem;
        using qimeng_megakernel::hopper::gemv::rmsnorm_inplace_smem;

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

        auto load_block = [&](int stage, const bf16 *base, int block) {
            if (unsigned(block) >= unsigned(kIntermediate / kTile)) {
                asm volatile("trap;");
            }
            sp.buf.load(sp.stages, stage, base + size_t(block) * kTile * kHidden,
                        kTile * kHidden);
        };

        // Slot 2: Pre-wait weight / norm preload + upstream OProj wait.
        sp.buf.init();
        if (count > 0) {
            load_block(0, up_base, ins[4]);
        }
        load_vec_bf16_smem<kHidden, Config::NUM_THREADS>(
            sp.act_bf16, g.mlp_norm_weights.raw_ptr + size_t(layer) * kHidden);
        megakernel::await_count(
            g.counter(layer, BARRIER_ROW(OProj), 0), kHidden / kTile);

        // Slot 3: Pre-Fusion (cooperative in-place RMSNorm in SMEM).
        rmsnorm_inplace_smem<kHidden, Config::NUM_THREADS>(
            sp.act_bf16, g.hidden_states.raw_ptr, sp.rms_partials, g.rms_norm_eps);

        // Slot 4 & 5: Interleaved double-buffered Up (stage 0) / Gate (stage 1) GEMV + SiLU.
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;

        for (int b = 0; b < count; ++b) {
            const int block = ins[4 + b];
            const int phase = b & 1;

            // Stream gate[b] into stage 1 while computing up[b] from stage 0.
            load_block(1, gate_base, block);
            sp.buf.wait(0, phase);
            const bf16 *up_w = UnhintedBulkTiles<kStageBytes>::stage_ptr(sp.stages, 0);
            const float up_val = dot_bf16_smem<kHidden>(
                sp.act_bf16, up_w + size_t(warp) * kHidden);
            __syncthreads();

            // Stream up[b+1] into stage 0 while computing gate[b] from stage 1.
            if (b + 1 < count) {
                load_block(0, up_base, ins[4 + b + 1]);
            }
            sp.buf.wait(1, phase);
            const bf16 *gate_w = UnhintedBulkTiles<kStageBytes>::stage_ptr(sp.stages, 1);
            const float gate_val = dot_bf16_smem<kHidden>(
                sp.act_bf16, gate_w + size_t(warp) * kHidden);
            if (lane == 0) {
                const float silu = gate_val / (1.0f + __expf(-gate_val));
                g.silu_out.raw_ptr[block * kTile + warp] = __float2bfloat16_rn(silu * up_val);
            }
            if (b + 1 < count) {
                __syncthreads();
            }
        }

        // Slot 6: Publish per-bucket counts & invalidate mbarriers.
        __syncthreads();
        if (threadIdx.x == 0 && count > 0) {
            int bucket = ins[4] / kUpGateBucketTiles;
            int run_count = 1;
            for (int i = 1; i < count; ++i) {
                const int next = ins[4 + i] / kUpGateBucketTiles;
                if (next == bucket) {
                    ++run_count;
                } else {
                    megakernel::publish_count_lane(
                        g.counter(layer, BARRIER_ROW(opcode), bucket), run_count);
                    bucket = next;
                    run_count = 1;
                }
            }
            megakernel::publish_count_lane(
                g.counter(layer, BARRIER_ROW(opcode), bucket), run_count);
        }
        sp.buf.inval();
        return 0;
    }
};

}  // namespace llama3b
