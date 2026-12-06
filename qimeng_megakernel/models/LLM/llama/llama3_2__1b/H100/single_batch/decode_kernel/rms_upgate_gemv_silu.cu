#pragma once

#include "include/gemv/bulk_gemv.cuh"
#include "instruction_list.cuh"

// ============================================================================
// rms_upgate_gemv_silu.cu: Hopper RMSNorm + 3-stage Up/Gate bulk
// GEMV + BF16-boundary SiLU multiply for Llama-3.2-1B with per-bucket publish.
// ============================================================================

namespace llama1b {

template <class Config, class Step>
struct RmsUpGateOp {
    static constexpr int opcode = UpGate;
    static constexpr bool publishes_barrier = false;

    static constexpr int kStages = 3;
    static constexpr int kStageBytes = kTile * kHidden * sizeof(bf16);  // 64 KiB

    struct alignas(128) scratchpad {
        alignas(128) unsigned char stages[kStages * kStageBytes];
        alignas(16) bf16 act_bf16[kHidden];
        alignas(16) float rms_partials[Config::NUM_WARPS];
        qimeng_megakernel::hopper::gemv::BulkTiles<kStageBytes, kStages> buf;
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using qimeng_megakernel::hopper::gemv::BulkTiles;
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
        const bf16 *up_base = g.args.up_weights.raw_ptr + layer_off;
        const bf16 *gate_base = g.args.gate_weights.raw_ptr + layer_off;

        auto load_block = [&](int stage, const bf16 *base, int block) {
            if (unsigned(block) >= unsigned(kIntermediate / kTile)) {
                asm volatile("trap;");
            }
            sp.buf.load(sp.stages, stage, base + size_t(block) * kTile * kHidden,
                        kTile * kHidden);
        };

        // Slot 2: Pre-wait weight (up[0] + gate[0]) / norm preload + upstream OProj wait.
        sp.buf.init_leader();
        if (count > 0) {
            load_block(0, up_base, ins[4]);
            load_block(1, gate_base, ins[4]);
        }
        load_vec_bf16_smem<kHidden, Config::NUM_THREADS>(
            sp.act_bf16, g.args.mlp_norm_weights.raw_ptr + size_t(layer) * kHidden);
        megakernel::await_count(
            g.counter(layer, BARRIER_ROW(OProj), 0), kHidden / kTile);

        // Slot 3: Pre-Fusion (cooperative in-place RMSNorm in SMEM).
        rmsnorm_inplace_smem<kHidden, Config::NUM_THREADS>(
            sp.act_bf16, g.args.hidden_states.raw_ptr, sp.rms_partials, g.args.rms_norm_eps);

        // Slot 4 & 5: Zero-division 3-stage Up/Gate bulk GEMV + BF16-boundary SiLU.
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;

        int st = 0;
        int ph = 0;
        int pf_st = 2;
        auto advance = [](int &s, int &p) {
            if (++s == kStages) {
                s = 0;
                p ^= 1;
            }
        };
        auto advance_st = [](int &s) {
            if (++s == kStages) {
                s = 0;
            }
        };

        for (int b = 0; b < count; ++b) {
            const int block = ins[4 + b];

            if (b + 1 < count) {
                load_block(pf_st, up_base, ins[4 + b + 1]);
                advance_st(pf_st);
            }
            sp.buf.wait(st, ph);
            const bf16 *up_w = BulkTiles<kStageBytes, kStages>::stage_ptr(sp.stages, st);
            const float up_val = dot_bf16_smem<kHidden>(
                sp.act_bf16, up_w + size_t(warp) * kHidden);
            advance(st, ph);
            __syncthreads();

            if (b + 1 < count) {
                load_block(pf_st, gate_base, ins[4 + b + 1]);
                advance_st(pf_st);
            }
            sp.buf.wait(st, ph);
            const bf16 *gate_w = BulkTiles<kStageBytes, kStages>::stage_ptr(sp.stages, st);
            const float gate_val = dot_bf16_smem<kHidden>(
                sp.act_bf16, gate_w + size_t(warp) * kHidden);
            advance(st, ph);
            if (lane == 0) {
                const float up_bf = __bfloat162float(__float2bfloat16_rn(up_val));
                const float gate_bf = __bfloat162float(__float2bfloat16_rn(gate_val));
                const float silu_bf = __bfloat162float(
                    __float2bfloat16_rn(gate_bf / (1.0f + __expf(-gate_bf))));
                g.args.silu_out.raw_ptr[block * kTile + warp] = __float2bfloat16_rn(silu_bf * up_bf);
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                megakernel::publish_count_lane(
                    g.counter(layer, BARRIER_ROW(opcode), block / kUpGateBucketTiles), 1);
            }
        }

        // Slot 6: Mandatory mbarrier invalidation on all exit paths.
        if (threadIdx.x == 0) {
            sp.buf.inval_leader();
        }
        __syncthreads();
        return 0;
    }
};

}  // namespace llama1b
