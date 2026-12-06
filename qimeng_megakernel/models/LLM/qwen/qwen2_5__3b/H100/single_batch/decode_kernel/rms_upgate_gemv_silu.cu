#pragma once

#include "include/barrier.cuh"
#include "include/gemv/bulk_gemv.cuh"

// ============================================================================
// rms_upgate_gemv_silu.cu: Fused RMSNorm + pipelined Up/Gate bulk GEMV + SiLU
// with per-bucket incremental barrier publishing (5 x 2048 + 768 tail).
// ============================================================================

namespace qwen25 {

template <class Config, class Step>
struct RmsUpGateGemvSiluOp {
    static constexpr int opcode = UpGate;
    static constexpr bool publishes_barrier = false;

    static constexpr int kStageBytes = kTile * kHidden * sizeof(bf16);
    static_assert(Config::NUM_WARPS == kTile, "1 warp per output row");

    struct alignas(128) scratchpad {
        alignas(128) unsigned char stages[2 * kStageBytes];
        alignas(16) bf16 act_smem[kHidden];
        alignas(16) float warp_sq[Config::NUM_WARPS];
        qimeng_megakernel::hopper::gemv::UnhintedBulkTiles<kStageBytes> buf;
    };

    static_assert(sizeof(scratchpad) <= size_t(Config::DYNAMIC_SHARED_MEMORY) - 1024,
                  "RmsUpGateGemvSiluOp scratchpad exceeds DYNAMIC_SHARED_MEMORY budget");

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
using qimeng_megakernel::hopper::gemv::UnhintedBulkTiles;
        using qimeng_megakernel::hopper::gemv::dot_warp;
        using qimeng_megakernel::hopper::gemv::rms_norm_to_smem;

        auto &sp = *reinterpret_cast<scratchpad *>(scratch);

        // Slot 1: Parse + bounds validation
        const int layer = ins[1];
        const int count = ins[3];
        if (unsigned(layer) >= unsigned(kLayers) || ins[2] != 0 ||
            count < 0 || count > Config::INSTRUCTION_WIDTH - 4) {
            asm volatile("trap;");
        }

        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const size_t layer_off = size_t(layer) * kIntermediate * kHidden;

        auto load_up = [&](int blk) {
            if (unsigned(blk) >= unsigned(kUpGateOutputBlocks)) {
                asm volatile("trap;");
            }
            sp.buf.load(sp.stages, 0,
                        g.up_weights.raw_ptr + layer_off + size_t(blk) * kTile * kHidden,
                        kTile * kHidden);
        };
        auto load_gate = [&](int blk) {
            sp.buf.load(sp.stages, 1,
                        g.gate_weights.raw_ptr + layer_off + size_t(blk) * kTile * kHidden,
                        kTile * kHidden);
        };

        // Slot 2: Pre-wait norm + up[0] prefetch + dependency wait
        sp.buf.init();
        const uint2 norm_w =
            reinterpret_cast<const uint2 *>(g.mlp_norm_weights.raw_ptr + size_t(layer) * kHidden)[tid];
        if (count > 0) {
            load_up(ins[4]);
        }
        megakernel::await_count(g.counter(layer, BARRIER_ROW(OProj), 0), kHidden / kTile);

        // Slot 3: Cooperative RMSNorm into SMEM
        rms_norm_to_smem<kHidden, Config::NUM_THREADS>(
            g.hidden_states.raw_ptr, norm_w, g.rms_norm_eps, sp.act_smem, sp.warp_sq);

        // Slot 4, 5 & 6: Ping-pong stage 0 (Up) and stage 1 (Gate) with
        // immediate per-bucket release publishing so DownProj overlaps tail UpGate.
        for (int i = 0; i < count; ++i) {
            const int blk = ins[4 + i];
            const int phase = i & 1;

            load_gate(blk);
            sp.buf.wait(0, phase);
            const float up_val = dot_warp<kHidden>(
                sp.act_smem,
                UnhintedBulkTiles<kStageBytes>::stage_ptr(sp.stages, 0) + size_t(warp) * kHidden);
            __syncthreads();

            if (i + 1 < count) {
                load_up(ins[4 + i + 1]);
            }
            sp.buf.wait(1, phase);
            const float gate_val = dot_warp<kHidden>(
                sp.act_smem,
                UnhintedBulkTiles<kStageBytes>::stage_ptr(sp.stages, 1) + size_t(warp) * kHidden);
            if (lane == 0) {
                const float silu = gate_val / (1.0f + expf(-gate_val));
                g.silu_out.raw_ptr[blk * kTile + warp] = __float2bfloat16_rn(silu * up_val);
            }
            __syncthreads();
            if (tid == 0) {
                const int bucket = blk / kUpGateBlocksPerBucket;
                megakernel::publish_count_lane(
                    g.counter(layer, BARRIER_ROW(opcode), bucket), 1);
                if (i + 1 == count) {
                    megakernel::mbarrier_inval(sp.buf.mbar.ptr(0));
                    megakernel::mbarrier_inval(sp.buf.mbar.ptr(1));
                }
            }
        }
        if (count == 0) {
            sp.buf.inval();
        } else {
            __syncthreads();
        }
        return 0;
    }
};

}  // namespace qwen25
