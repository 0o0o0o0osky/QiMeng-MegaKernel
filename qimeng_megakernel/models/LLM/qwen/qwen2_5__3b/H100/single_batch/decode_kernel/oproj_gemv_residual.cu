#pragma once

#include "include/barrier.cuh"
#include "include/gemv/bulk_gemv.cuh"

// ============================================================================
// oproj_gemv_residual.cu: O-projection bulk GEMV + direct BF16 residual add.
// ============================================================================

namespace qwen25 {

template <class Config, class Step>
struct OProjGemvResidualOp {
    static constexpr int opcode = OProj;
    static constexpr bool publishes_barrier = false;

    static constexpr int kStageBytes = kTile * kQueryDim * sizeof(bf16);
    static_assert(Config::NUM_WARPS == kTile, "1 warp per output row");

    struct alignas(128) scratchpad {
        alignas(128) unsigned char stages[2 * kStageBytes];
        alignas(16) bf16 act_smem[kQueryDim];
        qimeng_megakernel::hopper::gemv::UnhintedBulkTiles<kStageBytes> buf;
    };

    static_assert(sizeof(scratchpad) <= size_t(Config::DYNAMIC_SHARED_MEMORY) - 1024,
                  "OProjGemvResidualOp scratchpad exceeds DYNAMIC_SHARED_MEMORY budget");

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
using qimeng_megakernel::hopper::gemv::UnhintedBulkTiles;
        using qimeng_megakernel::hopper::gemv::dot_warp;

        auto &sp = *reinterpret_cast<scratchpad *>(scratch);

        // Slot 1: Parse + bounds validation
        const int layer = ins[1];
        const int begin = ins[3];
        const int end = ins[4];
        if (unsigned(layer) >= unsigned(kLayers) || ins[2] != 0 ||
            begin < 0 || end < begin || end > kHidden / kTile || ins[5] != 0) {
            asm volatile("trap;");
        }

        const int num_tiles = end - begin;
        const bf16 *weights =
            g.o_weights.raw_ptr + (size_t(layer) * kHidden + size_t(begin) * kTile) * kQueryDim;

        // Slot 2: Pre-wait weight prefetch + dependency wait
        sp.buf.init();
        if (num_tiles > 0) {
            sp.buf.load(sp.stages, 0, weights, kTile * kQueryDim);
        }
        megakernel::await_count(g.counter(layer, BARRIER_ROW(Reduction), 0), kQueryHeads);

        // Slot 3: Stage attention output vector into SMEM for bank-free broadcast dot.
        reinterpret_cast<uint2 *>(sp.act_smem)[threadIdx.x] =
            reinterpret_cast<const uint2 *>(g.attn_out.raw_ptr)[threadIdx.x];
        __syncthreads();

        // Slot 4 & 5: Double-buffered bulk GEMV + direct residual add
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        for (int tile = 0; tile < num_tiles; ++tile) {
            const int stage = tile & 1;
            const int phase = (tile >> 1) & 1;
            if (tile + 1 < num_tiles) {
                sp.buf.load(sp.stages, (tile + 1) & 1,
                            weights + size_t(tile + 1) * kTile * kQueryDim,
                            kTile * kQueryDim);
            }
            sp.buf.wait(stage, phase);
            const bf16 *tile_w = UnhintedBulkTiles<kStageBytes>::stage_ptr(sp.stages, stage);
            const float val = dot_warp<kQueryDim>(sp.act_smem, tile_w + size_t(warp) * kQueryDim);
            if (lane == 0) {
                const int row = (begin + tile) * kTile + warp;
                const float prev = __bfloat162float(g.hidden_states.raw_ptr[row]);
                g.hidden_states.raw_ptr[row] = __float2bfloat16_rn(prev + val);
            }
            if (tile + 1 < num_tiles) {
                __syncthreads();
            }
        }

        // Slot 6: Fused publish completion + invalidate mbarriers
        sp.buf.publish_and_inval(g.counter(layer, BARRIER_ROW(opcode), 0), num_tiles);
        return 0;
    }
};

}  // namespace qwen25
