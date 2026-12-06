#pragma once

#include "include/barrier.cuh"
#include "include/gemv/bulk_gemv.cuh"

// ============================================================================
// Opcode 4 — OProj_GEMV_Residual
//   ins = [4, layer, tile_M(0), start_blk, end_blk, reduction_blk(0),
//          tile_M_gran(1), tile_N_gran(16)]
// ============================================================================

namespace qwen_moe {

template <class Config, class Step>
struct OProjResidualOp {
    static constexpr int opcode = OProj;
    static constexpr bool publishes_barrier = false;

    static constexpr int kStageBytes = kTile * kHidden * int(sizeof(bf16));  // 64 KiB

    struct alignas(128) scratchpad {
        alignas(128) unsigned char stages[2 * kStageBytes];
        alignas(128) bf16 x_smem[kHidden];
        gemv::BulkTiles<kStageBytes> buf;
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        auto &sp = *reinterpret_cast<scratchpad *>(scratch);

        // Slot 1: Parse + bounds validation
        const int layer = ins[1];
        const int start_blk = ins[3];
        const int end_blk = ins[4];
        if (unsigned(layer) >= unsigned(kLayers) || ins[2] != 0 ||
            start_blk < 0 || end_blk < start_blk || end_blk > kHiddenBlocks ||
            ins[5] != 0) {
            asm volatile("trap;");
        }

        const int num_tiles = end_blk - start_blk;
        const bf16 *weights = g.o_proj_weights.ptr(0, layer, start_blk * kTile, 0);

        // Slot 2: Dual-stage pre-wait weight prefetch + Cross-SM wait on all 16 attn heads
        sp.buf.init_no_sync();
        if (num_tiles > 0) {
            sp.buf.load(sp.stages, 0, weights, kTile * kHidden);
        }
        if (num_tiles > 1) {
            sp.buf.load(sp.stages, 1, weights + size_t(kTile * kHidden), kTile * kHidden);
        }
        megakernel::await_count(counter(g, layer, Reduction, 0), kQueryHeads);

        // Slot 3: Stage attn_out activation vector into SMEM
        gemv::load_x_to_smem<kHidden, kThreads>(sp.x_smem, g.attn_out.raw_ptr);

        // Slot 4 & 5: Double-buffered bulk GEMV + BF16 residual add
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;

        for (int tile = 0; tile < num_tiles; ++tile) {
            const int stage = tile & 1;
            const int phase = (tile >> 1) & 1;

            sp.buf.wait(stage, phase);
            const bf16 *tile_w = gemv::BulkTiles<kStageBytes>::stage_ptr(sp.stages, stage);
            const float val = gemv::dot_smem<kHidden>(tile_w + size_t(warp) * kHidden, sp.x_smem);
            if (lane == 0) {
                const int row = (start_blk + tile) * kTile + warp;
                g.hidden_states.raw_ptr[row] =
                    __hadd(g.hidden_states.raw_ptr[row], __float2bfloat16_rn(val));
            }
            if (tile + 2 < num_tiles) {
                __syncthreads();
                sp.buf.load(sp.stages, stage,
                            weights + size_t(tile + 2) * kTile * kHidden,
                            kTile * kHidden);
            }
        }

        // Slot 6: Publish completed hidden tiles + mandatory mbarrier.inval
        __syncthreads();
        if (threadIdx.x == 0 && num_tiles > 0) {
            megakernel::publish_count_lane(counter(g, layer, OProj, 0), num_tiles);
        }
        sp.buf.inval_after_sync();
        return 0;
    }
};

}  // namespace qwen_moe
