#pragma once

#include "include/barrier.cuh"
#include "include/gemv/bulk_gemv.cuh"

// ============================================================================
// Opcode 11 — SharedExpert_DownProj (K = 1408 split-K slice -> FP32 partials)
//   ins = [11, layer, tile_M(0), start_blk, end_blk, split_k_idx,
//          tile_M_gran(1), tile_N_gran(16), split_k_gran(1408)]
// ============================================================================

namespace qwen_moe {

template <class Config, class Step>
struct SharedDownProjOp {
    static constexpr int opcode = SharedDownProj;
    static constexpr bool publishes_barrier = false;

    static constexpr int kStageBytes = kTile * kSplitKShared * int(sizeof(bf16));  // 45056 B

    struct alignas(128) scratchpad {
        alignas(128) unsigned char stages[2 * kStageBytes];
        alignas(128) bf16 x_smem[kSplitKShared];
        gemv::BulkTiles<kStageBytes> buf;
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        auto &sp = *reinterpret_cast<scratchpad *>(scratch);

        // Slot 1: Parse + bounds validation
        const int layer = ins[1];
        const int start_blk = ins[3];
        const int end_blk = ins[4];
        const int split_k = ins[5];
        if (unsigned(layer) >= unsigned(kLayers) || ins[2] != 0 ||
            start_blk < 0 || end_blk < start_blk || end_blk > kHiddenBlocks ||
            unsigned(split_k) >= unsigned(kSharedSplitK)) {
            asm volatile("trap;");
        }

        const int num_tiles = end_blk - start_blk;
        const int k_offset = split_k * kSplitKShared;
        const bf16 *weights =
            g.shared_expert_down_proj_weights.ptr(0, layer, start_blk * kTile, k_offset);

        // Slot 2: Dual-stage pre-wait strided bulk load + wait for shared UpGate
        sp.buf.init_no_sync();
        if (num_tiles > 0) {
            sp.buf.load_strided_rows(sp.stages, 0, weights, kTile, kSplitKShared,
                                     kSharedIntermediate);
        }
        if (num_tiles > 1) {
            sp.buf.load_strided_rows(
                sp.stages, 1, weights + size_t(kTile) * kSharedIntermediate,
                kTile, kSplitKShared, kSharedIntermediate);
        }
        megakernel::await_count(counter(g, layer, SharedUpGate, 0), kSharedUpGateBlocks);

        // Slot 3: Stage this split-K activation slice (1408 bf16) into SMEM
        gemv::load_x_to_smem<kSplitKShared, kThreads>(sp.x_smem, g.shared_expert_silu_out.raw_ptr + k_offset);

        // Slot 4 & 5: Double-buffered bulk GEMV -> disjoint FP32 partial slice
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        float *out_row = g.shared_out_partials.ptr(0, 0, split_k, 0);

        for (int tile = 0; tile < num_tiles; ++tile) {
            const int stage = tile & 1;
            const int phase = (tile >> 1) & 1;

            sp.buf.wait(stage, phase);
            const bf16 *tile_w = gemv::BulkTiles<kStageBytes>::stage_ptr(sp.stages, stage);
            const float val =
                gemv::dot_smem<kSplitKShared>(tile_w + size_t(warp) * kSplitKShared, sp.x_smem);
            if (lane == 0) {
                out_row[(start_blk + tile) * kTile + warp] = val;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                megakernel::publish_count_lane(
                    counter(g, layer, SharedDownProj, start_blk + tile), 1);
            }
            if (tile + 2 < num_tiles) {
                sp.buf.load_strided_rows(
                    sp.stages, stage,
                    weights + size_t(tile + 2) * kTile * kSharedIntermediate,
                    kTile, kSplitKShared, kSharedIntermediate);
            }
        }

        // Slot 6: Mandatory mbarrier.inval (per-tile slots already published)
        sp.buf.inval_after_sync();
        return 0;
    }
};

}  // namespace qwen_moe
