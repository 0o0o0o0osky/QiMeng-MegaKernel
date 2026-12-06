#pragma once

#include "include/barrier.cuh"
#include "include/gemv/bulk_gemv.cuh"

// ============================================================================
// Opcode 13 — RoutedExpert_DownProj (K = 1408 -> scaled FP32 partial slice)
//   ins = [13, layer, expert_slot, tile_M(0), start_blk, end_blk,
//          tile_M_gran(1), tile_N_gran(16)]
// ============================================================================

namespace qwen_moe {

template <class Config, class Step>
struct RoutedDownProjOp {
    static constexpr int opcode = RoutedDownProj;
    static constexpr bool publishes_barrier = false;

    static constexpr int kStageBytes = kTile * kMoeIntermediate * int(sizeof(bf16));  // 45056 B

    struct alignas(128) scratchpad {
        alignas(128) unsigned char stages[2 * kStageBytes];
        alignas(128) bf16 x_smem[kMoeIntermediate];
        gemv::BulkTiles<kStageBytes> buf;
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        auto &sp = *reinterpret_cast<scratchpad *>(scratch);

        // Slot 1: Parse + bounds validation
        const int layer = ins[1];
        const int expert_slot = ins[2];
        const int start_blk = ins[4];
        const int end_blk = ins[5];
        if (unsigned(layer) >= unsigned(kLayers) ||
            unsigned(expert_slot) >= unsigned(kExpertsPerTok) ||
            ins[3] != 0 ||
            start_blk < 0 || end_blk < start_blk || end_blk > kHiddenBlocks) {
            asm volatile("trap;");
        }

        const int num_tiles = end_blk - start_blk;

        // Slot 2: Wait on RouterTopk -> dual-stage prefetch -> wait on RoutedUpGate
        sp.buf.init_no_sync();
        megakernel::await_count(counter(g, layer, RouterTopk, 0), 1);

        const int expert_id = int(g.expert_indices.raw_ptr[expert_slot]);
        if (unsigned(expert_id) >= unsigned(kNumExperts)) {
            asm volatile("trap;");
        }
        const float scale = g.expert_weights.raw_ptr[expert_slot];
        const bf16 *weights = g.expert_down_proj_weights_flat.ptr(
            0, layer * kNumExperts + expert_id, start_blk * kTile, 0);

        if (num_tiles > 0) {
            sp.buf.load(sp.stages, 0, weights, kTile * kMoeIntermediate);
        }
        if (num_tiles > 1) {
            sp.buf.load(sp.stages, 1, weights + size_t(kTile * kMoeIntermediate),
                        kTile * kMoeIntermediate);
        }
        megakernel::await_count(counter(g, layer, RoutedUpGate, 0), kRoutedUpGateBlocks);

        // Slot 3: Stage routed_silu_buffer[expert_slot] (1408 bf16) into SMEM
        gemv::load_x_to_smem<kMoeIntermediate, kThreads>(
            sp.x_smem, g.routed_silu_buffer.ptr(0, 0, expert_slot, 0));

        // Slot 4 & 5: Double-buffered bulk GEMV -> scaled FP32 partial slice
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        float *out_row = g.routed_out_partials.ptr(0, 0, expert_slot, 0);

        for (int tile = 0; tile < num_tiles; ++tile) {
            const int stage = tile & 1;
            const int phase = (tile >> 1) & 1;

            sp.buf.wait(stage, phase);
            const bf16 *tile_w = gemv::BulkTiles<kStageBytes>::stage_ptr(sp.stages, stage);
            const float val =
                gemv::dot_smem<kMoeIntermediate>(tile_w + size_t(warp) * kMoeIntermediate, sp.x_smem);
            if (lane == 0) {
                out_row[(start_blk + tile) * kTile + warp] = val * scale;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                megakernel::publish_count_lane(
                    counter(g, layer, RoutedDownProj, start_blk + tile), 1);
            }
            if (tile + 2 < num_tiles) {
                sp.buf.load(sp.stages, stage,
                            weights + size_t(tile + 2) * kTile * kMoeIntermediate,
                            kTile * kMoeIntermediate);
            }
        }

        // Slot 6: Mandatory mbarrier.inval (per-tile slots already published)
        sp.buf.inval_after_sync();
        return 0;
    }
};

}  // namespace qwen_moe
