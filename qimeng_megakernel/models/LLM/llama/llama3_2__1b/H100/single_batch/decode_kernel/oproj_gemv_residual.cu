#pragma once

#include "include/gemv/bulk_gemv.cuh"
#include "instruction_list.cuh"

// ============================================================================
// oproj_gemv_residual.cu: Hopper OProj bulk GEMV + residual add for
// Llama-3.2-1B.
// ============================================================================

namespace llama1b {

template <class Config, class Step>
struct OProjOp {
    static constexpr int opcode = OProj;
    static constexpr bool publishes_barrier = false;

    static constexpr int kStageBytes = kTile * kQueryDim * sizeof(bf16);  // 64 KiB

    struct alignas(128) scratchpad {
        alignas(128) unsigned char stages[2 * kStageBytes];
        alignas(16) bf16 act_bf16[kQueryDim];
        qimeng_megakernel::hopper::gemv::BulkTiles<kStageBytes, 2> buf;
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using qimeng_megakernel::hopper::gemv::BulkTiles;
        using qimeng_megakernel::hopper::gemv::dot_bf16_smem;
        using qimeng_megakernel::hopper::gemv::load_vec_bf16_smem;

        auto &sp = *reinterpret_cast<scratchpad *>(scratch);

        // Slot 1: Parse & bounds validation.
        // [opcode, layer_idx, tile_M_idx, tile_N_start_idx, tile_N_end_idx, reduction_block_idx, ...]
        const int layer = ins[1];
        const int begin = ins[3];
        const int end = ins[4];
        const int reduction_block_idx = ins[5];
        if (unsigned(layer) >= unsigned(kLayers) || ins[2] != 0 ||
            begin < 0 || end < begin || end > kHidden / kTile ||
            reduction_block_idx != 0) {
            asm volatile("trap;");
        }
        const int num_tiles = end - begin;
        const bf16 *weights = g.args.o_weights.raw_ptr +
                              (size_t(layer) * kHidden + size_t(begin) * kTile) * kQueryDim;

        // Slot 2: Pre-wait tile-0 weight prefetch + upstream Reduction wait.
        sp.buf.init_leader();
        if (num_tiles > 0) {
            sp.buf.load(sp.stages, 0, weights, kTile * kQueryDim);
        }
        megakernel::await_count(
            g.counter(layer, BARRIER_ROW(Reduction), reduction_block_idx), kQueryHeads);

        // Slot 3: Cooperative activation load into SMEM.
        load_vec_bf16_smem<kQueryDim, Config::NUM_THREADS>(
            sp.act_bf16, g.args.attn_out.raw_ptr);
        __syncthreads();

        // Slot 4 & 5: Double-buffered cp.async.bulk GEMV + BF16-rounded residual add.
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
            const bf16 *tile_w = BulkTiles<kStageBytes, 2>::stage_ptr(sp.stages, stage);
            const float value = dot_bf16_smem<kQueryDim>(
                sp.act_bf16, tile_w + size_t(warp) * kQueryDim);
            if (lane == 0) {
                const int row = (begin + tile) * kTile + warp;
                const bf16 prev = g.residual_input(layer)[row];
                const bf16 proj = __float2bfloat16_rn(value);
                g.args.hidden_states.raw_ptr[row] =
                    __float2bfloat16_rn(__bfloat162float(prev) + __bfloat162float(proj));
            }
            if (tile + 1 < num_tiles) {
                __syncthreads();
            }
        }

        // Slot 6: Fused publish + mandatory mbarrier invalidation.
        __syncthreads();
        if (threadIdx.x == 0) {
            if (num_tiles > 0) {
                megakernel::publish_count_lane(
                    g.counter(layer, BARRIER_ROW(opcode), 0), num_tiles);
            }
            sp.buf.inval_leader();
        }
        __syncthreads();
        return 0;
    }
};

}  // namespace llama1b
