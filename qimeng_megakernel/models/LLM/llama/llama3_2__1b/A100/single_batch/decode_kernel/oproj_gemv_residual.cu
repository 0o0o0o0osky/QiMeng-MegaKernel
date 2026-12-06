#pragma once

#include "include/gemv/sm80_gemv.cuh"
#include "instruction_list.cuh"

// ============================================================================
// oproj_gemv_residual.cu: Ampere OProj GEMV + residual add for
// Llama-3.2-1B.
// ============================================================================

namespace llama1b {

template <class Config, class Step>
struct OProjOp {
    static constexpr int opcode = OProj;
    static constexpr bool publishes_barrier = false;

    static constexpr int kStageBytes = kTile * kQueryDim * sizeof(bf16);  // 64 KiB

    struct alignas(128) scratchpad {
#if !QIMENG_SM80_GEMV_STREAMING
        alignas(128) unsigned char stages[2 * kStageBytes];
#endif
        alignas(16) bf16 act_bf16[kQueryDim];
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using qimeng_megakernel::ampere::gemv::load_vec_bf16_smem;
#if !QIMENG_SM80_GEMV_STREAMING
        using Loader = qimeng_megakernel::ampere::gemv::CpAsyncTiles<kStageBytes, 2, Config::NUM_THREADS>;
        using qimeng_megakernel::ampere::gemv::dot_bf16_smem;
#else
        using qimeng_megakernel::ampere::gemv::dot_bf16_gmem_cs;
#endif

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
        const bf16 *weights = g.o_weights.raw_ptr +
                              (size_t(layer) * kHidden + size_t(begin) * kTile) * kQueryDim;

        // Slot 2: Pre-wait tile-0 weight prefetch + upstream Reduction wait.
#if !QIMENG_SM80_GEMV_STREAMING
        if (num_tiles > 0) {
            Loader::load(sp.stages, 0, weights, kTile * kQueryDim);
        }
#endif
        megakernel::await_count(
            g.counter(layer, BARRIER_ROW(Reduction), reduction_block_idx), kQueryHeads);

        // Slot 3: Cooperative activation load into SMEM.
        load_vec_bf16_smem<kQueryDim, Config::NUM_THREADS>(
            sp.act_bf16, g.attn_out.raw_ptr);
        __syncthreads();

        // Slot 4 & 5: GEMV + BF16-rounded residual add.
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;

        for (int tile = 0; tile < num_tiles; ++tile) {
#if !QIMENG_SM80_GEMV_STREAMING
            const int stage = tile & 1;
            if (tile + 1 < num_tiles) {
                Loader::load(sp.stages, (tile + 1) & 1,
                             weights + size_t(tile + 1) * kTile * kQueryDim,
                             kTile * kQueryDim);
                Loader::template wait_pending<1>();
            } else {
                Loader::wait_all();
            }
            const bf16 *tile_w = Loader::stage_ptr(sp.stages, stage);
            const float value = dot_bf16_smem<kQueryDim>(
                sp.act_bf16, tile_w + size_t(warp) * kQueryDim);
#else
            const bf16 *tile_w = weights + size_t(tile) * kTile * kQueryDim;
            const float value = dot_bf16_gmem_cs<kQueryDim>(
                sp.act_bf16, tile_w + size_t(warp) * kQueryDim);
#endif
            if (lane == 0) {
                const int row = (begin + tile) * kTile + warp;
                const bf16 prev = g.hidden_states.raw_ptr[row];
                const bf16 proj = __float2bfloat16_rn(value);
                g.hidden_states.raw_ptr[row] =
                    __float2bfloat16_rn(__bfloat162float(prev) + __bfloat162float(proj));
            }
#if !QIMENG_SM80_GEMV_STREAMING
            if (tile + 1 < num_tiles) {
                __syncthreads();
            }
#endif
        }

        // Slot 6: Publish completed OProj tiles.
        if (num_tiles > 0) {
            megakernel::publish_count(
                g.counter(layer, BARRIER_ROW(opcode), 0), num_tiles);
        }
        return 0;
    }
};

}  // namespace llama1b
