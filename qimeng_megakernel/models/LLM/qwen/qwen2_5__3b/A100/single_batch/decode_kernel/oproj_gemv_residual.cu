#pragma once

#include "include/barrier.cuh"
#include "include/gemv/sm80_gemv.cuh"

// ============================================================================
// oproj_gemv_residual.cu: O-projection cp.async GEMV + direct BF16 residual add.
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
    };

    static_assert(sizeof(scratchpad) <= size_t(Config::DYNAMIC_SHARED_MEMORY),
                  "OProjGemvResidualOp scratchpad exceeds DYNAMIC_SHARED_MEMORY budget");

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using Loader = qimeng_megakernel::ampere::gemv::CpAsyncTiles<kStageBytes, 2, Config::NUM_THREADS>;
        using qimeng_megakernel::ampere::gemv::dot_warp;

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
        if (num_tiles > 0) {
            Loader::load(sp.stages, 0, weights, kTile * kQueryDim);
        }
        megakernel::await_count(g.counter(layer, BARRIER_ROW(Reduction), 0), kQueryHeads);

        // Slot 3: Stage attention output vector into SMEM for bank-free broadcast dot.
        reinterpret_cast<uint2 *>(sp.act_smem)[threadIdx.x] =
            reinterpret_cast<const uint2 *>(g.attn_out.raw_ptr)[threadIdx.x];
        __syncthreads();

        // Slot 4 & 5: Double-buffered cp.async GEMV + direct residual add
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        for (int tile = 0; tile < num_tiles; ++tile) {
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

        // Slot 6: Publish completion
        megakernel::publish_count(g.counter(layer, BARRIER_ROW(opcode), 0), num_tiles);
        return 0;
    }
};

}  // namespace qwen25
