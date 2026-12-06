#pragma once

#include "include/barrier.cuh"
#include "include/gemv/sm80_gemv.cuh"

// ============================================================================
// Opcode 12 — RoutedExpert_UpGate_SiLU
//   ins = [12, layer, expert_slot, start_blk, end_blk,
//          tile_M_gran(1), tile_N_gran(16)]
// ============================================================================

namespace qwen_moe {

template <class Config, class Step>
struct RoutedUpGateOp {
    static constexpr int opcode = RoutedUpGate;
    static constexpr bool publishes_barrier = false;

    static constexpr int kStageBytes = kTile * kHidden * int(sizeof(bf16));  // 64 KiB

    struct alignas(128) scratchpad {
        alignas(128) unsigned char stages[2 * kStageBytes];
        alignas(128) bf16 x_smem[kHidden];
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using Loader = gemv::CpAsyncTiles<kStageBytes, 2, Config::NUM_THREADS>;
        auto &sp = *reinterpret_cast<scratchpad *>(scratch);

        // Slot 1: Parse + bounds validation
        const int layer = ins[1];
        const int expert_slot = ins[2];
        const int start_blk = ins[3];
        const int end_blk = ins[4];
        if (unsigned(layer) >= unsigned(kLayers) ||
            unsigned(expert_slot) >= unsigned(kExpertsPerTok) ||
            start_blk < 0 || end_blk < start_blk || end_blk > kMoeIntermediateBlocks) {
            asm volatile("trap;");
        }

        const int num_tiles = end_blk - start_blk;

        // Slot 2: Wait for Router_SoftmaxTopK, resolve physical expert
        megakernel::await_count(counter(g, layer, RouterTopk, 0), 1);

        const int expert_id = int(g.expert_indices.raw_ptr[expert_slot]);
        if (unsigned(expert_id) >= unsigned(kNumExperts)) {
            asm volatile("trap;");
        }
        const int flat_row = layer * kNumExperts + expert_id;
        const bf16 *gate_base =
            g.expert_gate_up_proj_weights_flat.ptr(0, flat_row, start_blk * kTile, 0);
        const bf16 *up_base =
            g.expert_gate_up_proj_weights_flat.ptr(
                0, flat_row, kMoeIntermediate + start_blk * kTile, 0);

        if (num_tiles > 0) {
            Loader::load(sp.stages, 0, gate_base, kTile * kHidden);
            Loader::load(sp.stages, 1, up_base, kTile * kHidden);
        }

        // Slot 3: Stage normed_hidden_states into SMEM while gate[0]+up[0] stream
        gemv::load_x_to_smem<kHidden>(sp.x_smem, g.normed_hidden_states.raw_ptr);

        // Slot 4 & 5: Double-buffered gate/up GEMV + SiLU(gate) * up
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        bf16 *out_row = g.routed_silu_buffer.ptr(0, 0, expert_slot, 0);

        for (int tile = 0; tile < num_tiles; ++tile) {
            Loader::template wait_pending<1>();
            const bf16 *gate_w = Loader::stage_ptr(sp.stages, 0);
            const float gate_val =
                gemv::dot_smem<kHidden>(gate_w + size_t(warp) * kHidden, sp.x_smem);
            if (tile + 1 < num_tiles) {
                __syncthreads();
                Loader::load(sp.stages, 0, gate_base + size_t(tile + 1) * kTile * kHidden,
                             kTile * kHidden);
                Loader::template wait_pending<1>();
            } else {
                Loader::wait_all();
            }

            const bf16 *up_w = Loader::stage_ptr(sp.stages, 1);
            const float up_val =
                gemv::dot_smem<kHidden>(up_w + size_t(warp) * kHidden, sp.x_smem);
            if (lane == 0) {
                const float g_bf = __bfloat162float(__float2bfloat16_rn(gate_val));
                const float u_bf = __bfloat162float(__float2bfloat16_rn(up_val));
                const float silu = __fdiv_rn(g_bf, 1.0f + expf(-g_bf));
                out_row[(start_blk + tile) * kTile + warp] =
                    __float2bfloat16_rn(silu * u_bf);
            }
            if (tile + 1 < num_tiles) {
                __syncthreads();
                Loader::load(sp.stages, 1, up_base + size_t(tile + 1) * kTile * kHidden,
                             kTile * kHidden);
            }
        }

        // Slot 6: Publish completed routed up/gate tiles
        megakernel::publish_count(counter(g, layer, RoutedUpGate, 0), num_tiles);
        return 0;
    }
};

}  // namespace qwen_moe
