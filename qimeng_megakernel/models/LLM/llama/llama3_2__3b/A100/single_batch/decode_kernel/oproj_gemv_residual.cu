#pragma once

#include "include/gemv/sm80_gemv.cuh"
#include "instruction_list.cuh"

// ============================================================================
// oproj_gemv_residual.cu: Ampere OProj GEMV + residual add for
// Llama-3.2-3B (8-row half-tiles, 48 KiB/stage, 2 stages = 96 KiB).
// ============================================================================

namespace llama3b {

template <class Config, class Step>
struct OProjOp {
    static constexpr int opcode = OProj;
    static constexpr bool publishes_barrier = false;

    static constexpr int kSubTile = 8;
    static constexpr int kHalfK = kQueryDim / 2;                   // 1536
    static constexpr int kStageElems = kSubTile * kQueryDim;       // 24576
    static constexpr int kStageBytes = kStageElems * sizeof(bf16); // 48 KiB
    static constexpr int kStages = 2;

    static_assert(kTile == 2 * kSubTile && Config::NUM_WARPS == kSubTile * 2,
                  "Expected 16 warps = 8 rows x 2 K-halves");

    struct alignas(128) scratchpad {
#if !QIMENG_SM80_GEMV_STREAMING
        alignas(128) unsigned char stages[kStages * kStageBytes];
#endif
        alignas(16) bf16 act_bf16[kQueryDim];
        alignas(16) float row_partials[kSubTile][2];
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using qimeng_megakernel::ampere::gemv::load_vec_bf16_smem;
#if !QIMENG_SM80_GEMV_STREAMING
        using Loader = qimeng_megakernel::ampere::gemv::CpAsyncTiles<
            kStageBytes, kStages, Config::NUM_THREADS>;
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
        const int num_subs = num_tiles * 2;
        const bf16 *weights = g.o_weights.raw_ptr +
                              (size_t(layer) * kHidden + size_t(begin) * kTile) * kQueryDim;

        // Slot 2: Pre-wait subtile-0 weight prefetch + upstream Reduction wait.
#if !QIMENG_SM80_GEMV_STREAMING
        if (num_subs > 0) {
            Loader::load(sp.stages, 0, weights, kStageElems);
        }
#endif
        megakernel::await_count(
            g.counter(layer, BARRIER_ROW(Reduction), reduction_block_idx), kQueryHeads);

        // Slot 3: Cooperative activation load into SMEM.
        load_vec_bf16_smem<kQueryDim, Config::NUM_THREADS>(
            sp.act_bf16, g.attn_out.raw_ptr);
        __syncthreads();

        // Slot 4 & 5: Double-buffered half-tile GEMV + residual add.
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int r_local = warp >> 1;  // 0..7
        const int kh = warp & 1;        // 0..1

        for (int sub = 0; sub < num_subs; ++sub) {
#if !QIMENG_SM80_GEMV_STREAMING
            const int stage = sub & 1;
            if (sub + 1 < num_subs) {
                Loader::load(sp.stages, (sub + 1) & 1,
                             weights + size_t(sub + 1) * kStageElems,
                             kStageElems);
                Loader::template wait_pending<1>();
            } else {
                Loader::wait_all();
            }
            const bf16 *sub_w = Loader::stage_ptr(sp.stages, stage);
            const float partial = dot_bf16_smem<kHalfK>(
                sp.act_bf16 + kh * kHalfK,
                sub_w + size_t(r_local) * kQueryDim + kh * kHalfK);
#else
            const bf16 *sub_w = weights + size_t(sub) * kStageElems;
            const float partial = dot_bf16_gmem_cs<kHalfK>(
                sp.act_bf16 + kh * kHalfK,
                sub_w + size_t(r_local) * kQueryDim + kh * kHalfK);
#endif
            if (lane == 0) {
                sp.row_partials[r_local][kh] = partial;
            }
            __syncthreads();

            if (threadIdx.x < kSubTile) {
                const int r8 = threadIdx.x;
                const float value = sp.row_partials[r8][0] + sp.row_partials[r8][1];
                const int row = begin * kTile + sub * kSubTile + r8;
                const bf16 prev = g.hidden_states.raw_ptr[row];
                const bf16 proj = __float2bfloat16_rn(value);
                g.hidden_states.raw_ptr[row] =
                    __float2bfloat16_rn(__bfloat162float(prev) + __bfloat162float(proj));
            }
        }

        // Slot 6: Publish completion.
        megakernel::publish_count(g.counter(layer, BARRIER_ROW(opcode), 0), num_tiles);
        return 0;
    }
};

}  // namespace llama3b
