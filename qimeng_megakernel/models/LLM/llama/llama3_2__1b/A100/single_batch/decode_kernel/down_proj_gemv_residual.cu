#pragma once

#include "include/gemv/sm80_gemv.cuh"
#include "instruction_list.cuh"

// ============================================================================
// down_proj_gemv_residual.cu: Ampere 100% bit-deterministic Full-K
// per-CTA DownProj GEMV + FP32 residual commit across all 4 UpGate buckets for
// Llama-3.2-1B (contiguous 4x8192 64 KiB loads, zero atomicAdd).
// ============================================================================

namespace llama1b {

template <class Config, class Step>
struct DownProjOp {
    static constexpr int opcode = DownProj;
    static constexpr bool publishes_barrier = false;

    static constexpr int kRowsPerGroup = kDownProjTile;                            // 4
    static constexpr int kWarpsPerRow = Config::NUM_WARPS / kRowsPerGroup;         // 4
    static constexpr int kStageElems = kRowsPerGroup * kIntermediate;              // 32768
    static constexpr int kStageBytes = kStageElems * sizeof(bf16);                 // 64 KiB
    static constexpr int kStages = 2;

    static_assert(kWarpsPerRow == kUpGateBuckets &&
                      kIntermediate == kWarpsPerRow * kUpGateBucketSize,
                  "Expected 4 warps per row matching 4 x 2048 K chunks");

    struct alignas(128) scratchpad {
#if !QIMENG_SM80_GEMV_STREAMING
        alignas(128) unsigned char stages[kStages * kStageBytes];
#endif
        alignas(16) bf16 act_bf16[kIntermediate];
        alignas(16) float row_partials[kStages][kRowsPerGroup][kWarpsPerRow];
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using qimeng_megakernel::ampere::gemv::load_vec_bf16_smem;
#if !QIMENG_SM80_GEMV_STREAMING
        using Loader = qimeng_megakernel::ampere::gemv::CpAsyncTiles<kStageBytes, kStages, Config::NUM_THREADS>;
        using qimeng_megakernel::ampere::gemv::dot_bf16_smem;
#else
        using qimeng_megakernel::ampere::gemv::dot_bf16_gmem_cs;
#endif

        auto &sp = *reinterpret_cast<scratchpad *>(scratch);

        // Slot 1: Parse & bounds validation.
        // [opcode, layer_idx, tile_M_idx, tile_N_start_idx, tile_N_end_idx, ...]
        const int layer = ins[1];
        const int begin = ins[3];
        const int end = ins[4];
        if (unsigned(layer) >= unsigned(kLayers) || ins[2] != 0 ||
            begin < 0 || end < begin || end > kDownProjBarrierCount) {
            asm volatile("trap;");
        }
        const int total_grps = end - begin;
        const bf16 *weights =
            g.down_weights.raw_ptr +
            (size_t(layer) * kHidden + size_t(begin) * kRowsPerGroup) * kIntermediate;

        // Slot 2: Pre-wait contiguous 64 KiB weight prefetch (group 0) +
        // parallel acquire across all 4 UpGate buckets.
        if (total_grps > 0) {
#if !QIMENG_SM80_GEMV_STREAMING
            Loader::load(sp.stages, 0, weights, kStageElems);
#endif
            if (threadIdx.x < kUpGateBuckets) {
                megakernel::acquire_count(
                    g.counter(layer, BARRIER_ROW(UpGate), threadIdx.x),
                    unsigned(kUpGateBucketTiles));
            }
            __syncthreads();

            // Slot 3: Cooperative load of full 8192-elem SiLU activation vector.
            load_vec_bf16_smem<kIntermediate, Config::NUM_THREADS>(
                sp.act_bf16, g.silu_out.raw_ptr);
            __syncthreads();

            // Slot 4 & 5: Contiguous 4x8192 GEMV + fixed-order FP32 reduction & residual commit.
            const int warp = threadIdx.x >> 5;
            const int lane = threadIdx.x & 31;
            const int r_local = warp >> 2;  // 0..3
            const int k_chunk = warp & 3;   // 0..3
            const bf16 *act_slice = sp.act_bf16 + size_t(k_chunk) * kUpGateBucketSize;
            const size_t w_warp_off =
                size_t(r_local) * kIntermediate + size_t(k_chunk) * kUpGateBucketSize;

            for (int grp = 0; grp < total_grps; ++grp) {
                const int st = grp & 1;
#if !QIMENG_SM80_GEMV_STREAMING
                if (grp + 1 < total_grps) {
                    Loader::load(sp.stages, (grp + 1) & 1,
                                 weights + size_t(grp + 1) * kStageElems,
                                 kStageElems);
                    Loader::template wait_pending<1>();
                } else {
                    Loader::wait_all();
                }
                const bf16 *grp_w = Loader::stage_ptr(sp.stages, st);
                const float partial = dot_bf16_smem<kUpGateBucketSize>(
                    act_slice, grp_w + w_warp_off);
#else
                const bf16 *grp_w = weights + size_t(grp) * kStageElems;
                const float partial = dot_bf16_gmem_cs<kUpGateBucketSize>(
                    act_slice, grp_w + w_warp_off);
#endif
                if (lane == 0) {
                    sp.row_partials[st][r_local][k_chunk] = partial;
                }
                // Dual-purpose sync: publishes row_partials[st] AND releases stage for reuse.
                __syncthreads();

                if (threadIdx.x < kRowsPerGroup) {
                    const int r = threadIdx.x;
                    const float sum =
                        (sp.row_partials[st][r][0] + sp.row_partials[st][r][1]) +
                        (sp.row_partials[st][r][2] + sp.row_partials[st][r][3]);
                    const int row = (begin + grp) * kRowsPerGroup + r;
                    const float prev = __bfloat162float(g.hidden_states.raw_ptr[row]);
                    g.hidden_states.raw_ptr[row] = __float2bfloat16_rn(prev + sum);
                }
            }
        }

        // Slot 6: Publish completed DownProj 4-row groups.
        if (total_grps > 0) {
            megakernel::publish_count(
                g.counter(layer, BARRIER_ROW(opcode), 0), total_grps);
        }
        return 0;
    }
};

}  // namespace llama1b
