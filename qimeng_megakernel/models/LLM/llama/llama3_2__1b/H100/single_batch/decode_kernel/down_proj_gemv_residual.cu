#pragma once

#include "include/gemv/bulk_gemv.cuh"
#include "instruction_list.cuh"

// ============================================================================
// down_proj_gemv_residual.cu: Hopper 100% bit-deterministic Full-K
// per-CTA DownProj bulk GEMV + FP32 residual commit across all 4 UpGate
// buckets for Llama-3.2-1B (contiguous 4x8192 64 KiB bulk loads, zero atomicAdd).
// ============================================================================

namespace llama1b {

template <class Config, class Step>
struct DownProjOp {
    static constexpr int opcode = DownProj;
    static constexpr bool publishes_barrier = false;

    static constexpr int kRowsPerGroup = 4;
    static constexpr int kGroupsPerTile = kTile / kRowsPerGroup;                   // 4
    static constexpr int kWarpsPerRow = Config::NUM_WARPS / kRowsPerGroup;         // 4
    static constexpr int kStageElems = kRowsPerGroup * kIntermediate;              // 32768
    static constexpr int kStageBytes = kStageElems * sizeof(bf16);                 // 64 KiB
    static constexpr int kStages = 3;

    static_assert(kWarpsPerRow == kUpGateBuckets &&
                      kIntermediate == kWarpsPerRow * kUpGateBucketSize,
                  "Expected 4 warps per row matching 4 x 2048 K chunks");

    struct alignas(128) scratchpad {
        alignas(128) unsigned char stages[kStages * kStageBytes];
        alignas(16) bf16 act_bf16[kIntermediate];
        alignas(16) float row_partials[kStages][kRowsPerGroup][kWarpsPerRow];
        qimeng_megakernel::hopper::gemv::BulkTiles<kStageBytes, kStages> buf;
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using qimeng_megakernel::hopper::gemv::BulkTiles;
        using qimeng_megakernel::hopper::gemv::dot_bf16_smem;
        using qimeng_megakernel::hopper::gemv::load_vec_bf16_smem;

        auto &sp = *reinterpret_cast<scratchpad *>(scratch);

        // Slot 1: Parse & bounds validation.
        // [opcode, layer_idx, tile_M_idx, tile_N_start_idx, tile_N_end_idx, ...]
        const int layer = ins[1];
        const int begin = ins[3];
        const int end = ins[4];
        if (unsigned(layer) >= unsigned(kLayers) || ins[2] != 0 ||
            begin < 0 || end < begin || end > kHidden / kTile) {
            asm volatile("trap;");
        }
        const int num_tiles = end - begin;
        const int total_grps = num_tiles * kGroupsPerTile;
        const bf16 *weights =
            g.args.down_weights.raw_ptr +
            (size_t(layer) * kHidden + size_t(begin) * kTile) * kIntermediate;

        // Slot 2: Pre-wait contiguous 64 KiB weight prefetch (groups 0 & 1) +
        // parallel acquire across all 4 UpGate buckets.
        sp.buf.init_leader();
        if (total_grps > 0) {
            sp.buf.load(sp.stages, 0, weights, kStageElems);
            if (total_grps > 1) {
                sp.buf.load(sp.stages, 1, weights + size_t(1) * kStageElems, kStageElems);
            }

            if (threadIdx.x < kUpGateBuckets) {
                megakernel::acquire_count(
                    g.counter(layer, BARRIER_ROW(UpGate), threadIdx.x),
                    unsigned(kUpGateBucketTiles));
            }
            __syncthreads();

            // Slot 3: Cooperative load of full 8192-elem SiLU activation vector.
            load_vec_bf16_smem<kIntermediate, Config::NUM_THREADS>(
                sp.act_bf16, g.args.silu_out.raw_ptr);
            __syncthreads();

            // Slot 4 & 5: Zero-division 3-stage contiguous 4x8192 bulk GEMV +
            // fixed-order FP32 reduction & residual commit.
            const int warp = threadIdx.x >> 5;
            const int lane = threadIdx.x & 31;
            const int r_local = warp >> 2;  // 0..3
            const int k_chunk = warp & 3;   // 0..3
            const bf16 *act_slice = sp.act_bf16 + size_t(k_chunk) * kUpGateBucketSize;
            const size_t w_warp_off =
                size_t(r_local) * kIntermediate + size_t(k_chunk) * kUpGateBucketSize;

            int st = 0;
            int ph = 0;
            int pf_st = 2;

            for (int grp = 0; grp < total_grps; ++grp) {
                if (grp + 2 < total_grps) {
                    sp.buf.load(sp.stages, pf_st,
                                weights + size_t(grp + 2) * kStageElems,
                                kStageElems);
                    if (++pf_st == kStages) {
                        pf_st = 0;
                    }
                }

                sp.buf.wait(st, ph);
                const bf16 *grp_w = BulkTiles<kStageBytes, kStages>::stage_ptr(
                    sp.stages, st);
                const float partial = dot_bf16_smem<kUpGateBucketSize>(
                    act_slice, grp_w + w_warp_off);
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
                    const int row = begin * kTile + grp * kRowsPerGroup + r;
                    const float prev = __bfloat162float(g.args.hidden_states.raw_ptr[row]);
                    g.args.hidden_states.raw_ptr[row] = __float2bfloat16_rn(prev + sum);
                }
                if (++st == kStages) {
                    st = 0;
                    ph ^= 1;
                }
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
