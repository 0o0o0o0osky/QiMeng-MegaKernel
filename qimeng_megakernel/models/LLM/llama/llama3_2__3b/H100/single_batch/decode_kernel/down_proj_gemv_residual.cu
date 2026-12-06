#pragma once

#include "include/gemv/bulk_gemv.cuh"
#include "instruction_list.cuh"

// ============================================================================
// down_proj_gemv_residual.cu: Hopper deterministic 4-way FP32
// Split-K DownProj bulk GEMV + fixed-order residual commit for Llama-3.2-3B.
//
// Zero BF16 atomicAdd: each split writes disjoint FP32 partials to
// `down_partials[split, row]`; the last arriving split (detected via
// `atom.acq_rel.gpu.global.inc.u32` wrapping 3 -> 0) reduces `p0+p1+p2+p3`
// in fixed order, adds the residual, and publishes committed tiles to slot 0.
// ============================================================================

namespace llama3b {

template <class Config, class Step>
struct DownProjOp {
    static constexpr int opcode = DownProj;
    static constexpr bool publishes_barrier = false;

    static constexpr int kStageBytes = kTile * kDownSplitK * sizeof(bf16);  // 64 KiB

    struct alignas(128) scratchpad {
        alignas(128) unsigned char stages[2 * kStageBytes];
        alignas(16) bf16 act_bf16[kDownSplitK];
        unsigned arrived;
        qimeng_megakernel::hopper::gemv::UnhintedBulkTiles<kStageBytes> buf;
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
using qimeng_megakernel::hopper::gemv::UnhintedBulkTiles;
        using qimeng_megakernel::hopper::gemv::dot_bf16_smem;
        using qimeng_megakernel::hopper::gemv::load_vec_bf16_smem;

        auto &sp = *reinterpret_cast<scratchpad *>(scratch);

        // Slot 1: Parse & bounds validation.
        // [opcode, layer, tile_M, tile_N_start, tile_N_end, split_K_idx, reduction_group_idx, ...]
        const int layer = ins[1];
        const int begin = ins[3];
        const int end = ins[4];
        const int split = ins[5];
        const int group_slot = 1 + ins[6];
        if (unsigned(layer) >= unsigned(kLayers) || ins[2] != 0 ||
            begin < 0 || end < begin || end > kHidden / kTile ||
            unsigned(split) >= unsigned(kDownSplits) ||
            group_slot < 1 || group_slot >= kBarrierSlots) {
            asm volatile("trap;");
        }
        const int num_tiles = end - begin;
        const size_t k_offset = size_t(split) * kDownSplitK;
        const bf16 *layer_weights =
            g.down_weights.raw_ptr + size_t(layer) * kHidden * kIntermediate + k_offset;

        auto load_tile = [&](int stage, int tile_idx) {
            if (threadIdx.x != 0) {
                return;
            }
            const bf16 *row_base =
                layer_weights + size_t(begin + tile_idx) * kTile * kIntermediate;
#pragma unroll
            for (int r = 0; r < kTile; ++r) {
                sp.buf.copy(sp.stages, stage, r * kDownSplitK,
                            row_base + size_t(r) * kIntermediate, kDownSplitK);
            }
            sp.buf.expect(stage, kTile * kDownSplitK);
        };

        // Slot 2: Pre-wait tile-0 weight prefetch + UpGate bucket wait.
        sp.buf.init();
        if (num_tiles > 0) {
            load_tile(0, 0);
        }
        megakernel::await_count(
            g.counter(layer, BARRIER_ROW(UpGate), split), kUpGateBucketTiles);

        // Slot 3: Cooperative load of this split's 2048-elem SiLU activation slice.
        load_vec_bf16_smem<kDownSplitK, Config::NUM_THREADS>(
            sp.act_bf16, g.silu_out.raw_ptr + k_offset);
        __syncthreads();

        // Slot 4 & 5a: Double-buffered cp.async.bulk GEMV -> disjoint FP32 partials.
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        float *partial_dst = g.down_partials.raw_ptr + size_t(split) * kHidden;

        for (int tile = 0; tile < num_tiles; ++tile) {
            const int stage = tile & 1;
            const int phase = (tile >> 1) & 1;

            if (tile + 1 < num_tiles) {
                load_tile((tile + 1) & 1, tile + 1);
            }

            sp.buf.wait(stage, phase);
            const bf16 *tile_w = UnhintedBulkTiles<kStageBytes>::stage_ptr(sp.stages, stage);
            const float value = dot_bf16_smem<kDownSplitK>(
                sp.act_bf16, tile_w + size_t(warp) * kDownSplitK);
            if (lane == 0) {
                partial_dst[(begin + tile) * kTile + warp] = value;
            }
            if (tile + 1 < num_tiles) {
                __syncthreads();
            }
        }

        // Slot 5b & 6: Last-arriving split reduces all 4 FP32 partials in fixed order,
        // commits residual into hidden_states, and publishes committed tiles to slot 0.
        if (num_tiles > 0) {
            __syncthreads();
            if (threadIdx.x == 0) {
                unsigned arrived = 0;
                unsigned *counter = g.counter(layer, BARRIER_ROW(opcode), group_slot);
                asm volatile("atom.acq_rel.gpu.global.inc.u32 %0, [%1], %2;"
                             : "=r"(arrived) : "l"(counter), "r"(kDownSplits - 1) : "memory");
                sp.arrived = arrived;
            }
            __syncthreads();

            if (sp.arrived == unsigned(kDownSplits - 1)) {
                const int start_row = begin * kTile;
                const int total_rows = num_tiles * kTile;
                for (int off = threadIdx.x; off < total_rows; off += Config::NUM_THREADS) {
                    const int row = start_row + off;
                    float sum = g.down_partials.raw_ptr[size_t(0) * kHidden + row] +
                                g.down_partials.raw_ptr[size_t(1) * kHidden + row];
                    sum += g.down_partials.raw_ptr[size_t(2) * kHidden + row];
                    sum += g.down_partials.raw_ptr[size_t(3) * kHidden + row];
                    const bf16 prev = g.hidden_states.raw_ptr[row];
                    g.hidden_states.raw_ptr[row] =
                        __float2bfloat16_rn(__bfloat162float(prev) + sum);
                }
                megakernel::publish_count(
                    g.counter(layer, BARRIER_ROW(opcode), 0), num_tiles);
            }
        }

        // Mandatory mbarrier invalidation on ALL exit paths.
        sp.buf.inval();
        return 0;
    }
};

}  // namespace llama3b
