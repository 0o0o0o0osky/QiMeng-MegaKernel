#pragma once

#include "include/gemv/bulk_gemv.cuh"
#include "instruction_list.cuh"

// ============================================================================
// rms_qkv_gemv_rope.cu: Hopper RMSNorm + 2-stage QKV bulk GEMV +
// interleaved RoPE + KV cache append for Llama-3.2-1B.
// ============================================================================

namespace llama1b {

template <class Config, class Step>
struct RmsQkvRopeOp {
    static constexpr int opcode = Qkv;
    static constexpr bool publishes_barrier = false;

    static constexpr int kStageBytes = kTile * kHidden * sizeof(bf16);           // 64 KiB
    static constexpr int kKBlkStart = kQueryDim / kTile;                         // 128
    static constexpr int kVBlkStart = (kQueryDim + kKVHeads * kHeadDim) / kTile; // 160

    struct alignas(128) scratchpad {
        alignas(128) unsigned char stages[2 * kStageBytes];
        alignas(16) bf16 act_bf16[kHidden];
        alignas(16) bf16 rope_cos[kHeadDim];
        alignas(16) bf16 rope_sin[kHeadDim];
        alignas(16) float rms_partials[Config::NUM_WARPS];
        alignas(16) bf16 row_vals[2][kTile];
        qimeng_megakernel::hopper::gemv::BulkTiles<kStageBytes, 2> buf;
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using qimeng_megakernel::hopper::gemv::BulkTiles;
        using qimeng_megakernel::hopper::gemv::dot_bf16_smem;
        using qimeng_megakernel::hopper::gemv::load_vec_bf16_smem;
        using qimeng_megakernel::hopper::gemv::rmsnorm_inplace_smem;

        auto &sp = *reinterpret_cast<scratchpad *>(scratch);

        // Slot 1: Parse & bounds validation.
        // [opcode, layer_idx, tile_M_idx, tile_N_start_idx, tile_N_end_idx, ...]
        const int layer = ins[1];
        const int begin = ins[3];
        const int end = ins[4];
        if (unsigned(layer) >= unsigned(kLayers) || ins[2] != 0 ||
            begin < 0 || end < begin || end > kQkvDim / kTile) {
            asm volatile("trap;");
        }
        const int num_tiles = end - begin;
        const bf16 *weights = g.args.qkv_weights.raw_ptr +
                              (size_t(layer) * kQkvDim + size_t(begin) * kTile) * kHidden;

        // Slot 2: Pre-wait weight (tile 0) / norm / RoPE preload + upstream wait.
        sp.buf.init_leader();
        if (num_tiles > 0) {
            sp.buf.load(sp.stages, 0, weights, kTile * kHidden);
        }
        load_vec_bf16_smem<kHidden, Config::NUM_THREADS>(
            sp.act_bf16, g.args.attn_norm_weights.raw_ptr + size_t(layer) * kHidden);
        if (threadIdx.x < kHeadDim) {
            sp.rope_cos[threadIdx.x] =
                __float2bfloat16_rn(g.args.rope_cos.raw_ptr[size_t(g.pos_id) * kHeadDim + threadIdx.x]);
        } else if (threadIdx.x < 2 * kHeadDim) {
            const int d = threadIdx.x - kHeadDim;
            sp.rope_sin[d] = g.args.rope_sin.raw_ptr[size_t(g.pos_id) * kHeadDim + d];
        }

        if (layer > 0) {
            megakernel::await_count(
                g.counter(layer - 1, BARRIER_ROW(DownProj), 0), kDownProjBarrierCount);
        } else {
            __syncthreads();
        }

        // Slot 3: Pre-Fusion (cooperative in-place RMSNorm in SMEM).
        rmsnorm_inplace_smem<kHidden, Config::NUM_THREADS>(
            sp.act_bf16, g.residual_input(layer), sp.rms_partials, g.args.rms_norm_eps);

        // Slot 4 & 5: Double-buffered cp.async.bulk GEMV + interleaved RoPE + store.
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;

        for (int tile = 0; tile < num_tiles; ++tile) {
            const int stage = tile & 1;
            const int phase = (tile >> 1) & 1;

            if (tile + 1 < num_tiles) {
                sp.buf.load(sp.stages, (tile + 1) & 1,
                            weights + size_t(tile + 1) * kTile * kHidden,
                            kTile * kHidden);
            }

            sp.buf.wait(stage, phase);
            const bf16 *tile_w = BulkTiles<kStageBytes, 2>::stage_ptr(sp.stages, stage);
            const float value = dot_bf16_smem<kHidden>(
                sp.act_bf16, tile_w + size_t(warp) * kHidden);
            if (lane == 0) {
                sp.row_vals[stage][warp] = __float2bfloat16_rn(value);
            }
            // Dual-purpose sync: publishes row_vals[stage] for interleaved RoPE AND
            // ensures all warps finished reading `tile_w` before stage reuse at tile+2.
            __syncthreads();

            if (threadIdx.x < kTile) {
                const int r = threadIdx.x;
                const int block = begin + tile;
                bf16 out_bf = sp.row_vals[stage][r];
                if (block < kVBlkStart) {
                    const int dim = (block % kTilesPerHead) * kTile + r;
                    const bf16 pair = sp.row_vals[stage][r ^ 1];
                    const bf16 rotated = (r & 1) ? pair : __hneg(pair);
                    // Match HF BF16 at the projection and both RoPE multiply boundaries.
                    out_bf = __hadd(__hmul_rn(out_bf, sp.rope_cos[dim]),
                                   __hmul_rn(rotated, sp.rope_sin[dim]));
                }
                if (block < kKBlkStart) {
                    g.args.q_post_rope.raw_ptr[block * kTile + r] = out_bf;
                } else if (block < kVBlkStart) {
                    const int base = (block - kKBlkStart) * kTile + r;
                    *g.args.k_cache.ptr(layer, g.pos_id, base / kHeadDim, base % kHeadDim) = out_bf;
                } else {
                    const int base = (block - kVBlkStart) * kTile + r;
                    *g.args.v_cache.ptr(layer, g.pos_id, base / kHeadDim, base % kHeadDim) = out_bf;
                }
            }
        }

        // Slot 6: Fused per-head publish + mandatory mbarrier invalidation.
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int blk = begin; blk < end;) {
                const int head = blk / kTilesPerHead;
                const int stop = min(end, (head + 1) * kTilesPerHead);
                megakernel::publish_count_lane(
                    g.counter(layer, BARRIER_ROW(opcode), head), stop - blk);
                blk = stop;
            }
            sp.buf.inval_leader();
        }
        __syncthreads();
        return 0;
    }
};

}  // namespace llama1b
