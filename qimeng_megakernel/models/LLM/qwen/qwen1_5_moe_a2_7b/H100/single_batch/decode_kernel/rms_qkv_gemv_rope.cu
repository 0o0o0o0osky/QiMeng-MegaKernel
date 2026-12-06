#pragma once

#include "include/barrier.cuh"
#include "include/gemv/bulk_gemv.cuh"

// ============================================================================
// Opcode 1 — RMS_QKVProj_GEMV_RoPE
//   ins = [1, layer, tile_M(0), start_blk, end_blk, tile_M_gran(1), tile_N_gran(16)]
// ============================================================================

namespace qwen_moe {

template <class Config, class Step>
struct RmsQkvRopeOp {
    static constexpr int opcode = Qkv;
    static constexpr bool publishes_barrier = false;

    static constexpr int kStageBytes = kTile * kHidden * int(sizeof(bf16));   // 64 KiB
    static constexpr int kKBlkStart = kQueryHeads * kBlocksPerHead;           // 128
    static constexpr int kVBlkStart = kKBlkStart + kKVHeads * kBlocksPerHead; // 256

    struct alignas(128) scratchpad {
        alignas(128) unsigned char stages[2 * kStageBytes];
        alignas(128) bf16 x_smem[kHidden];
        gemv::BulkTiles<kStageBytes> buf;
        alignas(16) float tile_buf[kWarps];
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        auto &sp = *reinterpret_cast<scratchpad *>(scratch);

        // Slot 1: Parse + bounds validation
        const int layer = ins[1];
        const int start_blk = ins[3];
        const int end_blk = ins[4];
        if (unsigned(layer) >= unsigned(kLayers) || ins[2] != 0 ||
            start_blk < 0 || end_blk < start_blk || end_blk > kQkvBlocks) {
            asm volatile("trap;");
        }

        const int num_tiles = end_blk - start_blk;
        const bf16 *weights = g.qkv_weights.ptr(0, layer, start_blk * kTile, 0);

        // Slot 2: Dual-stage pre-wait weight prefetch + Cross-SM dependency wait
        sp.buf.init_no_sync();
        if (num_tiles > 0) {
            sp.buf.load(sp.stages, 0, weights, kTile * kHidden);
        }
        if (num_tiles > 1) {
            sp.buf.load(sp.stages, 1, weights + size_t(kTile * kHidden), kTile * kHidden);
        }
        if (layer > 0) {
            megakernel::await_count(counter(g, layer - 1, MoeCombine, 0), kHiddenBlocks);
        } else if constexpr (Step::fused_greedy) {
            megakernel::await_count(g.counter(0, BARRIER_ROW(LmHead), BAR_EMBED), 1);
        }

        // Slot 3: Cooperative BF16 two-step RMSNorm into SMEM (syncs CTA before wait)
        gemv::normalize_x_to_smem<kHidden, kThreads>(
            sp.x_smem, sp.tile_buf, g.hidden_states.raw_ptr,
            g.attn_norm_weights.ptr(0, 0, layer, 0), g.rms_norm_eps);

        // Slot 4 & 5: Double-buffered bulk GEMV + bias + interleaved RoPE + store
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const bf16 *bias_row = g.qkv_bias.ptr(0, 0, layer, 0);
        const float *cos_row = g.rope_cos.ptr(0, 0, g.pos_id, 0);
        const float *sin_row = g.rope_sin.ptr(0, 0, g.pos_id, 0);

        for (int tile = 0; tile < num_tiles; ++tile) {
            const int stage = tile & 1;
            const int phase = (tile >> 1) & 1;
            const int blk = start_blk + tile;

            sp.buf.wait(stage, phase);
            const bf16 *tile_w = gemv::BulkTiles<kStageBytes>::stage_ptr(sp.stages, stage);
            const float dot_val = gemv::dot_smem<kHidden>(tile_w + size_t(warp) * kHidden, sp.x_smem);
            if (lane == 0) {
                const int global_row = blk * kTile + warp;
                // Match HF F.linear(x, W, b) in BF16: add bias in FP32, round once to BF16.
                const bf16 biased =
                    __float2bfloat16_rn(dot_val + __bfloat162float(bias_row[global_row]));
                sp.tile_buf[warp] = __bfloat162float(biased);
            }
            __syncthreads();

            if (tile + 2 < num_tiles) {
                sp.buf.load(sp.stages, stage,
                            weights + size_t(tile + 2) * kTile * kHidden,
                            kTile * kHidden);
            }

            if (tid < kTile) {
                const float xv = sp.tile_buf[tid];
                if (blk < kVBlkStart) {
                    const float pair_val = sp.tile_buf[tid ^ 1];
                    const int rope_col = (blk % kBlocksPerHead) * kTile + tid;
                    const float c = cos_row[rope_col];
                    const float s = sin_row[rope_col];
                    const float rot = (tid & 1) ? fmaf(pair_val, s, xv * c)
                                                : fmaf(-pair_val, s, xv * c);
                    const bf16 out_bf = __float2bfloat16_rn(rot);
                    if (blk < kKBlkStart) {
                        g.q_post_rope.raw_ptr[blk * kTile + tid] = out_bf;
                    } else {
                        const int b = blk - kKBlkStart;
                        g.k_cache.ptr(layer, g.pos_id, b / kBlocksPerHead,
                                      (b % kBlocksPerHead) * kTile + tid)[0] = out_bf;
                    }
                } else {
                    const int b = blk - kVBlkStart;
                    g.v_cache.ptr(layer, g.pos_id, b / kBlocksPerHead,
                                  (b % kBlocksPerHead) * kTile + tid)[0] =
                        __float2bfloat16_rn(xv);
                }
            }
            __syncthreads();
            if (tid == 0) {
                megakernel::publish_count_lane(counter(g, layer, Qkv, blk / kBlocksPerHead), 1);
            }
        }

        // Slot 6: Mandatory mbarrier.inval (per-tile signals already published)
        sp.buf.inval_after_sync();
        return 0;
    }
};

}  // namespace qwen_moe
