#pragma once

#include "include/barrier.cuh"
#include "include/gemv/bulk_gemv.cuh"

// ============================================================================
// rms_qkv_gemv_rope.cu: Fused RMSNorm + QKV GEMV + QKV bias + interleaved RoPE
// + KV cache append for Qwen2.5-3B H100 single-batch decode.
// ============================================================================

namespace qwen25 {

template <class Config, class Step>
struct RmsQkvGemvRopeOp {
    static constexpr int opcode = Qkv;
    static constexpr bool publishes_barrier = false;

    static constexpr int kStageBytes = kTile * kHidden * sizeof(bf16);
    static_assert(Config::NUM_WARPS == kTile, "1 warp per output row");

    struct alignas(128) scratchpad {
        alignas(128) unsigned char stages[2 * kStageBytes];
        alignas(16) bf16 act_smem[kHidden];
        alignas(16) float warp_sq[Config::NUM_WARPS];
        alignas(16) float rope_cos[kHeadDim];
        alignas(16) float rope_sin[kHeadDim];
        alignas(16) float block_out[2][kTile];
        qimeng_megakernel::hopper::gemv::UnhintedBulkTiles<kStageBytes> buf;
    };

    static_assert(sizeof(scratchpad) <= size_t(Config::DYNAMIC_SHARED_MEMORY) - 1024,
                  "RmsQkvGemvRopeOp scratchpad exceeds DYNAMIC_SHARED_MEMORY budget");

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
using qimeng_megakernel::hopper::gemv::UnhintedBulkTiles;
        using qimeng_megakernel::hopper::gemv::dot_warp;
        using qimeng_megakernel::hopper::gemv::rms_norm_to_smem;

        auto &sp = *reinterpret_cast<scratchpad *>(scratch);

        // Slot 1: Parse + bounds validation
        const int layer = ins[1];
        const int begin = ins[3];
        const int end = ins[4];
        if (unsigned(layer) >= unsigned(kLayers) || ins[2] != 0 ||
            begin < 0 || end < begin || end > kQkvTotalBlocks) {
            asm volatile("trap;");
        }

        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int num_tiles = end - begin;
        const bf16 *weights =
            g.qkv_weights.raw_ptr + (size_t(layer) * kQkvDim + size_t(begin) * kTile) * kHidden;

        // Slot 2: Pre-wait weight / norm / RoPE prefetch + dependency wait
        sp.buf.init();
        const uint2 norm_w =
            reinterpret_cast<const uint2 *>(g.attn_norm_weights.raw_ptr + size_t(layer) * kHidden)[tid];
        if (tid < kHeadDim) {
            sp.rope_cos[tid] = g.rope_cos.raw_ptr[size_t(g.pos_id) * kHeadDim + tid];
        } else if (tid < 2 * kHeadDim) {
            const int d = tid - kHeadDim;
            sp.rope_sin[d] = g.rope_sin.raw_ptr[size_t(g.pos_id) * kHeadDim + d];
        }
        if (num_tiles > 0) {
            sp.buf.load(sp.stages, 0, weights, kTile * kHidden);
        }
        if (layer > 0) {
            megakernel::await_count(
                g.counter(layer - 1, BARRIER_ROW(DownProj), 0), kDownTotal);
        } else if constexpr (Step::fused_greedy) {
            megakernel::await_count(g.counter(0, BARRIER_ROW(LmHead), BAR_EMBED), 1);
        } else {
            __syncthreads();
        }

        // Slot 3: Pre-Fusion (cooperative RMSNorm into SMEM)
        rms_norm_to_smem<kHidden, Config::NUM_THREADS>(
            g.hidden_states.raw_ptr, norm_w, g.rms_norm_eps, sp.act_smem, sp.warp_sq);

        // Slot 4 & 5: Pipelined bulk GEMV + QKV bias + interleaved RoPE + store
        const bf16 *bias_layer = g.qkv_bias.raw_ptr + size_t(layer) * kQkvDim;
        for (int tile = 0; tile < num_tiles; ++tile) {
            const int stage = tile & 1;
            const int phase = (tile >> 1) & 1;
            const int blk = begin + tile;

            if (tile + 1 < num_tiles) {
                sp.buf.load(sp.stages, (tile + 1) & 1,
                            weights + size_t(tile + 1) * kTile * kHidden,
                            kTile * kHidden);
            }
            sp.buf.wait(stage, phase);
            const bf16 *tile_w = UnhintedBulkTiles<kStageBytes>::stage_ptr(sp.stages, stage);

            float val = dot_warp<kHidden>(sp.act_smem, tile_w + size_t(warp) * kHidden);
            if (lane == 0) {
                val += __bfloat162float(bias_layer[size_t(blk) * kTile + warp]);
                sp.block_out[stage][warp] = val;
            }
            __syncthreads();

            if (tid < kTile) {
                float v = sp.block_out[stage][tid];
                if (blk < kVBlockStart) {
                    const int d = (blk % kQkvBlocksPerHead) * kTile + tid;
                    const float pair = sp.block_out[stage][tid ^ 1];
                    const float sign = (tid & 1) ? 1.0f : -1.0f;
                    v = fmaf(sign * pair, sp.rope_sin[d], v * sp.rope_cos[d]);
                }
                const bf16 out_bf = __float2bfloat16_rn(v);
                if (blk < kKBlockStart) {
                    g.q_post_rope.raw_ptr[blk * kTile + tid] = out_bf;
                } else if (blk < kVBlockStart) {
                    const int idx = (blk - kKBlockStart) * kTile + tid;
                    *g.k_cache.ptr(layer, g.pos_id, idx / kHeadDim, idx % kHeadDim) = out_bf;
                } else {
                    const int idx = (blk - kVBlockStart) * kTile + tid;
                    *g.v_cache.ptr(layer, g.pos_id, idx / kHeadDim, idx % kHeadDim) = out_bf;
                }
            }
            // Publish each block immediately so Attention can start as soon as its heads finish.
            if (tile + 1 < num_tiles) {
                __syncthreads();
                if (tid == 0) {
                    megakernel::publish_count_lane(
                        g.counter(layer, BARRIER_ROW(opcode), blk / kQkvBlocksPerHead), 1);
                }
            }
        }

        // Slot 6: Publish final block (if any) + invalidate mbarriers in one sync
        __syncthreads();
        if (tid == 0) {
            if (num_tiles > 0) {
                const int last_blk = end - 1;
                megakernel::publish_count_lane(
                    g.counter(layer, BARRIER_ROW(opcode), last_blk / kQkvBlocksPerHead), 1);
            }
            megakernel::mbarrier_inval(sp.buf.mbar.ptr(0));
            megakernel::mbarrier_inval(sp.buf.mbar.ptr(1));
        }
        __syncthreads();
        return 0;
    }
};

}  // namespace qwen25
