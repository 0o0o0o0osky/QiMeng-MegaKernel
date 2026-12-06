#pragma once

#include "include/gemv/sm80_gemv.cuh"
#include "instruction_list.cuh"

// ============================================================================
// rms_qkv_gemv_rope.cu: Ampere RMSNorm + QKV GEMV + interleaved
// RoPE + KV cache append for Llama-3.2-3B.
//
// Uses 8-row half-tiles (8 x 3072 BF16 = 48 KiB/stage, 2 stages = 96 KiB) so
// scratchpad + instruction queue fit comfortably within A100's 160 KiB SMEM.
// Two warps collaborate per row (1536 cols each) with fixed-order FP32 sum.
// ============================================================================

namespace llama3b {

template <class Config, class Step>
struct RmsQkvRopeOp {
    static constexpr int opcode = Qkv;
    static constexpr bool publishes_barrier = false;

    static constexpr int kSubTile = 8;
    static constexpr int kHalfK = kHidden / 2;                            // 1536
    static constexpr int kStageElems = kSubTile * kHidden;                // 24576
    static constexpr int kStageBytes = kStageElems * sizeof(bf16);        // 48 KiB
    static constexpr int kStages = 2;
    static constexpr int kKBlkStart = kQueryDim / kTile;                  // 192
    static constexpr int kVBlkStart = (kQueryDim + kKVHeads * kHeadDim) / kTile;  // 256

    static_assert(kTile == 2 * kSubTile && Config::NUM_WARPS == kSubTile * 2,
                  "Expected 16 warps = 8 rows x 2 K-halves");

    struct alignas(128) scratchpad {
#if !QIMENG_SM80_GEMV_STREAMING
        alignas(128) unsigned char stages[kStages * kStageBytes];
#endif
        alignas(16) bf16 act_bf16[kHidden];
        alignas(16) float rope_cos[kHeadDim];
        alignas(16) float rope_sin[kHeadDim];
        alignas(16) float rms_partials[Config::NUM_WARPS];
        alignas(16) float row_partials[kSubTile][2];
        alignas(16) float row_vals[kSubTile];
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using qimeng_megakernel::ampere::gemv::load_vec_bf16_smem;
        using qimeng_megakernel::ampere::gemv::rmsnorm_inplace_smem;
#if !QIMENG_SM80_GEMV_STREAMING
        using Loader = qimeng_megakernel::ampere::gemv::CpAsyncTiles<
            kStageBytes, kStages, Config::NUM_THREADS>;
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
            begin < 0 || end < begin || end > kQkvDim / kTile) {
            asm volatile("trap;");
        }
        const int num_tiles = end - begin;
        const int num_subs = num_tiles * 2;
        const bf16 *weights = g.qkv_weights.raw_ptr +
                              (size_t(layer) * kQkvDim + size_t(begin) * kTile) * kHidden;

        // Slot 2: Pre-wait weight / norm / RoPE preload + upstream barrier wait.
#if !QIMENG_SM80_GEMV_STREAMING
        if (num_subs > 0) {
            Loader::load(sp.stages, 0, weights, kStageElems);
        }
#endif
        load_vec_bf16_smem<kHidden, Config::NUM_THREADS>(
            sp.act_bf16, g.attn_norm_weights.raw_ptr + size_t(layer) * kHidden);
        if (threadIdx.x < kHeadDim) {
            sp.rope_cos[threadIdx.x] =
                g.rope_cos.raw_ptr[size_t(g.pos_id) * kHeadDim + threadIdx.x];
        } else if (threadIdx.x < 2 * kHeadDim) {
            const int d = threadIdx.x - kHeadDim;
            sp.rope_sin[d] = g.rope_sin.raw_ptr[size_t(g.pos_id) * kHeadDim + d];
        }

        if (layer > 0) {
            megakernel::await_count(
                g.counter(layer - 1, BARRIER_ROW(DownProj), 0), kDownProjBarrierCount);
        } else if constexpr (Step::fused_greedy) {
            megakernel::await_count(g.step_sync, g.step + 1);
        } else {
            __syncthreads();
        }

        // Slot 3: Pre-Fusion (cooperative in-place RMSNorm in SMEM).
        rmsnorm_inplace_smem<kHidden, Config::NUM_THREADS>(
            sp.act_bf16, g.hidden_states.raw_ptr, sp.rms_partials, g.rms_norm_eps);

        // Slot 4 & 5: Double-buffered half-tile GEMV + interleaved RoPE + store.
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int r_local = warp >> 1;  // 0..7
        const int kh = warp & 1;        // 0..1

        for (int sub = 0; sub < num_subs; ++sub) {
            const int tile = sub >> 1;
            const int half = sub & 1;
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
                sub_w + size_t(r_local) * kHidden + kh * kHalfK);
#else
            const bf16 *sub_w = weights + size_t(sub) * kStageElems;
            const float partial = dot_bf16_gmem_cs<kHalfK>(
                sp.act_bf16 + kh * kHalfK,
                sub_w + size_t(r_local) * kHidden + kh * kHalfK);
#endif
            if (lane == 0) {
                sp.row_partials[r_local][kh] = partial;
            }
            __syncthreads();

            if (threadIdx.x < kSubTile) {
                const int r8 = threadIdx.x;
                sp.row_vals[r8] = sp.row_partials[r8][0] + sp.row_partials[r8][1];
            }
            __syncthreads();

            if (threadIdx.x < kSubTile) {
                const int r8 = threadIdx.x;
                const int r = half * kSubTile + r8;
                const int block = begin + tile;
                float out_val = sp.row_vals[r8];
                if (block < kVBlkStart) {
                    const int head_dim_idx = (block % kTilesPerHead) * kTile + r;
                    const float c = sp.rope_cos[head_dim_idx];
                    const float s = sp.rope_sin[head_dim_idx];
                    const float pair_val = sp.row_vals[r8 ^ 1];
                    const float sign = (r8 & 1) ? 1.0f : -1.0f;
                    out_val = fmaf(out_val, c, sign * pair_val * s);
                }
                const bf16 out_bf = __float2bfloat16_rn(out_val);
                if (block < kKBlkStart) {
                    g.q_post_rope.raw_ptr[block * kTile + r] = out_bf;
                } else if (block < kVBlkStart) {
                    const int base = (block - kKBlkStart) * kTile + r;
                    *g.k_cache.ptr(layer, g.pos_id, base / kHeadDim, base % kHeadDim) = out_bf;
                } else {
                    const int base = (block - kVBlkStart) * kTile + r;
                    *g.v_cache.ptr(layer, g.pos_id, base / kHeadDim, base % kHeadDim) = out_bf;
                }
            }
        }

        // Slot 6: Publish per-head completion counts.
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int blk = begin; blk < end;) {
                const int head = blk / kTilesPerHead;
                const int stop = min(end, (head + 1) * kTilesPerHead);
                megakernel::publish_count_lane(
                    g.counter(layer, BARRIER_ROW(opcode), head), stop - blk);
                blk = stop;
            }
        }
        return 0;
    }
};

}  // namespace llama3b
