#pragma once

#include "include/gemv/sm80_gemv.cuh"
#include "instruction_list.cuh"

// ============================================================================
// rms_qkv_gemv_rope.cu: Ampere RMSNorm + QKV GEMV + interleaved RoPE
// + KV cache append for Llama-3.2-1B (supports cp.async.cg ring & ld.global.cs
// streaming via QIMENG_SM80_GEMV_STREAMING).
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
#if !QIMENG_SM80_GEMV_STREAMING
        alignas(128) unsigned char stages[2 * kStageBytes];
#endif
        alignas(16) bf16 act_bf16[kHidden];
        alignas(16) float rope_cos[kHeadDim];
        alignas(16) float rope_sin[kHeadDim];
        alignas(16) float rms_partials[Config::NUM_WARPS];
        alignas(16) float row_vals[2][kTile];
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using qimeng_megakernel::ampere::gemv::load_vec_bf16_smem;
        using qimeng_megakernel::ampere::gemv::rmsnorm_inplace_smem;
#if !QIMENG_SM80_GEMV_STREAMING
        using Loader = qimeng_megakernel::ampere::gemv::CpAsyncTiles<kStageBytes, 2, Config::NUM_THREADS>;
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
        const bf16 *weights = g.qkv_weights.raw_ptr +
                              (size_t(layer) * kQkvDim + size_t(begin) * kTile) * kHidden;

        // Slot 2: Pre-wait weight (tile 0) / norm / RoPE preload + upstream wait.
#if !QIMENG_SM80_GEMV_STREAMING
        if (num_tiles > 0) {
            Loader::load(sp.stages, 0, weights, kTile * kHidden);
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

        // Slot 4 & 5: GEMV + interleaved RoPE + store.
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;

        for (int tile = 0; tile < num_tiles; ++tile) {
            const int stage = tile & 1;
#if !QIMENG_SM80_GEMV_STREAMING
            if (tile + 1 < num_tiles) {
                Loader::load(sp.stages, (tile + 1) & 1,
                             weights + size_t(tile + 1) * kTile * kHidden,
                             kTile * kHidden);
                Loader::template wait_pending<1>();
            } else {
                Loader::wait_all();
            }
            const bf16 *tile_w = Loader::stage_ptr(sp.stages, stage);
            const float value = dot_bf16_smem<kHidden>(
                sp.act_bf16, tile_w + size_t(warp) * kHidden);
#else
            const bf16 *tile_w = weights + size_t(tile) * kTile * kHidden;
            const float value = dot_bf16_gmem_cs<kHidden>(
                sp.act_bf16, tile_w + size_t(warp) * kHidden);
#endif
            if (lane == 0) {
                sp.row_vals[stage][warp] = value;
            }
            // Dual-purpose sync: publishes row_vals[stage] for interleaved RoPE AND
            // ensures all warps finished reading `tile_w` before stage reuse.
            __syncthreads();

            if (threadIdx.x < kTile) {
                const int r = threadIdx.x;
                const int block = begin + tile;
                float out_val = sp.row_vals[stage][r];
                if (block < kVBlkStart) {
                    const int head_dim_idx = (block % kTilesPerHead) * kTile + r;
                    const float c = sp.rope_cos[head_dim_idx];
                    const float s = sp.rope_sin[head_dim_idx];
                    const float pair_val = sp.row_vals[stage][r ^ 1];
                    const float sign = (r & 1) ? 1.0f : -1.0f;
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

        // Slot 6: Fused per-head publish.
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

}  // namespace llama1b
