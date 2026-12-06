#pragma once

#include "include/gemv/sm80_gemv.cuh"
#include "instruction_list.cuh"

// ============================================================================
// rms_upgate_gemv_silu.cu: Ampere RMSNorm + Up/Gate GEMV +
// SiLU multiply for Llama-3.2-3B with bucketed DownProj Split-K signaling
// (8-row half-tiles, 48 KiB/stage, 2 stages = 96 KiB).
// ============================================================================

namespace llama3b {

template <class Config, class Step>
struct RmsUpGateOp {
    static constexpr int opcode = UpGate;
    static constexpr bool publishes_barrier = false;

    static constexpr int kSubTile = 8;
    static constexpr int kHalfK = kHidden / 2;                      // 1536
    static constexpr int kStageElems = kSubTile * kHidden;          // 24576
    static constexpr int kStageBytes = kStageElems * sizeof(bf16);  // 48 KiB
    static constexpr int kStages = 2;

    static_assert(kTile == 2 * kSubTile && Config::NUM_WARPS == kSubTile * 2,
                  "Expected 16 warps = 8 rows x 2 K-halves");

    struct alignas(128) scratchpad {
#if !QIMENG_SM80_GEMV_STREAMING
        alignas(128) unsigned char stages[kStages * kStageBytes];
#endif
        alignas(16) bf16 act_bf16[kHidden];
        alignas(16) float rms_partials[Config::NUM_WARPS];
        alignas(16) float up_partials[kSubTile][2];
        alignas(16) float gate_partials[kSubTile][2];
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
        // [opcode, layer_idx, tile_M_idx, num_blocks, block0, block1, ...]
        const int layer = ins[1];
        const int count = ins[3];
        if (unsigned(layer) >= unsigned(kLayers) || ins[2] != 0 ||
            count < 0 || count > kInstructionWidth - 4) {
            asm volatile("trap;");
        }

        const size_t layer_off = size_t(layer) * kIntermediate * kHidden;
        const bf16 *up_base = g.up_weights.raw_ptr + layer_off;
        const bf16 *gate_base = g.gate_weights.raw_ptr + layer_off;

        const int num_subs = count * 2;

#if !QIMENG_SM80_GEMV_STREAMING
        auto load_sub = [&](int stage, const bf16 *base, int sub) {
            const int block = ins[4 + (sub >> 1)];
            const int half = sub & 1;
            if (unsigned(block) >= unsigned(kIntermediate / kTile)) {
                asm volatile("trap;");
            }
            Loader::load(sp.stages, stage,
                         base + (size_t(block) * kTile + size_t(half) * kSubTile) * kHidden,
                         kStageElems);
        };

        // Slot 2: Pre-wait weight (up sub 0) / norm preload + upstream OProj wait.
        if (num_subs > 0) {
            load_sub(0, up_base, 0);
        }
#endif
        load_vec_bf16_smem<kHidden, Config::NUM_THREADS>(
            sp.act_bf16, g.mlp_norm_weights.raw_ptr + size_t(layer) * kHidden);
        megakernel::await_count(
            g.counter(layer, BARRIER_ROW(OProj), 0), kHidden / kTile);

        // Slot 3: Pre-Fusion (cooperative in-place RMSNorm in SMEM).
        rmsnorm_inplace_smem<kHidden, Config::NUM_THREADS>(
            sp.act_bf16, g.hidden_states.raw_ptr, sp.rms_partials, g.rms_norm_eps);

        // Slot 4 & 5: Paired Up (stage 0) / Gate (stage 1) half-tile GEMV + SiLU.
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int r_local = warp >> 1;  // 0..7
        const int kh = warp & 1;        // 0..1

        for (int sub = 0; sub < num_subs; ++sub) {
            const int block = ins[4 + (sub >> 1)];
            const int half = sub & 1;
            if (unsigned(block) >= unsigned(kIntermediate / kTile)) {
                asm volatile("trap;");
            }

#if !QIMENG_SM80_GEMV_STREAMING
            // Stage 0 holds up[sub]; issue gate[sub] into stage 1 and wait for up[sub].
            load_sub(1, gate_base, sub);
            Loader::template wait_pending<1>();
            const bf16 *up_w = Loader::stage_ptr(sp.stages, 0);
            const float up_p = dot_bf16_smem<kHalfK>(
                sp.act_bf16 + kh * kHalfK,
                up_w + size_t(r_local) * kHidden + kh * kHalfK);
            if (lane == 0) {
                sp.up_partials[r_local][kh] = up_p;
            }
            __syncthreads();  // Release stage 0 before loading up[sub+1].

            if (sub + 1 < num_subs) {
                load_sub(0, up_base, sub + 1);
                Loader::template wait_pending<1>();
            } else {
                Loader::wait_all();
            }
            const bf16 *gate_w = Loader::stage_ptr(sp.stages, 1);
            const float gate_p = dot_bf16_smem<kHalfK>(
                sp.act_bf16 + kh * kHalfK,
                gate_w + size_t(r_local) * kHidden + kh * kHalfK);
            if (lane == 0) {
                sp.gate_partials[r_local][kh] = gate_p;
            }
#else
            const size_t row_off =
                (size_t(block) * kTile + size_t(half) * kSubTile + size_t(r_local)) * kHidden +
                size_t(kh) * kHalfK;
            const float up_p = dot_bf16_gmem_cs<kHalfK>(
                sp.act_bf16 + kh * kHalfK, up_base + row_off);
            const float gate_p = dot_bf16_gmem_cs<kHalfK>(
                sp.act_bf16 + kh * kHalfK, gate_base + row_off);
            if (lane == 0) {
                sp.up_partials[r_local][kh] = up_p;
                sp.gate_partials[r_local][kh] = gate_p;
            }
#endif
            __syncthreads();

            if (threadIdx.x < kSubTile) {
                const int r8 = threadIdx.x;
                const float up_val = sp.up_partials[r8][0] + sp.up_partials[r8][1];
                const float gate_val = sp.gate_partials[r8][0] + sp.gate_partials[r8][1];
                const float silu = gate_val / (1.0f + __expf(-gate_val));
                g.silu_out.raw_ptr[block * kTile + half * kSubTile + r8] =
                    __float2bfloat16_rn(silu * up_val);
            }
        }

        // Slot 6: Publish per-bucket counts.
        __syncthreads();
        if (threadIdx.x == 0 && count > 0) {
            int bucket = ins[4] / kUpGateBucketTiles;
            int run_count = 1;
            for (int i = 1; i < count; ++i) {
                const int next = ins[4 + i] / kUpGateBucketTiles;
                if (next == bucket) {
                    ++run_count;
                } else {
                    megakernel::publish_count_lane(
                        g.counter(layer, BARRIER_ROW(opcode), bucket), run_count);
                    bucket = next;
                    run_count = 1;
                }
            }
            megakernel::publish_count_lane(
                g.counter(layer, BARRIER_ROW(opcode), bucket), run_count);
        }
        return 0;
    }
};

}  // namespace llama3b
