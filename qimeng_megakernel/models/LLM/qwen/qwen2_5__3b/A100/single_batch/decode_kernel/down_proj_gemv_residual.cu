#pragma once

#include "include/barrier.cuh"
#include "include/gemv/sm80_gemv.cuh"

// ============================================================================
// down_proj_gemv_residual.cu: 100% bit-deterministic Full-K DownProj GEMV +
// direct BF16 residual add (128 output tiles/layer, zero Split-K atomicAdd).
// Uses contiguous 2-row (43 KiB) 2-stage cp.async.cg ring and SMEM-staged
// `silu_out` overlapped with UpGate bucket 0..4 / tail bucket 5 arrival.
// ============================================================================

namespace qwen25 {

template <class Config, class Step>
struct DownProjGemvResidualOp {
    static constexpr int opcode = DownProj;
    static constexpr bool publishes_barrier = false;

    static constexpr int kRowsPerStage = 2;
    static constexpr int kNumRowStages = kTile / kRowsPerStage;
    static constexpr int kWarpsPerRow = Config::NUM_WARPS / kRowsPerStage;
    static constexpr int kKChunks = kIntermediate / (32 * 8);
    static constexpr int kStageElems = kRowsPerStage * kIntermediate;
    static constexpr int kStageBytes = kStageElems * sizeof(bf16);

    static_assert(kTile % kRowsPerStage == 0 && kNumRowStages == 8);
    static_assert(Config::NUM_WARPS % kRowsPerStage == 0 && kWarpsPerRow == 8);
    static_assert(kIntermediate % (32 * 8) == 0 && kKChunks == 43);

    struct alignas(128) scratchpad {
        alignas(128) unsigned char stages[2 * kStageBytes];
        alignas(16) bf16 silu_smem[kIntermediate];
        alignas(16) float warp_partials[2][kRowsPerStage][kWarpsPerRow];
    };

    static_assert(sizeof(scratchpad) <= size_t(Config::DYNAMIC_SHARED_MEMORY),
                  "DownProjGemvResidualOp scratchpad exceeds DYNAMIC_SHARED_MEMORY budget");

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using Loader = qimeng_megakernel::ampere::gemv::CpAsyncTiles<kStageBytes, 2, Config::NUM_THREADS>;
        using qimeng_megakernel::ampere::gemv::Vector8;

        auto &sp = *reinterpret_cast<scratchpad *>(scratch);

        // Slot 1: Parse + bounds validation
        const int layer = ins[1];
        const int tile = ins[2];
        if (unsigned(layer) >= unsigned(kLayers) || unsigned(tile) >= unsigned(kDownTotal)) {
            asm volatile("trap;");
        }

        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const bf16 *tile_weights =
            g.down_weights.raw_ptr +
            (size_t(layer) * kHidden + size_t(tile) * kTile) * kIntermediate;

        auto load_row_stage = [&](int s) {
            Loader::load(sp.stages, s & 1,
                         tile_weights + size_t(s) * kStageElems,
                         kStageElems);
        };

        // Slot 2: Prefetch stage 0 (43 KiB contiguous) before awaiting UpGate
        // buckets 0..4, then prefetch stage 1 while staging silu_out & awaiting tail.
        load_row_stage(0);

        // Wait on buckets 0..4 in parallel across 5 lanes, then stage first 10240 elems.
        if (tid < kUpGateSignalBuckets - 1) {
            megakernel::acquire_count(
                g.counter(layer, BARRIER_ROW(UpGate), tid),
                unsigned(upgate_bucket_expected(tid)));
        }
        __syncthreads();
        load_row_stage(1);

        constexpr int kMainVecs = ((kUpGateSignalBuckets - 1) * kUpGateBucketWidth) / 8;
        constexpr int kTotalVecs = kIntermediate / 8;
        const uint4 *silu_gmem4 = reinterpret_cast<const uint4 *>(g.silu_out.raw_ptr);
        uint4 *silu_smem4 = reinterpret_cast<uint4 *>(sp.silu_smem);
        for (int i = tid; i < kMainVecs; i += Config::NUM_THREADS) {
            silu_smem4[i] = silu_gmem4[i];
        }

        // Wait on tail bucket 5, then stage final 768 elems into SMEM.
        megakernel::await_count(
            g.counter(layer, BARRIER_ROW(UpGate), kUpGateSignalBuckets - 1),
            unsigned(upgate_bucket_expected(kUpGateSignalBuckets - 1)));
        for (int i = kMainVecs + tid; i < kTotalVecs; i += Config::NUM_THREADS) {
            silu_smem4[i] = silu_gmem4[i];
        }
        __syncthreads();

        // Slot 4 & 5: Contiguous 2-row cp.async GEMV (8 warps/row) + fixed-order
        // deterministic FP32 cross-warp reduction + direct BF16 residual store.
        const int row_local = warp >> 3;
        const int k_warp = warp & 7;
        const Vector8 *a_vec = reinterpret_cast<const Vector8 *>(sp.silu_smem);

        for (int s = 0; s < kNumRowStages; ++s) {
            const int stage = s & 1;
            if (s + 1 < kNumRowStages) {
                Loader::template wait_pending<1>();
            } else {
                Loader::wait_all();
            }
            const bf16 *tile_w = Loader::stage_ptr(sp.stages, stage);
            const Vector8 *w_vec =
                reinterpret_cast<const Vector8 *>(tile_w + size_t(row_local) * kIntermediate);

            float sum = 0.0f;
#pragma unroll 1
            for (int c = k_warp; c < kKChunks; c += kWarpsPerRow) {
                const Vector8 a = a_vec[32 * c + lane];
                const Vector8 w = w_vec[32 * c + lane];
                const __nv_bfloat162 *a2 = reinterpret_cast<const __nv_bfloat162 *>(a.x);
                const __nv_bfloat162 *w2 = reinterpret_cast<const __nv_bfloat162 *>(w.x);
                float p0 = 0.0f, p1 = 0.0f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 af = __bfloat1622float2(a2[j]);
                    const float2 wf = __bfloat1622float2(w2[j]);
                    p0 = fmaf(wf.x, af.x, p0);
                    p1 = fmaf(wf.y, af.y, p1);
                }
                sum += (p0 + p1);
            }
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                sum += __shfl_down_sync(0xffffffffu, sum, d);
            }
            if (lane == 0) {
                sp.warp_partials[stage][row_local][k_warp] = sum;
            }
            __syncthreads();

            if (s + 2 < kNumRowStages) {
                load_row_stage(s + 2);
            }
            if (tid < kRowsPerStage) {
                const float val =
                    ((sp.warp_partials[stage][tid][0] + sp.warp_partials[stage][tid][1]) +
                     (sp.warp_partials[stage][tid][2] + sp.warp_partials[stage][tid][3])) +
                    ((sp.warp_partials[stage][tid][4] + sp.warp_partials[stage][tid][5]) +
                     (sp.warp_partials[stage][tid][6] + sp.warp_partials[stage][tid][7]));
                const int row = tile * kTile + s * kRowsPerStage + tid;
                const float prev = __bfloat162float(g.hidden_states.raw_ptr[row]);
                g.hidden_states.raw_ptr[row] = __float2bfloat16_rn(prev + val);
            }
        }

        // Slot 6: Publish completion
        megakernel::publish_count(g.counter(layer, BARRIER_ROW(opcode), 0), 1);
        return 0;
    }
};

}  // namespace qwen25
