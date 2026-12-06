#pragma once

#include "include/barrier.cuh"
#include "include/gemv/sm80_gemv.cuh"

// ============================================================================
// Opcode 8 — Router_GEMV
//   ins = [8, layer, expert_start, expert_end, write_normed_hidden, gran(1)]
//
// All 16 warps (512 threads) cooperate across K = 2048 (4 bf16/thread):
//   - 2-step reference BF16 RMSNorm (optionally published to normed_hidden_states)
//   - FP32 dot product per expert into router_logits_buf
// ============================================================================

namespace qwen_moe {

template <class Config, class Step>
struct RouterGemvOp {
    static constexpr int opcode = RouterGemv;
    static constexpr bool publishes_barrier = false;

    static constexpr int kColsPerWarp = kHidden / kWarps;  // 128
    static constexpr int kColsPerThread = kColsPerWarp / 32;  // 4
    static_assert(kColsPerThread == 4 && kHidden == kWarps * 32 * 4);

    struct alignas(128) scratchpad {
        alignas(16) float partials[kWarps];
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        auto &sp = *reinterpret_cast<scratchpad *>(scratch);

        // Slot 1: Parse + bounds validation
        const int layer = ins[1];
        const int expert_start = ins[2];
        const int expert_end = ins[3];
        const int write_normed = ins[4];
        if (unsigned(layer) >= unsigned(kLayers) ||
            expert_start < 0 || expert_end < expert_start ||
            expert_end > kNumExperts || unsigned(write_normed) > 1) {
            asm volatile("trap;");
        }

        // Slot 2: Wait for full o_proj residual
        megakernel::await_count(counter(g, layer, OProj, 0), kHiddenBlocks);

        // Slot 3: Cooperative CTA-wide RMSNorm (4 bf16 per thread, coalesced 8B)
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int col_base = tid * 4;

        const gemv::Vector4 act_v =
            *reinterpret_cast<const gemv::Vector4 *>(g.hidden_states.raw_ptr + col_base);
        const gemv::Vector4 norm_w =
            *reinterpret_cast<const gemv::Vector4 *>(
                g.mlp_norm_weights.ptr(0, 0, layer, col_base));

        float act[4];
        float sq = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            act[j] = __bfloat162float(act_v.x[j]);
            sq = fmaf(act[j], act[j], sq);
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            sq += __shfl_xor_sync(0xffffffffu, sq, d);
        }
        if (lane == 0) {
            sp.partials[warp] = sq;
        }
        __syncthreads();

        float full_sum = 0.0f;
#pragma unroll
        for (int w = 0; w < kWarps; ++w) {
            full_sum += sp.partials[w];
        }
        const float rms_scale = rsqrtf(full_sum / float(kHidden) + g.rms_norm_eps);

        float normed[4];
        gemv::Vector4 normed_bf;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const bf16 n = __hmul(__float2bfloat16_rn(act[j] * rms_scale), norm_w.x[j]);
            normed_bf.x[j] = n;
            normed[j] = __bfloat162float(n);
        }

        if (write_normed) {
            *reinterpret_cast<gemv::Vector4 *>(g.normed_hidden_states.raw_ptr + col_base) =
                normed_bf;
        }
        __syncthreads();
        // Publish normed_hidden_states immediately so SharedUpGate CTAs unblock
        // while router GEMV finishes computing its expert logits.
        if (write_normed && tid == 0) {
            megakernel::publish_count_lane(counter(g, layer, RouterGemv, 1), 1);
        }

        // Slot 4 & 5: FP32 dot product per expert
        for (int e = expert_start; e < expert_end; ++e) {
            const gemv::Vector4 rw =
                *reinterpret_cast<const gemv::Vector4 *>(
                    g.router_weights.ptr(0, layer, e, col_base));
            float acc = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc = fmaf(__bfloat162float(rw.x[j]), normed[j], acc);
            }
#pragma unroll
            for (int d = 16; d > 0; d >>= 1) {
                acc += __shfl_xor_sync(0xffffffffu, acc, d);
            }
            if (lane == 0) {
                sp.partials[warp] = acc;
            }
            __syncthreads();
            if (tid == 0) {
                float logit = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarps; ++w) {
                    logit += sp.partials[w];
                }
                g.router_logits_buf.raw_ptr[e] = logit;
            }
            if (e + 1 < expert_end) {
                __syncthreads();
            }
        }

        // Slot 6: Publish router logits (slot 0) — thread 0 owns both the stores and release
        if (tid == 0) {
            const int count = expert_end - expert_start;
            if (count > 0) {
                megakernel::publish_count_lane(counter(g, layer, RouterGemv, 0), count);
            }
        }
        __syncthreads();
        return 0;
    }
};

}  // namespace qwen_moe
