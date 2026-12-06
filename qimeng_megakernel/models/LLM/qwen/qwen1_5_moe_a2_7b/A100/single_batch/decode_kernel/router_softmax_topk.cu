#pragma once

#include <math_constants.h>

#include "include/barrier.cuh"

// ============================================================================
// Opcode 9 — Router_SoftmaxTopK
//   ins = [9, layer]
//
// Warp 0 computes max-shifted FP32 softmax over 60 logits and selects top-4
// probabilities (smaller index wins on ties; norm_topk_prob = false).
// ============================================================================

namespace qwen_moe {

template <class Config, class Step>
struct RouterSoftmaxTopkOp {
    static constexpr int opcode = RouterTopk;
    static constexpr bool publishes_barrier = false;

    static_assert(kNumExperts <= 64, "One warp handles at most 64 experts (2/lane)");

    struct scratchpad {
        unsigned char dummy;
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char * /*scratch*/) {
        // Slot 1: Parse + bounds validation
        const int layer = ins[1];
        if (unsigned(layer) >= unsigned(kLayers)) {
            asm volatile("trap;");
        }

        // Slot 2: Wait for all 60 router logits
        megakernel::await_count(counter(g, layer, RouterGemv, 0), kNumExperts);

        // Slot 4 & 5: Warp-0 FP32 softmax + top-4 selection
        const int tid = threadIdx.x;
        if (tid < 32) {
            const int lane = tid;
            const int e0 = lane;
            const int e1 = lane + 32;
            const bool v0 = e0 < kNumExperts;
            const bool v1 = e1 < kNumExperts;

            const float l0 = v0 ? g.router_logits_buf.raw_ptr[e0] : -CUDART_INF_F;
            const float l1 = v1 ? g.router_logits_buf.raw_ptr[e1] : -CUDART_INF_F;

            float m = fmaxf(l0, l1);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, off));
            }

            const float x0 = v0 ? expf(l0 - m) : 0.0f;
            const float x1 = v1 ? expf(l1 - m) : 0.0f;
            float denom = x0 + x1;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                denom += __shfl_xor_sync(0xffffffffu, denom, off);
            }

            float p0 = v0 ? (x0 / denom) : -1.0f;
            float p1 = v1 ? (x1 / denom) : -1.0f;

            const int i0 = e0;
            const int i1 = e1;
#pragma unroll
            for (int k = 0; k < kExpertsPerTok; ++k) {
                float bv = p0;
                int bi = i0;
                if (p1 > bv || (p1 == bv && i1 < bi)) {
                    bv = p1;
                    bi = i1;
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                    const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) {
                        bv = ov;
                        bi = oi;
                    }
                }
                if (lane == 0) {
                    g.expert_indices.raw_ptr[k] = static_cast<int64_t>(bi);
                    g.expert_weights.raw_ptr[k] = bv;
                }
                if (i0 == bi) p0 = -1.0f;
                if (i1 == bi) p1 = -1.0f;
            }

            // Slot 6: Same lane owns writes and release publication
            if (lane == 0) {
                megakernel::publish_count_lane(counter(g, layer, RouterTopk, 0), 1);
            }
        }
        __syncthreads();
        return 0;
    }
};

}  // namespace qwen_moe
