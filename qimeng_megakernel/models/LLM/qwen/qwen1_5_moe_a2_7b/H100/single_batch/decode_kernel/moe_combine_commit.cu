#pragma once

#include "include/barrier.cuh"
#include "include/gemv/bulk_gemv.cuh"

// ============================================================================
// Opcode 14 — MoE_Combine_Commit
//   ins = [14, layer, start_blk, end_blk, tile_N_gran(16)]
//
// 1. All 16 warps compute `gate = sigmoid(<shared_expert_gate_weights[L], normed_hidden>)`.
// 2. For each tile `t` in `[start_blk, end_blk)`, wait on `SharedDownProj[t] >= 4`
//    and `RoutedDownProj[t] >= 4`.
// 3. Reduce `[4, 2048]` FP32 shared and routed partials in fixed `__fadd_rn` order
//    (slot 0 -> 1 -> 2 -> 3) and commit BF16 residual to `hidden_states`:
//      hidden[i] = bf16((f32(hidden[i]) + routed) + gate * shared)
// ============================================================================

namespace qwen_moe {

template <class Config, class Step>
struct MoeCombineCommitOp {
    static constexpr int opcode = MoeCombine;
    static constexpr bool publishes_barrier = false;

    struct alignas(128) scratchpad {
        alignas(16) float partials[kWarps];
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        auto &sp = *reinterpret_cast<scratchpad *>(scratch);

        // Slot 1: Parse + bounds validation
        const int layer = ins[1];
        const int start_blk = ins[2];
        const int end_blk = ins[3];
        if (unsigned(layer) >= unsigned(kLayers) ||
            start_blk < 0 || end_blk < start_blk || end_blk > kHiddenBlocks) {
            asm volatile("trap;");
        }

        // Slot 2a: Ensure normed_hidden_states is published before hoisting gate dot
        megakernel::await_count(counter(g, layer, RouterGemv, 1), 1);

        // Slot 3: Cooperative CTA-wide gate dot product (4 bf16/thread, coalesced 8B)
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int col_base = tid * 4;

        const gemv::Vector4 gate_w = *reinterpret_cast<const gemv::Vector4 *>(
            g.shared_expert_gate_weights.ptr(0, 0, layer, col_base));
        const gemv::Vector4 normed =
            *reinterpret_cast<const gemv::Vector4 *>(g.normed_hidden_states.raw_ptr + col_base);

        float acc = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc = fmaf(__bfloat162float(gate_w.x[j]), __bfloat162float(normed.x[j]), acc);
        }
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            acc += __shfl_xor_sync(0xffffffffu, acc, d);
        }
        if (lane == 0) {
            sp.partials[warp] = acc;
        }
        __syncthreads();

        // Slot 2b, 4 & 5: Warp 0 waits per tile and reduces FP32 partials in fixed order
        if (warp == 0) {
            float dot = 0.0f;
#pragma unroll
            for (int w = 0; w < kWarps; ++w) {
                dot += sp.partials[w];
            }
            const float gate = 1.0f / (1.0f + expf(-dot));

            for (int t = start_blk; t < end_blk; ++t) {
                // Every lane of warp 0 acquires so every reading lane has its own acquire fence
                megakernel::acquire_count(counter(g, layer, SharedDownProj, t), kSharedSplitK);
                megakernel::acquire_count(counter(g, layer, RoutedDownProj, t), kExpertsPerTok);

                if (lane < kTile) {
                    const int i = t * kTile + lane;
                    const float *shared = g.shared_out_partials.raw_ptr + i;
                    const float *routed = g.routed_out_partials.raw_ptr + i;
                    const float h = __bfloat162float(g.hidden_states.raw_ptr[i]);
                    const float s0 = shared[0];
                    const float s1 = shared[1 * kHidden];
                    const float s2 = shared[2 * kHidden];
                    const float s3 = shared[3 * kHidden];
                    const float r0 = routed[0];
                    const float r1 = routed[1 * kHidden];
                    const float r2 = routed[2 * kHidden];
                    const float r3 = routed[3 * kHidden];
                    const float sh = __fadd_rn(__fadd_rn(__fadd_rn(s0, s1), s2), s3);
                    const float r = __fadd_rn(__fadd_rn(__fadd_rn(r0, r1), r2), r3);
                    g.hidden_states.raw_ptr[i] =
                        __float2bfloat16_rn(__fadd_rn(__fadd_rn(h, r), __fmul_rn(gate, sh)));
                }
                __syncwarp();
            }
        }

        // Slot 6: Publish committed hidden tiles to next layer's QKV / terminal LMHead
        megakernel::publish_count(counter(g, layer, MoeCombine, 0), end_blk - start_blk);
        return 0;
    }
};

}  // namespace qwen_moe
