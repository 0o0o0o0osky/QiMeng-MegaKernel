#pragma once

#include "include/attention/attention.cuh"

// ============================================================================
// decode_attention_reduction.cu: Hopper fixed-order SplitKV
// reduction for Llama-3.2-1B (4 query heads x 64 head_dim = 256 active threads).
// ============================================================================

namespace llama1b {

template <class Config, class Step>
struct AttentionReduceOp {
    static constexpr int opcode = Reduction;
    static constexpr bool publishes_barrier = false;

    struct scratchpad {
        unsigned char dummy;
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char * /*scratch*/) {
        // Slot 1: Parse & bounds validation.
        // [opcode, layer_idx, head_start_idx, num_partials, list_len,
        //  reduction_list[0..L-1], is_terminal, output_partial_idx]
        const int layer = ins[1];
        const int head_start = ins[2];
        const int capacity = ins[3];
        const int list_len = ins[4];
        const int inter_cols = g.args.attn_lse_intermediates.cols();
        if (unsigned(layer) >= unsigned(kLayers) ||
            unsigned(head_start) >= unsigned(kQueryHeads) ||
            (head_start % kAttnReductionHeads) != 0 ||
            head_start + kAttnReductionHeads > kQueryHeads ||
            capacity <= 0 || capacity > kMaxPartials ||
            list_len <= 0 || list_len > kInstructionWidth - 7) {
            asm volatile("trap;");
        }
        const int is_terminal = ins[5 + list_len];
        const int output_partial_idx = ins[6 + list_len];
        if (unsigned(is_terminal) > 1 ||
            unsigned(output_partial_idx) >= unsigned(inter_cols)) {
            asm volatile("trap;");
        }

        const int parts = min(capacity, g.num_partials());
        if (parts == 1) {
            return 0;  // SplitKV op already wrote BF16 attn_out & published.
        }
        const int used = (list_len == capacity) ? parts : list_len;
        if (used <= 0 || used > parts) {
            asm volatile("trap;");
        }

        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int slot_lane = (lane < used) ? ins[5 + lane] : 0;
        if (lane < used && unsigned(slot_lane) >= unsigned(inter_cols)) {
            asm volatile("trap;");
        }

        // Slot 2: Parallel acquire for all 4 query heads covered by this reduction.
        if (tid < kAttnReductionHeads) {
            megakernel::acquire_count(
                g.counter(layer, BARRIER_ROW(Attention), head_start + tid),
                unsigned(parts));
        }
        __syncthreads();

        // Slot 4 & 5: Fixed-order warp-shuffle LSE/O merge (4 * 64 = 256 threads = 8 warps,
        // 2 full warps per query head so every warp shares one q_head).
        static_assert(kHeadDim % 32 == 0 && kAttnReductionHeads * kHeadDim <= Config::NUM_THREADS,
                      "Expected head_dim multiple of 32 and 1 thread per (head, dim)");
        if (tid < kAttnReductionHeads * kHeadDim) {
            const int h = tid >> 6;
            const int d = tid & 63;
            const int q_head = head_start + h;
            const int lse_base = q_head * inter_cols;

            const float lse = (lane < used)
                ? g.args.attn_lse_intermediates.raw_ptr[lse_base + slot_lane]
                : -CUDART_INF_F;
            const float max_lse = attention::warp_max(lse);
            float w = (lane < used) ? exp2f(lse - max_lse) : 0.0f;
            const float denom = fmaxf(attention::warp_sum(w), 1e-12f);
            w /= denom;

            float out = 0.0f;
            for (int p = 0; p < used; ++p) {
                const float wp = __shfl_sync(0xffffffffu, w, p);
                const int part_slot = ins[5 + p];
                const float val = g.args.attn_out_intermediates.raw_ptr[
                    size_t(lse_base + part_slot) * kHeadDim + d];
                out = fmaf(wp, val, out);
            }

            if (is_terminal) {
                g.args.attn_out.raw_ptr[q_head * kHeadDim + d] = __float2bfloat16_rn(out);
            } else {
                const int dst_slot = lse_base + output_partial_idx;
                g.args.attn_out_intermediates.raw_ptr[size_t(dst_slot) * kHeadDim + d] = out;
                if (d == 0) {
                    g.args.attn_lse_intermediates.raw_ptr[dst_slot] = logf(denom);
                }
            }
        }

        // Slot 6: Publish 4 completed Q heads to OProj barrier.
        megakernel::publish_count(
            g.counter(layer, BARRIER_ROW(opcode), 0), kAttnReductionHeads);
        return 0;
    }
};

}  // namespace llama1b
