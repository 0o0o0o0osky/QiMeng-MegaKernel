#pragma once

#include "include/attention/attention.cuh"

// ============================================================================
// decode_attention_reduction.cu: Hopper fixed-order SplitKV
// reduction for Llama-3.2-3B (4 query heads x 128 head_dim = 512 threads).
// ============================================================================

namespace llama3b {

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
            unsigned(output_partial_idx) >= unsigned(kAttnIntermediateCols)) {
            asm volatile("trap;");
        }

        const int parts = min(capacity, select_num_partials(g.pos_id + 1));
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
        if (lane < used && unsigned(slot_lane) >= unsigned(kAttnIntermediateCols)) {
            asm volatile("trap;");
        }

        // Slot 2: Parallel acquire for all 4 query heads covered by this reduction.
        if (tid < kAttnReductionHeads) {
            megakernel::acquire_count(
                g.counter(layer, BARRIER_ROW(Attention), head_start + tid),
                unsigned(parts));
        }
        __syncthreads();

        // Slot 4 & 5: Fixed-order warp-shuffle LSE/O merge (4 * 128 = 512 threads).
        static_assert(kAttnReductionHeads * kHeadDim == Config::NUM_THREADS,
                      "Expected 1 thread per (head, dim) output element");
        const int h = tid / kHeadDim;
        const int d = tid % kHeadDim;
        const int q_head = head_start + h;
        qimeng_megakernel::hopper::attention::reduce_partial_element<kHeadDim>(
            g, q_head, d, lane, used, ins + 5, slot_lane,
            g.attn_lse_intermediates.cols(), is_terminal, output_partial_idx);

        // Slot 6: Publish 4 completed Q heads to OProj barrier.
        megakernel::publish_count(
            g.counter(layer, BARRIER_ROW(opcode), 0), kAttnReductionHeads);
        return 0;
    }
};

}  // namespace llama3b
