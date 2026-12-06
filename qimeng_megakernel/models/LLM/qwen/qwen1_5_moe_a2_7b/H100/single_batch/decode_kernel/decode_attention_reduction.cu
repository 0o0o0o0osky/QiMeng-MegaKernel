#pragma once

#include "include/attention/attention_reduction.cuh"

// ============================================================================
// Opcode 3 — DecodeAttentionReduction (1 head per instruction)
//   ins = [3, layer, head_start, num_partials, list_len, reduction_list...,
//          is_terminal, output_partial_idx]
// ============================================================================

namespace qwen_moe {

template <class Config, class Step>
struct DecodeAttnReductionOp {
    static constexpr int opcode = Reduction;
    static constexpr bool publishes_barrier = false;

    struct scratchpad {
        unsigned char dummy;
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char * /*scratch*/) {
        using namespace attention;

        // Slot 1: Parse + bounds validation + skip when active_parts == 1
        const int layer = ins[1];
        const int head = ins[2];
        const int capacity = ins[3];
        const int list_len = ins[4];
        if (unsigned(layer) >= unsigned(kLayers) ||
            unsigned(head) >= unsigned(kQueryHeads) ||
            capacity <= 0 || capacity > kMaxPartials ||
            list_len <= 0 || list_len > kInstructionWidth - 7) {
            asm volatile("trap;");
        }

        const int active_parts = min(capacity, select_num_partials(g.pos_id + 1));
        if (active_parts == 1) {
            return 0;
        }

        const int used_parts = (list_len == capacity) ? active_parts : list_len;
        const int *reduction_list = ins + 5;
        const bool is_terminal = ins[5 + list_len] != 0;
        const int output_partial_idx = ins[6 + list_len];
        const int workspace_cols = g.attn_lse_intermediates.cols();
        if (!is_terminal && unsigned(output_partial_idx) >= unsigned(workspace_cols)) {
            asm volatile("trap;");
        }
        for (int i = 0; i < used_parts; ++i) {
            if (unsigned(reduction_list[i]) >= unsigned(workspace_cols)) {
                asm volatile("trap;");
            }
        }

        // Slot 2: Wait for all active partials of this head
        megakernel::await_count(counter(g, layer, Attention, head), unsigned(active_parts));

        // Slot 4 & 5: Fixed-order warp-shuffle LSE merge + store
        merge_partials(g, head, used_parts, reduction_list, is_terminal, output_partial_idx);

        // Slot 6: Publish completed Q head to OProj barrier on terminal merge
        if (is_terminal) {
            megakernel::publish_count(counter(g, layer, Reduction, 0), 1);
        }
        return 0;
    }
};

}  // namespace qwen_moe
