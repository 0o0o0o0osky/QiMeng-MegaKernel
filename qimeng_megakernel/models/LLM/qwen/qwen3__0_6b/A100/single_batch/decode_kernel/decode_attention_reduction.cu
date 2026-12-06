#pragma once

#include "include/attention/attention_reduction.cuh"

namespace qwen {

template <class Config, class Step>
struct AttentionReduceOp {
    static constexpr int opcode = Reduction;
    static constexpr bool publishes_barrier = false;

    struct scratchpad {
        unsigned char dummy;
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char * /*scratch*/) {
        using namespace attention;
        const int layer = ins[1], head = ins[2], capacity = ins[3], count = ins[4];
        if (unsigned(layer) >= kLayers || unsigned(head) >= kQueryHeads ||
            head % kQueriesPerKV != 0 || capacity <= 0 || capacity > kMaxPartials ||
            count <= 0 || count > capacity)
            asm volatile("trap;");
        const int parts = min(capacity, select_num_partials(g.pos_id + 1));
        const int terminal = ins[5 + count], target = ins[6 + count];
        if (unsigned(terminal) > 1 || unsigned(target) >= unsigned(g.attn_lse_intermediates.cols()))
            asm volatile("trap;");
        if (parts == 1)
            return 0;

        const int used = count == capacity ? parts : count;
        if (used > parts)
            asm volatile("trap;");
        const unsigned lane = threadIdx.x % 32;
        const int slot = lane < used ? ins[5 + lane] : 0;
        if (lane < used && unsigned(slot) >= parts)
            asm volatile("trap;");
        const bool ordered = __all_sync(0xffffffff, lane >= used || slot == lane);
        await_count(counter(g, layer, Attention, head), parts);
        if (terminal && ordered && used == parts && (parts == kMergeGroups || parts == 2 * kMergeGroups)) {
            if (parts == kMergeGroups)
                merge_contiguous<kMergeGroups>(g, head);
            else
                merge_contiguous<2 * kMergeGroups>(g, head);
        } else {
            merge_partials(g, head, kQueriesPerKV, used, ins + 5, terminal, target);
        }
        publish_count(counter(g, layer, Reduction, 0), kQueriesPerKV);
        return 0;
    }
};

}  // namespace qwen
