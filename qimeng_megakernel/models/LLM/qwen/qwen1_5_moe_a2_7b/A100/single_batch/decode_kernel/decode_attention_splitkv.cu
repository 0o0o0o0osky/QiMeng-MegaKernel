#pragma once

#include "include/attention/attention.cuh"
#include "include/attention/attention_reduction.cuh"

// ============================================================================
// Opcode 2 — DecodeAttentionSplitKV (MHA: GQA == 1)
//   ins = [2, layer, kv_head, num_partials, partial_idx]
// ============================================================================

namespace qwen_moe {

template <class Config, class Step>
struct DecodeAttnSplitKvOp {
    static constexpr int opcode = Attention;
    static constexpr bool publishes_barrier = false;

    static constexpr int kKSlotBase = kQueryHeads;
    static constexpr int kVSlotBase = kQueryHeads + kKVHeads;

    using scratchpad = attention::SplitKvScratch;

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using namespace attention;

        // Slot 1: Parse + bounds validation + dynamic SplitKV fanout
        const int layer = ins[1];
        const int kv_head = ins[2];
        const int capacity = ins[3];
        const int part = ins[4];
        if (unsigned(layer) >= unsigned(kLayers) ||
            unsigned(kv_head) >= unsigned(kKVHeads) ||
            capacity <= 0 || capacity > kMaxPartials ||
            unsigned(part) >= unsigned(capacity)) {
            asm volatile("trap;");
        }

        const int kv_len = g.pos_id + 1;
        const int active_parts = min(capacity, select_num_partials(kv_len));
        if (part >= active_parts) {
            return 0;
        }

        const int q_head = kv_head;
        const int total_blocks = (kv_len + kContextBlock - 1) / kContextBlock;
        const int blocks_per_part = (total_blocks + active_parts - 1) / active_parts;
        const int begin = part * blocks_per_part * kContextBlock;
        const int end = min((part + 1) * blocks_per_part * kContextBlock, kv_len);

        // Slot 2: Preload immutable historical KV rows BEFORE waiting on Q/K/V
        auto &sp = *reinterpret_cast<scratchpad *>(scratch);
        const size_t cache_offset =
            size_t(layer) * g.k_cache.template stride<0>() + size_t(kv_head) * kHeadDim;

        if (begin < end) {
            preload_history(g, cache_offset, begin, end, sp);
        }

        // Wait in parallel on Q, K, V barriers for this MHA head (lanes 0, 1, 2)
        if (threadIdx.x == 0) {
            megakernel::acquire_count(counter(g, layer, Qkv, q_head), kBlocksPerHead);
        } else if (threadIdx.x == 1) {
            megakernel::acquire_count(counter(g, layer, Qkv, kKSlotBase + kv_head), kBlocksPerHead);
        } else if (threadIdx.x == 2) {
            megakernel::acquire_count(counter(g, layer, Qkv, kVSlotBase + kv_head), kBlocksPerHead);
        }

        if (begin >= end) {
            __syncthreads();
            write_empty_partial(g, q_head, part);
            megakernel::publish_count(counter(g, layer, Attention, q_head), 1);
            return 0;
        }

        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        // Slot 3: Load Q head and current-token K/V (if within the SMEM window)
        const int tid = threadIdx.x;
        if (tid < 32) {
            sp.query[0][tid] =
                reinterpret_cast<const uint2 *>(g.q_post_rope.raw_ptr + q_head * kHeadDim)[tid];
        } else if (tid < 64 && g.pos_id >= begin && g.pos_id < min(end, begin + kCacheRows)) {
            const int local_row = g.pos_id - begin;
            const size_t cur_off = cache_offset + size_t(g.pos_id) * (kKVHeads * kHeadDim);
            if (tid < 48) {
                const int p = tid - 32;
                sp.keys_values[0][local_row][p] =
                    reinterpret_cast<const uint4 *>(g.k_cache.raw_ptr + cur_off)[p];
            } else {
                const int p = tid - 48;
                sp.keys_values[1][local_row][p] =
                    reinterpret_cast<const uint4 *>(g.v_cache.raw_ptr + cur_off)[p];
            }
        }
        __syncthreads();

        // Slot 4 & 5: Attention core + store
        const bool direct_terminal = (active_parts == 1);
        attend_partition(g, q_head, cache_offset, begin, end, part, direct_terminal, sp);

        // Slot 6: Cross-SM release publish (count-conserving across P=1 vs P>1)
        if (direct_terminal) {
            megakernel::publish_count(counter(g, layer, Reduction, 0), 1);
        } else {
            megakernel::publish_count(counter(g, layer, Attention, q_head), 1);
        }
        return 0;
    }
};

}  // namespace qwen_moe
