#pragma once

#include "include/attention/attention.cuh"

// ============================================================================
// decode_attention_splitkv.cu: Hopper SplitKV decode attention op
// for Llama-3.2-1B (in-GPU dynamic SplitKV fanout, historical KV preload).
// ============================================================================

namespace llama1b {

template <class Config, class Step>
struct AttentionSplitKvOp {
    static constexpr int opcode = Attention;
    static constexpr bool publishes_barrier = false;

    using scratchpad = attention::PartialScratch;

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        // Slot 1: Parse & bounds validation.
        // [opcode, layer_idx, kv_head_idx, num_partials, partial_idx]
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
        const int parts = min(capacity, g.num_partials());
        if (part >= parts) {
            return 0;  // Excess static slot: zero-cost early exit.
        }

        const int q_head_start = kv_head * kQueriesPerKV;
        const int total_blocks = (kv_len + kKVBlockSize - 1) / kKVBlockSize;
        const int blocks_per_part = (total_blocks + parts - 1) / parts;
        const int begin = part * blocks_per_part * kKVBlockSize;
        const int end = min((part + 1) * blocks_per_part * kKVBlockSize, kv_len);

        // Handle empty tail partitions (additive identities: O=0, LSE=-inf).
        if (begin >= end) {
            if (threadIdx.x < kQueriesPerKV * kHeadDim) {
                const int h = threadIdx.x >> 6;
                const int d = threadIdx.x & 63;
                const int slot = (q_head_start + h) * g.args.attn_lse_intermediates.cols() + part;
                g.args.attn_out_intermediates.raw_ptr[size_t(slot) * kHeadDim + d] = 0.0f;
                if (d == 0) {
                    g.args.attn_lse_intermediates.raw_ptr[slot] = -CUDART_INF_F;
                }
            }
            __syncthreads();
            if (threadIdx.x < kQueriesPerKV) {
                megakernel::publish_count_lane(
                    g.counter(layer, BARRIER_ROW(opcode), q_head_start + threadIdx.x), 1);
            }
            return 0;
        }

        auto &sp = *reinterpret_cast<scratchpad *>(scratch);

        // Slot 2: Preload strictly historical KV rows while waiting for current QKV.
        const int preload_rows = attention::preload_history(g, layer, kv_head, begin, end, sp);
        const bool needs_cur_kv = (end > g.pos_id);

        if (threadIdx.x < kQueriesPerKV) {
            megakernel::acquire_count(
                g.counter(layer, BARRIER_ROW(Qkv), q_head_start + threadIdx.x),
                unsigned(kTilesPerHead));
        } else if (needs_cur_kv && threadIdx.x == kQueriesPerKV) {
            megakernel::acquire_count(
                g.counter(layer, BARRIER_ROW(Qkv), kQueryHeads + kv_head),
                unsigned(kTilesPerHead));
        } else if (needs_cur_kv && threadIdx.x == kQueriesPerKV + 1) {
            megakernel::acquire_count(
                g.counter(layer, BARRIER_ROW(Qkv), kQueryHeads + kKVHeads + kv_head),
                unsigned(kTilesPerHead));
        }
        __syncthreads();

        if (preload_rows > 0) {
            asm volatile("cp.async.wait_group 0;" ::: "memory");
        }

        // Slot 3: Load Q heads (32 uint4s) + current token K/V (16 uint4s) in parallel.
        constexpr int kQVecs = kQueriesPerKV * (kHeadDim / 8);  // 32
        constexpr int kKVVecs = kHeadDim / 8;                   // 8
        const int rows = end - begin;
        const bool load_cur_kv = needs_cur_kv && (g.pos_id - begin) < attention::kCacheRows;

        if (threadIdx.x < kQVecs) {
            const int h = threadIdx.x >> 3;
            const int p = threadIdx.x & 7;
            reinterpret_cast<uint4 *>(sp.q_smem[h])[p] =
                reinterpret_cast<const uint4 *>(
                    g.args.q_post_rope.raw_ptr + (q_head_start + h) * kHeadDim)[p];
        } else if (load_cur_kv && threadIdx.x < kQVecs + kKVVecs) {
            const int p = threadIdx.x - kQVecs;
            sp.kv_cache[0][g.pos_id - begin][p ^ ((g.pos_id - begin) & 7)] =
                reinterpret_cast<const uint4 *>(
                    g.args.k_cache.ptr(layer, g.pos_id, kv_head, 0))[p];
        } else if (load_cur_kv && threadIdx.x < kQVecs + 2 * kKVVecs) {
            const int p = threadIdx.x - (kQVecs + kKVVecs);
            sp.kv_cache[1][g.pos_id - begin][p] =
                reinterpret_cast<const uint4 *>(
                    g.args.v_cache.ptr(layer, g.pos_id, kv_head, 0))[p];
        }
        __syncthreads();

        // Slot 4 & 5: Attention core & direct/intermediate store.
        const bool direct_terminal = (parts == 1);
        if (rows <= attention::kCacheRows) {
            attention::cached_attention(g, q_head_start, rows, part, direct_terminal, sp);
        } else {
            attention::streaming_attention(
                g, layer, kv_head, q_head_start, begin, end,
                preload_rows, part, direct_terminal, sp);
        }

        // Slot 6: Count-conserving publish.
        if (direct_terminal) {
            megakernel::publish_count(
                g.counter(layer, BARRIER_ROW(Reduction), 0), kQueriesPerKV);
        } else {
            __syncthreads();
            if (threadIdx.x < kQueriesPerKV) {
                megakernel::publish_count_lane(
                    g.counter(layer, BARRIER_ROW(opcode), q_head_start + threadIdx.x), 1);
            }
        }
        return 0;
    }
};

}  // namespace llama1b
