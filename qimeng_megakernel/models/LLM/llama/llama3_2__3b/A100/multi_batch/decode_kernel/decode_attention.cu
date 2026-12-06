#pragma once

#include <megakernel/sm80/mb_attention.cuh>
#include "utils.cuh"

namespace llama_mb {
namespace attention_impl {

namespace mb_attn = qimeng_megakernel::ampere::mb_attn;

constexpr int WARPS = 8;
constexpr int TOKENS = 8;

using kv_tile = mb_attn::KvTile<TOKENS, HEAD_DIM>;
using partial = mb_attn::AttnPartial<GQA_RATIO, HEAD_DIM>;

struct scratchpad {
    kv_tile keys[WARPS], values[WARPS];
    partial warps[WARPS];
    float weights[GQA_RATIO][WARPS], maximum[GQA_RATIO], denominator[GQA_RATIO];
    int last;
};
static_assert(sizeof(scratchpad) <= 48 * 1024);
static_assert(A100_SM_COUNT * sizeof(partial) <=
              BATCH_CAPACITY * INTERMEDIATE_DIM * sizeof(bf16));

template <class G>
__device__ inline void warp_partial(const G &g, int layer, int batch, int kv_head,
                                    int split, int parts, int length, scratchpad &s) {
    auto fetch = [&](int tile, int warp) {
        const int pos = tile * TOKENS;
        const long offset = g.kv_index(layer, batch, pos, kv_head, 0);
        mb_attn::stage_kv<TOKENS, HEAD_DIM, NUM_KV_HEADS>(
            s.keys[warp], s.values[warp],
            g.k_cache.raw_ptr + offset, g.v_cache.raw_ptr + offset,
            min(TOKENS, length - pos));
    };
    const bf16 *q_base =
        g.q_post_rope.raw_ptr + batch * HIDDEN_DIM + kv_head * GQA_RATIO * HEAD_DIM;
    mb_attn::warp_partial_mma<TOKENS, HEAD_DIM, GQA_RATIO, WARPS, true, false, false>(
        q_base, g.attn_scale, split, parts, length, s, fetch);
}

__device__ inline void merge_weights(const partial *src, int count, scratchpad &s) {
    static_assert(GQA_RATIO * WARPS <= 32);
    mb_attn::merge_weights_subwarp<GQA_RATIO, WARPS, 32, true>(src, count, s);
}

__device__ inline float merge_value(const partial *src, int count,
                                    int h, int d, const scratchpad &s) {
    return mb_attn::merge_value<false>(src, count, h, d, s);
}

}  // namespace attention_impl

template <class Config, class Globals>
struct decode_attention {
    static constexpr int opcode = OPCODE_ATTENTION;
    static constexpr bool publishes_barrier = true;
    using scratchpad = attention_impl::scratchpad;

    static __device__ __forceinline__ int run(const Globals &g, const int *ins,
                                              unsigned char *scratch) {
        int completed = 0;
        for (int item = ins[2]; item < ins[3]; item += ins[4]) {
            completed += run_item(g, ins, item, scratch);
            if (item + ins[4] < ins[3]) __syncthreads();
        }
        return completed;
    }

    static __device__ __forceinline__ int run_item(const Globals &g, const int *ins,
                                                   int item, unsigned char *scratch) {
        using namespace attention_impl;
        static_assert(Config::NUM_THREADS == WARPS * 32);
        constexpr int output_width = GQA_RATIO * HEAD_DIM;
        const int layer = ins[1], scheduled_parts = ins[11];
        if (scheduled_parts < 1 || scheduled_parts > WARPS) {
            asm volatile("trap;");
            return 0;
        }
        const int head_item = item / scheduled_parts;
        const int split = item % scheduled_parts;
        const int batch = head_item / NUM_KV_HEADS;
        const int kv_head = head_item % NUM_KV_HEADS;
        if (batch >= g.batch_size) {
            asm volatile("trap;");
            return 0;
        }
        const long pos = g.position(batch);
        const int length = (g.row_active(batch) && pos >= 0)
            ? static_cast<int>(min(pos, long(g.max_seq_len) - 1)) + 1 : 0;
        constexpr int wave_tokens = WARPS * TOKENS;
        const int parts = length <= 2 * wave_tokens ? 1 :
                          min(scheduled_parts, 1 + (length - 1) / wave_tokens);
        if (split >= parts)
            return 0;
        const int tid = threadIdx.x;
        auto *dst = g.attn_out.raw_ptr + head_item * output_width;
        const int head_offset = kv_head * output_width;
        if (!length) {
            for (int i = tid; i < output_width; i += Config::NUM_THREADS) {
                dst[i] = __float2bfloat16_rn(0.f);
                packed_input(g)[fragment_index<HIDDEN_DIM>(batch, head_offset + i)] = dst[i];
            }
            return 1;
        }
        auto &s = *reinterpret_cast<scratchpad *>(scratch);
        warp_partial(g, layer, batch, kv_head, split, parts, length, s);
        __syncthreads();
        merge_weights(s.warps, WARPS, s);
        const partial *result = s.warps;
        int count = WARPS;
        if (parts > 1) {
            auto *global = reinterpret_cast<partial *>(g.down_partials.raw_ptr) +
                           head_item * scheduled_parts;
            for (int i = tid; i < output_width; i += Config::NUM_THREADS) {
                const int h = i / HEAD_DIM, d = i % HEAD_DIM;
                global[split].value[h][d] = merge_value(s.warps, WARPS, h, d, s);
                if (d == 0) {
                    global[split].maximum[h] = s.maximum[h];
                    global[split].denominator[h] = s.denominator[h];
                }
            }
            __syncthreads();
            if (tid == 0) {
                constexpr int overflow_start = 2;
                static_assert(BAR_ATTN_SPLIT < BARRIER_ROWS && BAR_ATTENTION < BARRIER_ROWS);
                static_assert(A100_SM_COUNT / 2 <= 2 * BARRIER_SLOTS - overflow_start);
                const bool overflow = head_item >= BARRIER_SLOTS;
                const int row = overflow ? BAR_ATTENTION : BAR_ATTN_SPLIT;
                const int slot = overflow ? head_item - BARRIER_SLOTS + overflow_start : head_item;
                auto *split_counter = counter(g, layer, row, slot);
                unsigned prior;
                asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                             : "=r"(prior) : "l"(split_counter) : "memory");
                s.last = prior + 1 == parts;
            }
            __syncthreads();
            if (!s.last)
                return 0;
            merge_weights(global, parts, s);
            result = global;
            count = parts;
        }
        for (int i = tid; i < output_width; i += Config::NUM_THREADS) {
            const int h = i / HEAD_DIM, d = i % HEAD_DIM;
            const float value = merge_value(result, count, h, d, s);
            const auto output = __float2bfloat16_rn(value / s.denominator[h]);
            dst[i] = output;
            packed_input(g)[fragment_index<HIDDEN_DIM>(batch, head_offset + i)] = output;
        }
        return 1;
    }
};

}  // namespace llama_mb
