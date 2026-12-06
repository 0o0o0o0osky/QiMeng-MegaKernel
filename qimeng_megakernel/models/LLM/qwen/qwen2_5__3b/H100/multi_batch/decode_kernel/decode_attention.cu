#pragma once

#include "include/gemm/warp_projection.cuh"
#include "utils.cuh"

#include <megakernel/common/mb_attention.cuh>

namespace qwen_mb {
namespace attention_impl {

// Four warps stage separate 16 x 128 K/V tiles. All eight CTA warps
// participate in the FP32 merge and epilogue.
constexpr int KV_WARPS = 4;
constexpr int MAX_SPLITS = H100_SM_COUNT / (2 * NUM_KV_HEADS);
constexpr int TOKENS = 16;

namespace mb_attn = megakernel::mb_attn;
using kv_tile = mb_attn::KvTile<TOKENS, HEAD_DIM>;
using partial = mb_attn::AttnPartial<GQA_RATIO, HEAD_DIM>;

struct scratchpad {
    kv_tile keys[KV_WARPS], values[KV_WARPS];
    partial warps[KV_WARPS];
    float weights[GQA_RATIO][MAX_SPLITS], maximum[GQA_RATIO], denominator[GQA_RATIO];
    int last;
};
static_assert(sizeof(scratchpad) <= 50 * 1024);
static_assert(sizeof(partial) == ATTN_PARTIAL_FLOATS * sizeof(float));

template <class G>
__device__ __forceinline__ void warp_partial(const G &g, int layer, int batch, int kv_head,
                                              int split, int parts, int length, scratchpad &s) {
    const bf16 *q_base = g.q_post_rope.raw_ptr + batch * HIDDEN_DIM +
                         kv_head * GQA_RATIO * HEAD_DIM;
    auto fetch = [&](int tile, int warp) {
        const int pos = tile * TOKENS;
        const long offset = g.kv_index(layer, batch, pos, kv_head, 0);
        mb_attn::stage_kv<TOKENS, HEAD_DIM, NUM_KV_HEADS, true>(
            s.keys[warp], s.values[warp], g.k_cache.raw_ptr + offset,
            g.v_cache.raw_ptr + offset, min(TOKENS, length - pos));
    };
    mb_attn::warp_partial_mma<TOKENS, HEAD_DIM, GQA_RATIO, KV_WARPS, true, false, true>(
        q_base, g.attn_scale, split, parts, length, s, fetch);
}

// Keep raw numerator, denominator and maximum until the final merge. The
// same rescaling works for warp-local and device-wide partials.
__device__ inline void merge_weights(const partial *src, int count,
                                     scratchpad &s) {
    mb_attn::merge_weights_warps<MAX_SPLITS>(src, count, s);
}

__device__ inline float merge_value(const partial *src, int count,
                                    int h, int d, const scratchpad &s) {
    return mb_attn::merge_value<true>(src, count, h, d, s);
}

}  // namespace attention_impl

// The last CTA to finish a KV head merges its split results. Slots are
// indexed by split, giving deterministic summation order independent of SM timing.
template <class Config, class Globals>
struct decode_attention {
    static constexpr int opcode = OPCODE_ATTENTION;
    using scratchpad = attention_impl::scratchpad;

    static __device__ __forceinline__ int run(const Globals &g, const int *ins,
                                              unsigned char *scratch) {
        using namespace attention_impl;
        static_assert(Config::NUM_THREADS == GQA_RATIO * 32);
        static_assert(HEAD_DIM % 32 == 0);
        static_assert(BATCH_CAPACITY * NUM_KV_HEADS <= BARRIER_SLOTS);
        constexpr int values_per_lane = HEAD_DIM / 32;
        const int layer = ins[1], item = ins[2], scheduled_parts = ins[11];
        if (scheduled_parts < 1 || scheduled_parts > MAX_SPLITS ||
            static_cast<unsigned>(item) >= H100_SM_COUNT) {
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
        const int length = (g.row_active(batch) && pos >= 0 && pos < g.max_seq_len)
            ? static_cast<int>(pos) + 1 : 0;
        const int tiles = (length + TOKENS - 1) / TOKENS;
        // One CTA can cover short contexts. Beyond it use a tile per CTA,
        // up to the one-wave grid budget for this logical batch.
        const int parts = tiles <= 2 ? 1 : min(scheduled_parts, tiles);
        if (split >= parts)
            return 0;

        const int tid = threadIdx.x;
        const int h = tid / 32;
        const int lane = tid % 32;
        const int first_row = kv_head * GQA_RATIO * HEAD_DIM + h * HEAD_DIM;
        auto *dst = g.attn_out.raw_ptr + batch * HIDDEN_DIM + first_row;
        auto store = [&](int d, float value) {
            const auto output = __float2bfloat16_rn(value);
            dst[d] = output;
            packed_input(g)[fragment_index<HIDDEN_DIM>(batch, first_row + d)] = output;
        };
        if (!length) {
#pragma unroll
            for (int i = 0; i < values_per_lane; ++i)
                store(i * 32 + lane, 0.f);
            return 1;
        }

        auto &s = *reinterpret_cast<scratchpad *>(scratch);
        if (tid < KV_WARPS * 32)
            warp_partial(g, layer, batch, kv_head, split, parts, length, s);
        __syncthreads();
        // All the tile assignments within a split are contiguous, so only
        // the first min(KV_WARPS, split_tiles) slots hold nonempty results.
        const int split_tiles = tiles * (split + 1) / parts - tiles * split / parts;
        const int warp_count = min(KV_WARPS, split_tiles);
        // A single contributing warp already has the complete local partial.
        if (warp_count > 1)
            merge_weights(s.warps, warp_count, s);

        const partial *src = s.warps;
        int count = warp_count;
        if (parts > 1) {
            auto *global = reinterpret_cast<partial *>(g.attn_partials.raw_ptr) +
                           head_item * scheduled_parts;
#pragma unroll
            for (int i = 0; i < values_per_lane; ++i) {
                const int d = i * 32 + lane;
                global[split].value[h][d] = merge_value(src, count, h, d, s);
            }
            if (lane == 0) {
                global[split].maximum[h] =
                    warp_count == 1 ? s.warps[0].maximum[h] : s.maximum[h];
                global[split].denominator[h] =
                    warp_count == 1 ? s.warps[0].denominator[h] : s.denominator[h];
            }
            __syncthreads();
            if (tid == 0) {
                unsigned prior;
                auto *split_counter = counter(g, layer, BAR_ATTN_SPLIT, head_item);
                asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                             : "=r"(prior) : "l"(split_counter) : "memory");
                s.last = prior + 1 == parts;
            }
            __syncthreads();
            if (!s.last)
                return 0;
            src = global;
            count = parts;
            merge_weights(src, count, s);
        }
        const float denominator = count == 1 ? src[0].denominator[h] : s.denominator[h];
#pragma unroll
        for (int i = 0; i < values_per_lane; ++i) {
            const int d = i * 32 + lane;
            store(d, merge_value(src, count, h, d, s) / denominator);
        }
        return 1;
    }
};

}  // namespace qwen_mb
