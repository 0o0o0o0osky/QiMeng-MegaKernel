#pragma once

#include "include/gemm/warp_projection.cuh"
#include "utils.cuh"

#include <megakernel/common/mb_attention.cuh>

namespace qwen_mb {
namespace attention_impl {

constexpr int WARPS = 8;
constexpr int TOKENS = 16;

namespace mb_attn = megakernel::mb_attn;
using kv_tile = mb_attn::KvTile<TOKENS, HEAD_DIM>;
using partial = mb_attn::AttnPartial<GQA_RATIO, HEAD_DIM>;

struct scratchpad {
    kv_tile keys[WARPS], values[WARPS];
    partial warps[WARPS];
    float weights[GQA_RATIO][WARPS], maximum[GQA_RATIO], denominator[GQA_RATIO];
    int last;
};
static_assert(sizeof(scratchpad) <= h100_mb16_config::DYNAMIC_SHARED_MEMORY);
// At most one attention item per SM. The previous layer's down projection
// has retired before QKV, and the next down projection follows this attention.
static_assert(H100_SM_COUNT * sizeof(partial) <=
              PACKED_INPUT_OFFSET * sizeof(bf16));

// The first split owns all stores for this (batch, KV head). Each warp
// handles four adjacent BF16 elements per lane, reducing over the full head.
template <class G>
__device__ __forceinline__ void prepare_heads(const G &g, int layer, int batch,
                                              int head, int pos) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    static_assert(HEAD_DIM == 128 && GQA_RATIO + 2 <= WARPS);
    if (warp >= GQA_RATIO + 2) return;
    const bool query = warp < GQA_RATIO, key = warp == GQA_RATIO;
    const int slot = query ? head * GQA_RATIO + warp :
                     NUM_Q_HEADS + head + (key ? 0 : NUM_KV_HEADS);
    const int d = lane * 4;
    uint2 raw = *reinterpret_cast<const uint2 *>(
        g.qkv_raw.raw_ptr + batch * QKV_OUT_DIM + slot * HEAD_DIM + d);
    if (query || key) {
        auto *x = reinterpret_cast<bf16 *>(&raw);
        const bf16 *gamma = (query ? g.q_norm_weights.raw_ptr : g.k_norm_weights.raw_ptr)
                            + layer * HEAD_DIM + d;
        float squares = 0.f, weighted[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float v = float(x[i]);
            squares = fmaf(v, v, squares);
            weighted[i] = v * float(gamma[i]);
        }
#pragma unroll
        for (int shift = 16; shift; shift >>= 1)
            squares += __shfl_xor_sync(0xffffffff, squares, shift);
        const float inv = rsqrtf(squares / HEAD_DIM + g.rms_norm_eps);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = pos * HEAD_DIM + d + i;
            const float other = (i & 1) ? weighted[i ^ 1] : -weighted[i ^ 1];
            x[i] = __float2bfloat16_rn(inv * fmaf(other, g.rope_sin.raw_ptr[idx],
                                                  weighted[i] * g.rope_cos.raw_ptr[idx]));
        }
    }
    if (query) {
        *reinterpret_cast<uint2 *>(g.q_post_rope.raw_ptr + batch * ATTN_DIM +
                                   slot * HEAD_DIM + d) = raw;
    } else {
        const auto seq = g.kv_index(layer, batch, pos, head, d);
        const auto dec = g.decode_kv_index(layer, batch, pos, head) + d;
        *reinterpret_cast<uint2 *>((key ? g.k_cache.raw_ptr : g.v_cache.raw_ptr) + seq) = raw;
        *reinterpret_cast<uint2 *>((key ? g.k_cache_decode.raw_ptr : g.v_cache_decode.raw_ptr) + dec) = raw;
    }
}

template <class G>
__device__ __forceinline__ void warp_partial(const G &g, int layer, int batch, int kv_head,
                                              int split, int parts, int length, scratchpad &s) {
    const bf16 *q_base = g.q_post_rope.raw_ptr + batch * ATTN_DIM +
                         kv_head * GQA_RATIO * HEAD_DIM;
    auto fetch = [&](int tile, int warp) {
        const int pos = tile * TOKENS;
        const long offset = g.decode_kv_index(layer, batch, pos, kv_head);
        mb_attn::stage_kv<TOKENS, HEAD_DIM, 1>(
            s.keys[warp], s.values[warp], g.k_cache_decode.raw_ptr + offset,
            g.v_cache_decode.raw_ptr + offset, min(TOKENS, length - pos));
    };
    mb_attn::warp_partial_mma<TOKENS, HEAD_DIM, GQA_RATIO, WARPS, true, false, false>(
        q_base, g.attn_scale, split, parts, length, s, fetch);
}

// One warp per token, with a second wave for tokens 8..15. Keep short
// softmax weights in FP32 all the way through the value reduction.
template <class G>
__device__ __forceinline__ float short_attention(const G &g, int layer, int batch,
        int head, int length, float (*scores)[TOKENS]) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const long base = g.decode_kv_index(layer, batch, 0, head);
    const bf16 *query = g.q_post_rope.raw_ptr + (batch * NUM_KV_HEADS + head) *
                        GQA_RATIO * HEAD_DIM;
    for (int t = warp; t < length; t += WARPS) {
        const uint2 key = reinterpret_cast<const uint2 *>(g.k_cache_decode.raw_ptr +
                                                          base + t * HEAD_DIM)[lane];
#pragma unroll
        for (int h = 0; h < GQA_RATIO; ++h) {
            const uint2 q = reinterpret_cast<const uint2 *>(query + h * HEAD_DIM)[lane];
            float dot = 0.f;
#pragma unroll
            for (int i = 0; i < 4; ++i)
                dot = fmaf(float(reinterpret_cast<const bf16 *>(&q)[i]),
                           float(reinterpret_cast<const bf16 *>(&key)[i]), dot);
#pragma unroll
            for (int shift = 16; shift; shift >>= 1)
                dot += __shfl_down_sync(0xffffffff, dot, shift);
            if (lane == 0) scores[h][t] = dot * g.attn_scale;
        }
    }
    __syncthreads();
    if (warp < GQA_RATIO) {
        const float score = lane < length ? scores[warp][lane] : -INFINITY;
        float maximum = score;
#pragma unroll
        for (int shift = 16; shift; shift >>= 1)
            maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, shift));
        const float weight = expf(score - maximum);
        float sum = weight;
#pragma unroll
        for (int shift = 16; shift; shift >>= 1)
            sum += __shfl_xor_sync(0xffffffff, sum, shift);
        if (lane < length) scores[warp][lane] = weight / sum;
    }
    __syncthreads();
    const int h = threadIdx.x / HEAD_DIM, d = threadIdx.x % HEAD_DIM;
    float result = 0.f;
    for (int t = 0; t < length; ++t)
        result = fmaf(scores[h][t], float(g.v_cache_decode.raw_ptr[base + t * HEAD_DIM + d]), result);
    return result;
}

// Keep raw numerator, denominator and maximum until the final merge. The
// same rescaling works for warp-local and device-wide partials.
__device__ inline void merge_weights(const partial *src, int count,
                                     scratchpad &s) {
    mb_attn::merge_weights_subwarp<GQA_RATIO, WARPS, GQA_RATIO * WARPS, false, partial, scratchpad, true>(src, count, s);
}

__device__ inline float merge_value(const partial *src, int count,
                                    int h, int d, const scratchpad &s) {
    return mb_attn::merge_value<false>(src, count, h, d, s);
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
        static_assert(Config::NUM_THREADS == WARPS * 32);
        static_assert(Config::NUM_THREADS == GQA_RATIO * HEAD_DIM);
        const int layer = ins[1], item = ins[2], scheduled_parts = ins[11];
        if (scheduled_parts < 1 || scheduled_parts > WARPS ||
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
        // Clamp before adding one, including INT64_MAX control values.
        const int length = (g.row_active(batch) && pos >= 0)
            ? static_cast<int>(min(pos, long(g.max_seq_len) - 1)) + 1 : 0;
        // Two local waves cover short contexts before a cross-CTA merge pays off.
        constexpr int wave_tokens = WARPS * TOKENS;
        const int parts = length <= 2 * wave_tokens ? 1 :
                          min(scheduled_parts, 1 + (length - 1) / wave_tokens);
        if (split >= parts)
            return 0;
        const int tid = threadIdx.x;
        const int h = tid / HEAD_DIM;
        const int d = tid % HEAD_DIM;
        auto *dst = g.attn_out.raw_ptr + head_item * GQA_RATIO * HEAD_DIM;
        const int packed_offset =
            fragment_index<ATTN_DIM>(batch, kv_head * GQA_RATIO * HEAD_DIM + tid);
        if (!length) {
            dst[tid] = __float2bfloat16_rn(0.f);
            packed_input(g)[packed_offset] = __float2bfloat16_rn(0.f);
            return 1;
        }
        if (split == 0) {
            prepare_heads(g, layer, batch, kv_head, length - 1);
            if (parts > 1)
                publish_count(counter(g, layer, BAR_QK_READY, head_item), 1);
            __syncthreads();
        } else {
            await_count(counter(g, layer, BAR_QK_READY, head_item), 1);
        }
        if (length <= TOKENS) {
            const auto output = __float2bfloat16_rn(short_attention(
                g, layer, batch, kv_head, length, reinterpret_cast<float (*)[TOKENS]>(scratch)));
            dst[tid] = output;
            packed_input(g)[packed_offset] = output;
            return 1;
        }
        auto &s = *reinterpret_cast<scratchpad *>(scratch);
        warp_partial(g, layer, batch, kv_head, split, parts, length, s);
        __syncthreads();
        merge_weights(s.warps, WARPS, s);
        float value = merge_value(s.warps, WARPS, h, d, s);
        if (parts > 1) {
            auto *global = reinterpret_cast<partial *>(g.down_partials.raw_ptr) +
                           head_item * scheduled_parts;
            global[split].value[h][d] = value;
            if (d == 0) {
                global[split].maximum[h] = s.maximum[h];
                global[split].denominator[h] = s.denominator[h];
            }
            __syncthreads();
            if (tid == 0) {
                // Split heads require at least two CTAs. At most 8 rows of
                // 8 KV heads can split on the 132-SM grid.
                static_assert((H100_SM_COUNT / (2 * NUM_KV_HEADS)) * NUM_KV_HEADS <= BARRIER_SLOTS);
                auto *split_counter = counter(g, layer, BAR_ATTN_SPLIT, head_item);
                unsigned prior;
                asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], 1;"
                             : "=r"(prior) : "l"(split_counter) : "memory");
                s.last = prior + 1 == parts;
            }
            __syncthreads();
            if (!s.last)
                return 0;
            merge_weights(global, parts, s);
            value = merge_value(global, parts, h, d, s);
        }
        const auto output = __float2bfloat16_rn(value / s.denominator[h]);
        dst[tid] = output;
        packed_input(g)[packed_offset] = output;
        return 1;
    }
};

}  // namespace qwen_mb
