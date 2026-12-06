#pragma once

#include "include/gemm/warp_projection.cuh"
#include "utils.cuh"

#include <megakernel/common/mb_attention.cuh>

namespace qwen_moe_mb {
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
};
static_assert(sizeof(scratchpad) < 96 * 1024);

template <class G>
__device__ __forceinline__ void warp_partial(const G &g, int layer, int batch, int kv_head,
                                              int length, scratchpad &s) {
    const bf16 *q_base = g.q_post_rope.raw_ptr + batch * HIDDEN_DIM +
                         kv_head * GQA_RATIO * HEAD_DIM;
    auto fetch = [&](int tile, int warp) {
        const int pos = tile * TOKENS;
        const long offset = g.kv_index(layer, batch, pos, kv_head, 0);
        mb_attn::stage_kv<TOKENS, HEAD_DIM, 1>(
            s.keys[warp], s.values[warp], g.k_cache.raw_ptr + offset,
            g.v_cache.raw_ptr + offset, min(TOKENS, length - pos));
    };
    mb_attn::warp_partial_mma<TOKENS, HEAD_DIM, GQA_RATIO, WARPS, false, false, false>(
        q_base, g.attn_scale, 0, 1, length, s, fetch);
}

// Keep raw numerator, denominator and maximum until the final merge. The
// same rescaling works for warp-local and device-wide partials.
__device__ inline void merge_weights(const partial *src, int count,
                                     scratchpad &s) {
    mb_attn::merge_weights_subwarp<GQA_RATIO, WARPS, WARPS, false>(src, count, s);
}

__device__ inline float merge_value(const partial *src, int count,
                                    int h, int d, const scratchpad &s) {
    return mb_attn::merge_value<false>(src, count, h, d, s);
}

}  // namespace attention_impl

// One CTA owns the complete softmax for a (batch, KV head) pair. Striding
// covers the second wave at B > 8 without scheduling an inter-CTA merge.
template <class Config, class Globals>
struct decode_attention {
    static constexpr int opcode = OPCODE_ATTENTION;
    using scratchpad = attention_impl::scratchpad;

    static __device__ __forceinline__ int run(const Globals &g, const int *ins,
                                              unsigned char *scratch) {
        using namespace attention_impl;
        static_assert(Config::NUM_THREADS == WARPS * 32 && GQA_RATIO == 1);
        auto &s = *reinterpret_cast<scratchpad *>(scratch);
        int completed = 0;
        for (int item = ins[2]; item < ins[3]; item += ins[4]) {
            const int batch = item / NUM_KV_HEADS;
            const int head = item % NUM_KV_HEADS;
            const int length = g.row_active(batch) ? int(g.position(batch)) + 1 : 0;
            if (length < 0 || length > g.max_seq_len) asm volatile("trap;");
            if (length) {
                warp_partial(g, ins[1], batch, head, length, s);
                __syncthreads();
                merge_weights(s.warps, WARPS, s);
            }
            const int d = threadIdx.x;
            if (d < HEAD_DIM) {
                const bf16 out = length ? __float2bfloat16_rn(
                    merge_value(s.warps, WARPS, 0, d, s) / s.denominator[0])
                    : __float2bfloat16_rn(0.f);
                g.attn_out.raw_ptr[item * HEAD_DIM + d] = out;
                packed_input(g)[fragment_index<HIDDEN_DIM>(batch, head * HEAD_DIM + d)] = out;
            }
            __syncthreads();
            ++completed;
        }
        return completed;
    }
};
}  // namespace qwen_moe_mb
