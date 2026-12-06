#pragma once
#include "attention_prepare.cuh"

namespace qwen::attention {

template <int Rows>
__device__ __forceinline__ void cached_attention(
        const DecodeStep &g, int head, int length, int part, bool terminal,
        AttentionScratch &all) {
    sm80_attn::cached_attention_g8<Rows, kHeadDim, kQueriesPerKV, kCacheRows, kScoreTile, kThreads>(
        g, head, length, part, terminal,
        all.cache.keys_values[0], all.cache.keys_values[1],
        all.partial.query, all.partial.score, all.partial.numerator);
}

__device__ __forceinline__ void score_and_accumulate(
        const DecodeStep &g, int head, size_t cache_offset, int begin, int end,
        int part, bool terminal, int prefetched, AttentionScratch &all) {
    auto &s = all.partial;
    sm80_attn::score_and_accumulate_g16<
        kHeadDim, kQueriesPerKV, kCacheRows, kScoreTile, kThreads, kKVHeads>(
        g, head, cache_offset, begin, end, part, terminal, prefetched,
        all.cache.keys_values[0], all.cache.keys_values[1],
        s.query, s.current_k, s.current_v,
        s.score, s.numerator, s.sum, s.maximum, s.old_scale);
}

__device__ __forceinline__ void attend_partition(
        const DecodeStep &g, int head, size_t offset, int begin, int end,
        int part, bool terminal, AttentionScratch &all) {
    const int rows = end - begin;
    if (rows <= 32) {
        cached_attention<32>(g, head, rows, part, terminal, all);
    } else if (rows <= 64) {
        cached_attention<64>(g, head, rows, part, terminal, all);
    } else if (rows <= 128) {
        cached_attention<128>(g, head, rows, part, terminal, all);
    } else if (rows <= kCacheRows) {
        cached_attention<kCacheRows>(g, head, rows, part, terminal, all);
    } else {
        score_and_accumulate(g, head, offset, begin, end, part, terminal,
                             min(kCacheRows, int(g.pos_id) - begin), all);
    }
}

}  // namespace qwen::attention
