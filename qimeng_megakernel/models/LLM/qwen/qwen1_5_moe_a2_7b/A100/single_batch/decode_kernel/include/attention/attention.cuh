#pragma once

#include "attention_state.cuh"

// ============================================================================
// attention.cuh: Ampere (SM80) MHA single-batch SplitKV attention
// core for Qwen1.5-MoE.
// ============================================================================

namespace qwen_moe::attention {

__device__ __forceinline__ void preload_history(
        const DecodeStep &g, size_t cache_offset, int begin, int end,
        SplitKvScratch &s) {
    sm80_attn::preload_kv_history<kHeadDim, kCacheRows, kGroup, kThreads>(
        s.keys_values[0], s.keys_values[1],
        g.k_cache.raw_ptr + cache_offset + size_t(begin) * (kKVHeads * kHeadDim),
        g.v_cache.raw_ptr + cache_offset + size_t(begin) * (kKVHeads * kHeadDim),
        size_t(kKVHeads) * size_t(kHeadDim), begin, end, g.pos_id);
}

template <int Rows>
__device__ __forceinline__ void cached_attention(
        const DecodeStep &g, int head, int length, int part, bool terminal,
        SplitKvScratch &s) {
    sm80_attn::cached_attention_g8<Rows, kHeadDim, kQueriesPerKV, kCacheRows, kScoreTile, kThreads>(
        g, head, length, part, terminal,
        s.keys_values[0], s.keys_values[1], s.query, s.score, s.numerator);
}

__device__ __forceinline__ void attend_partition(
        const DecodeStep &g, int head, size_t cache_offset, int begin, int end,
        int part, bool terminal, SplitKvScratch &s) {
    const int rows = end - begin;
    if (rows <= 32) {
        cached_attention<32>(g, head, rows, part, terminal, s);
    } else if (rows <= 64) {
        cached_attention<64>(g, head, rows, part, terminal, s);
    } else if (rows <= kCacheRows) {
        cached_attention<kCacheRows>(g, head, rows, part, terminal, s);
    } else {
        const int prefetched = min(kCacheRows, end - begin);
        sm80_attn::score_and_accumulate_g16<
            kHeadDim, kQueriesPerKV, kCacheRows, kScoreTile, kThreads, kKVHeads>(
            g, head, cache_offset, begin, end, part, terminal, prefetched,
            s.keys_values[0], s.keys_values[1], s.query, nullptr, nullptr,
            s.score, s.numerator, s.sum, s.maximum, s.old_scale);
    }
}

}  // namespace qwen_moe::attention
