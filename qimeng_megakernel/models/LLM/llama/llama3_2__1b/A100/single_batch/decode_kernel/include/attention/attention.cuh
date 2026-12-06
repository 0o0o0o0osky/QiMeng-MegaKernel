#pragma once

#include <megakernel/sm80/attention.cuh>
#include "instruction_list.cuh"

// ============================================================================
// attention.cuh: Ampere single-batch SplitKV attention policy &
// shared primitive bindings for Llama-3.2-1B (GQA=4, head_dim=64, 512 threads).
// ============================================================================

namespace llama1b::attention {

namespace sm80_attn = qimeng_megakernel::ampere::attention;

constexpr int kCacheRows = 384;
constexpr int kScoreTile = 384;

static_assert(kHeadDim == 64 && kQueriesPerKV == 4,
              "Llama-3.2-1B attention expects head_dim=64 and GQA ratio=4");
static_assert(kMaxPartials <= 32,
              "Warp-shuffle reduction requires kMaxPartials <= 32");

using PartialScratch =
    sm80_attn::SplitKvCudaScratch<kHeadDim, kQueriesPerKV, kCacheRows, kScoreTile, kThreads>;

using sm80_attn::warp_max;
using sm80_attn::warp_sum;

__device__ __forceinline__ int preload_history(
        const DecodeStep &g, int layer, int kv_head, int begin, int end,
        PartialScratch &sp) {
    return sm80_attn::preload_kv_history<kHeadDim, kCacheRows, kHeadDim / 8, kThreads>(
        sp.kv_cache[0], sp.kv_cache[1],
        g.k_cache.ptr(layer, begin, kv_head, 0),
        g.v_cache.ptr(layer, begin, kv_head, 0),
        size_t(kKVHeads) * size_t(kHeadDim), begin, end, g.pos_id);
}

__device__ __forceinline__ void cached_attention(
        const DecodeStep &g, int q_head_start, int rows, int part,
        bool terminal, PartialScratch &sp) {
    sm80_attn::cached_attention_cuda<kHeadDim, kQueriesPerKV, kCacheRows, kScoreTile, kThreads>(
        g, q_head_start, rows, part, terminal, sp);
}

__device__ __forceinline__ void streaming_attention(
        const DecodeStep &g, int layer, int kv_head, int q_head_start,
        int begin, int end, int preload_rows, int part, bool terminal,
        PartialScratch &sp) {
    sm80_attn::streaming_attention_cuda<kHeadDim, kQueriesPerKV, kCacheRows, kScoreTile, kThreads>(
        g, layer, kv_head, q_head_start, begin, end, preload_rows, part, terminal, sp);
}

}  // namespace llama1b::attention
