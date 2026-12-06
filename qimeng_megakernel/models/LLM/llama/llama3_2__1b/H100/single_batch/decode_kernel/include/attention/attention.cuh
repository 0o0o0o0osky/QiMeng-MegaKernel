#pragma once

#include <megakernel/sm90/attention.cuh>

#include "instruction_list.cuh"

namespace llama1b::attention {

constexpr int kCacheRows = 512;
constexpr int kScoreTile = 512;
constexpr int kPvGroups = kThreads / (kHeadDim / 2);  // 512 / 32 = 16

static_assert(kHeadDim == 64 && kQueriesPerKV == 4,
              "Llama-3.2-1B attention expects head_dim=64 and GQA ratio=4");
static_assert(kThreads % (kHeadDim / 2) == 0 && kPvGroups == 16,
              "Expected 512 threads / 32 half-head cols = 16 PV groups");
static_assert(kMaxPartials <= 32,
              "Warp-shuffle reduction requires kMaxPartials <= 32");

using qimeng_megakernel::hopper::attention::kLog2E;
using qimeng_megakernel::hopper::attention::warp_max;
using qimeng_megakernel::hopper::attention::warp_sum;
struct PartialScratch : qimeng_megakernel::hopper::attention::GqaScratch<
    kHeadDim, kQueriesPerKV, kThreads, kCacheRows, kScoreTile> {};

__device__ __forceinline__ int preload_history(
        const DecodeStep &g, int layer, int kv_head, int begin, int end,
        PartialScratch &sp) {
    return qimeng_megakernel::hopper::attention::preload_gqa_history<kKVHeads>(
        g.args.k_cache, g.args.v_cache, g.pos_id, layer, kv_head, begin, end, sp);
}

__device__ __forceinline__ void cached_attention(
        const DecodeStep &g, int q_head_start, int rows, int part,
        bool terminal, PartialScratch &sp) {
    qimeng_megakernel::hopper::attention::cached_gqa64(
        g, q_head_start, rows, part, terminal, sp);
}

__device__ __noinline__ void streaming_attention(
        const DecodeStep &g, int layer, int kv_head, int q_head_start,
        int begin, int end, int preload_rows, int part, bool terminal,
        PartialScratch &sp) {
    qimeng_megakernel::hopper::attention::streaming_gqa64(
        g, layer, kv_head, q_head_start, begin, end, preload_rows, part, terminal, sp);
}

}  // namespace llama1b::attention
