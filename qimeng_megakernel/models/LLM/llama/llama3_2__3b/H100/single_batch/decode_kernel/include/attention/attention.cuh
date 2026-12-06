#pragma once

#include <megakernel/sm90/attention.cuh>

#include "instruction_list.cuh"

namespace llama3b::attention {

constexpr int kCacheRows = 256;
constexpr int kScoreTile = 256;
constexpr int kPvGroups = kThreads / (kHeadDim / 2);  // 512 / 64 = 8

static_assert(kHeadDim == 128 && kQueriesPerKV == 3,
              "Llama-3.2-3B attention expects head_dim=128 and GQA ratio=3");
static_assert(kThreads % (kHeadDim / 2) == 0 && kPvGroups == 8,
              "Expected 512 threads / 64 half-head cols = 8 PV groups");
static_assert(kMaxPartials <= 32,
              "Warp-shuffle reduction requires kMaxPartials <= 32");

using qimeng_megakernel::hopper::attention::kLog2E;
using qimeng_megakernel::hopper::attention::warp_max;
using qimeng_megakernel::hopper::attention::warp_sum;
using PartialScratch = qimeng_megakernel::hopper::attention::GqaScratch<
    kHeadDim, kQueriesPerKV, kThreads, kCacheRows, kScoreTile>;

__device__ __forceinline__ int preload_history(
        const DecodeStep &g, int layer, int kv_head, int begin, int end,
        PartialScratch &sp) {
    return qimeng_megakernel::hopper::attention::preload_gqa_history<kKVHeads>(
        g.k_cache, g.v_cache, g.pos_id, layer, kv_head, begin, end, sp);
}

using qimeng_megakernel::hopper::attention::cached_gqa_attention;
using qimeng_megakernel::hopper::attention::streaming_gqa_attention;

}  // namespace llama3b::attention
