#pragma once

#include <megakernel/sm90/attention.cuh>
#include "../../instruction_list.cuh"

namespace qwen::attention {

// The Makefile obtains these constants from decode_schedule/model_config.py.
constexpr int kMaxPartials = QWEN_MAX_PARTIALS;
static_assert(0 < QWEN_SHORT_KV && QWEN_SHORT_KV < QWEN_MEDIUM_KV);
static_assert(1 < QWEN_MEDIUM_PARTIALS && QWEN_MEDIUM_PARTIALS < kMaxPartials &&
              kMaxPartials <= kInstructionWidth - 7);
__device__ __forceinline__ int select_num_partials(int kv_len) {
    return kv_len <= QWEN_SHORT_KV ? 1 : kv_len <= QWEN_MEDIUM_KV ? QWEN_MEDIUM_PARTIALS
                                                                  : kMaxPartials;
}

constexpr int kContextBlock = 16;

using qimeng_megakernel::hopper::attention::warp_max;
using qimeng_megakernel::hopper::attention::warp_sum;

constexpr int kGroup = 16;
constexpr int kFeatures = kHeadDim / kGroup;

constexpr int kScoreTile = 256;
constexpr int kCacheRows = 256;
using CacheTile = qimeng_megakernel::hopper::attention::KvCacheTile<kCacheRows, kGroup>;
static_assert(sizeof(CacheTile) <= kDynamicSharedBytes);

__device__ __forceinline__ CacheTile &cache_tile() {
    return qimeng_megakernel::hopper::attention::dynamic_kv_cache<kCacheRows, kGroup>();
}

using PartialScratch = qimeng_megakernel::hopper::attention::RegisterGqaScratch<
    kHeadDim, kThreads, kScoreTile, kGroup, kQueriesPerKV>;
static_assert(offsetof(PartialScratch, numerator) % alignof(float4) == 0);

} // namespace qwen::attention
