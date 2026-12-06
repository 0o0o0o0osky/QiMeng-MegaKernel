#pragma once

#include <cstddef>
#include <math_constants.h>
#include <megakernel/sm80/attention.cuh>

#include "../../instruction_list.cuh"

namespace qwen::attention {

namespace sm80_attn = qimeng_megakernel::ampere::attention;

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

using sm80_attn::warp_max;
__device__ __forceinline__ float sum32(float value) { return sm80_attn::warp_sum(value); }

constexpr int kGroup = 16;
constexpr int kFeatures = kHeadDim / kGroup;

constexpr int kScoreTile = 256;
constexpr int kCacheRows = 192;
struct alignas(128) CacheTile {
    uint4 keys_values[2][kCacheRows][kGroup];
};
static_assert(sizeof(CacheTile) <= kStageRingBytes);

struct alignas(16) PartialScratch {
    alignas(16) uint2 query[kQueriesPerKV][32];
    alignas(16) uint2 current_k[32], current_v[32];
    float score[kQueriesPerKV][kScoreTile];
    float sum[kQueriesPerKV], maximum[kQueriesPerKV], old_scale[kQueriesPerKV];
    alignas(16) float numerator[kThreads / kGroup][kQueriesPerKV][kHeadDim];
};
static_assert(offsetof(PartialScratch, numerator) % alignof(float4) == 0);

struct alignas(128) AttentionScratch {
    CacheTile cache;
    PartialScratch partial;
};

}  // namespace qwen::attention
