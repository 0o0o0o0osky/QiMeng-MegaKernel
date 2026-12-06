#pragma once

#include <cstddef>
#include <math_constants.h>
#include <megakernel/sm80/attention.cuh>

#include "../../instruction_list.cuh"

// ============================================================================
// attention_state.cuh: SplitKV policy and dynamic SMEM scratchpad layout for
// Qwen1.5-MoE A100 single-batch decode attention.
// ============================================================================

namespace qwen_moe::attention {

namespace sm80_attn = qimeng_megakernel::ampere::attention;

constexpr int kMaxPartials = QWEN_MOE_MAX_PARTIALS;
static_assert(0 < QWEN_MOE_SHORT_KV && QWEN_MOE_SHORT_KV < QWEN_MOE_MEDIUM_KV);
static_assert(1 < QWEN_MOE_MEDIUM_PARTIALS && QWEN_MOE_MEDIUM_PARTIALS < kMaxPartials &&
              kMaxPartials <= kInstructionWidth - 7);

__device__ __forceinline__ int select_num_partials(int kv_len) {
    return kv_len <= QWEN_MOE_SHORT_KV    ? 1
         : kv_len <= QWEN_MOE_MEDIUM_KV   ? QWEN_MOE_MEDIUM_PARTIALS
                                          : kMaxPartials;
}

constexpr int kContextBlock = 16;
constexpr int kGroup = 16;
constexpr int kFeatures = kHeadDim / kGroup;  // 8 bf16 = 16 B per lane
constexpr int kScoreTile = 256;
constexpr int kCacheRows = 128;               // Covers up to kv_len=1024 at P=8 in SMEM
constexpr float kLog2E = sm80_attn::kLog2E;

using sm80_attn::warp_max;
using sm80_attn::warp_sum;

struct alignas(128) SplitKvScratch {
    // 2 * 128 * 16 * 16 B = 64 KiB resident K/V cache window.
    alignas(128) uint4 keys_values[2][kCacheRows][kGroup];
    alignas(16) uint2 query[kQueriesPerKV][32];  // 128 bf16 = 256 B
    alignas(16) float score[kQueriesPerKV][kScoreTile];
    float sum[kQueriesPerKV];
    float maximum[kQueriesPerKV];
    float old_scale[kQueriesPerKV];
    alignas(16) float numerator[kThreads / kGroup][kQueriesPerKV][kHeadDim];
};

static_assert(offsetof(SplitKvScratch, numerator) % alignof(float4) == 0);
static_assert(kHeadDim == 128 && kQueriesPerKV == 1);

}  // namespace qwen_moe::attention
