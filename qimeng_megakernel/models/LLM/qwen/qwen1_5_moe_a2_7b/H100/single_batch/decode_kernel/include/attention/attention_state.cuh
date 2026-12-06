#pragma once

#include <megakernel/sm90/attention.cuh>
#include "../../instruction_list.cuh"

// ============================================================================
// attention_state.cuh: SplitKV policy, warp reductions, and dynamic SMEM
// scratchpad layout for Qwen1.5-MoE MHA single-batch decode attention.
// ============================================================================

namespace qwen_moe::attention {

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
constexpr int kScoreTile = 256;
constexpr int kCacheRows = 128;               // Covers up to kv_len=1024 at P=8 in SMEM

using SplitKvScratch = qimeng_megakernel::hopper::attention::RegisterMhaScratch<
    kHeadDim, kThreads, kScoreTile, kGroup, kCacheRows>;

static_assert(offsetof(SplitKvScratch, numerator) % alignof(float4) == 0);
static_assert(kHeadDim == 128 && kQueriesPerKV == 1);

}  // namespace qwen_moe::attention
