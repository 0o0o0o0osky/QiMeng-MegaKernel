#pragma once

#include <cstddef>
#include <math_constants.h>
#include <megakernel/sm80/attention.cuh>

#include "../../instruction_list.cuh"

// ============================================================================
// attention_state.cuh: Shared SplitKV policy and warp helpers for Qwen2.5-3B
// A100 single-batch decode attention.
// ============================================================================

namespace qwen25::attention {

namespace sm80_attn = qimeng_megakernel::ampere::attention;

constexpr int kMaxPartials = QWEN_MAX_PARTIALS;
static_assert(0 < QWEN_SPLITKV_KV_0 && QWEN_SPLITKV_KV_0 < QWEN_SPLITKV_KV_1 &&
              QWEN_SPLITKV_KV_1 < QWEN_SPLITKV_KV_2 && QWEN_SPLITKV_KV_2 < QWEN_SPLITKV_KV_3);
static_assert(QWEN_SPLITKV_P_0 == 1 && QWEN_SPLITKV_P_0 < QWEN_SPLITKV_P_1 &&
              QWEN_SPLITKV_P_1 < QWEN_SPLITKV_P_2 && QWEN_SPLITKV_P_2 < QWEN_SPLITKV_P_3 &&
              QWEN_SPLITKV_P_3 < kMaxPartials &&
              kMaxPartials <= KernelConfig::INSTRUCTION_WIDTH - 7);

__device__ __forceinline__ int select_num_partials(int kv_len) {
    if (kv_len <= QWEN_SPLITKV_KV_0) return QWEN_SPLITKV_P_0;
    if (kv_len <= QWEN_SPLITKV_KV_1) return QWEN_SPLITKV_P_1;
    if (kv_len <= QWEN_SPLITKV_KV_2) return QWEN_SPLITKV_P_2;
    if (kv_len <= QWEN_SPLITKV_KV_3) return QWEN_SPLITKV_P_3;
    return kMaxPartials;
}

constexpr int kScoreTile = 256;
constexpr int kCacheRows = 256;
constexpr int kGroup = 16;  // 16 lanes per KV row (8 bf16/lane = 128B)
constexpr int kFeatures = kHeadDim / kGroup;
constexpr float kLog2E = sm80_attn::kLog2E;

using sm80_attn::warp_max;
using sm80_attn::warp_sum;

}  // namespace qwen25::attention
