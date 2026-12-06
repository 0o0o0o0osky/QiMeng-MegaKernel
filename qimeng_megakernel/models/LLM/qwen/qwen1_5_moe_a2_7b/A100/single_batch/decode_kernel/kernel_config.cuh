#pragma once

// ============================================================================
// kernel_config.cuh: Hardware and CTA launch configuration for Qwen1.5-MoE-A2.7B
// A100 single-batch SM80 flat persistent decode MegaKernel.
// ============================================================================

namespace qwen_moe {

struct KernelConfig {
    static constexpr int SM_COUNT = 108;
    static constexpr int NUM_THREADS = 512;
    static constexpr int NUM_WARPS = NUM_THREADS / 32;
    // 132.125 KiB two-stage weight + activation scratch + 27 KiB instruction queue
    // chunk (216 x 32 x 4B = 27,648B) <= 160 KiB (A100 SMEM cap).
    static constexpr int DYNAMIC_SHARED_MEMORY = 160 * 1024;
    static constexpr int INSTRUCTION_WIDTH = 32;
    // Production queue depth is 212 (P=6 on 108 SMs), so 216 prefetches in 1 chunk.
    static constexpr int QUEUE_CHUNK = 216;
    static constexpr int BATCH_CAPACITY = 1;
};

constexpr int kSMs = KernelConfig::SM_COUNT;
constexpr int kThreads = KernelConfig::NUM_THREADS;
constexpr int kWarps = KernelConfig::NUM_WARPS;
constexpr int kDynamicSharedBytes = KernelConfig::DYNAMIC_SHARED_MEMORY;
constexpr int kInstructionWidth = KernelConfig::INSTRUCTION_WIDTH;

// SplitKV bucket thresholds injected from decode_schedule/model_config.py via Makefile.
#ifndef QWEN_MOE_SHORT_KV
#define QWEN_MOE_SHORT_KV 48
#endif
#ifndef QWEN_MOE_MEDIUM_KV
#define QWEN_MOE_MEDIUM_KV 256
#endif
#ifndef QWEN_MOE_MEDIUM_PARTIALS
#define QWEN_MOE_MEDIUM_PARTIALS 4
#endif
#ifndef QWEN_MOE_MAX_PARTIALS
#define QWEN_MOE_MAX_PARTIALS 6
#endif

}  // namespace qwen_moe
