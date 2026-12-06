#pragma once

// ============================================================================
// kernel_config.cuh: Hardware and CTA launch configuration for Qwen1.5-MoE-A2.7B
// H100 single-batch flat persistent decode MegaKernel.
// ============================================================================

namespace qwen_moe {

struct KernelConfig {
    static constexpr int SM_COUNT = 132;
    static constexpr int NUM_THREADS = 512;
    static constexpr int NUM_WARPS = NUM_THREADS / 32;
    // 1024B alignment headroom + 128 KiB two-stage bulk weight scratch + ~26 KiB
    // instruction queue chunk (208 x 32 x 4B = 26,624B) <= 160 KiB, preserving
    // 96 KiB of L1 cache on H100.
    static constexpr int DYNAMIC_SHARED_MEMORY = 160 * 1024;
    static constexpr int INSTRUCTION_WIDTH = 32;
    // Production queue depth is 205 (P=8), so 208 prefetches the entire queue in 1 chunk.
    static constexpr int QUEUE_CHUNK = 208;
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
#define QWEN_MOE_MAX_PARTIALS 8
#endif

}  // namespace qwen_moe
