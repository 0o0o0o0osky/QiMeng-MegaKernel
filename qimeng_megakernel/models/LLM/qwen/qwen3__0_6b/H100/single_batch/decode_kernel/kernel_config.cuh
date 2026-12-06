#pragma once

// ============================================================================
// kernel_config.cuh: Hardware and CTA launch configuration for Qwen3-0.6B
// H100 single-batch persistent decode MegaKernel.
// ============================================================================

namespace qwen {

struct KernelConfig {
    static constexpr int SM_COUNT = 132;
    static constexpr int NUM_THREADS = 512;
    static constexpr int NUM_WARPS = NUM_THREADS / 32;
    static constexpr int DYNAMIC_SHARED_MEMORY = 128 * 1024;
    static constexpr int INSTRUCTION_WIDTH = 32;
    static constexpr int QUEUE_CHUNK = 144;
    static constexpr int BATCH_CAPACITY = 1;
};

constexpr int kSMs = KernelConfig::SM_COUNT;
constexpr int kThreads = KernelConfig::NUM_THREADS;
constexpr int kWarps = KernelConfig::NUM_WARPS;
constexpr int kDynamicSharedBytes = KernelConfig::DYNAMIC_SHARED_MEMORY;
constexpr int kInstructionWidth = KernelConfig::INSTRUCTION_WIDTH;

} // namespace qwen
