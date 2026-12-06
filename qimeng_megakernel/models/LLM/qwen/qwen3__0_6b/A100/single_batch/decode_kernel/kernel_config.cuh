#pragma once

// ============================================================================
// kernel_config.cuh: Hardware and CTA launch configuration for Qwen3-0.6B
// A100 single-batch persistent decode MegaKernel.
// ============================================================================

namespace qwen {

struct KernelConfig {
    static constexpr int SM_COUNT = 108;
    static constexpr int NUM_THREADS = 512;
    static constexpr int NUM_WARPS = NUM_THREADS / 32;
    // Dynamic SMEM budget for op scratchpad + cached instruction queue chunk (A100 <= 160 KiB).
    static constexpr int DYNAMIC_SHARED_MEMORY = 160 * 1024;
    // GEMV 2-stage weight ring budget (2 x 48 KiB = 96 KiB) and Attention CacheTile (96 KiB).
    static constexpr int STAGE_RING_BYTES = 96 * 1024;
    static constexpr int INSTRUCTION_WIDTH = 32;
    static constexpr int QUEUE_CHUNK = 144;
    static constexpr int BATCH_CAPACITY = 1;
};

constexpr int kSMs = KernelConfig::SM_COUNT;
constexpr int kThreads = KernelConfig::NUM_THREADS;
constexpr int kWarps = KernelConfig::NUM_WARPS;
constexpr int kDynamicSharedBytes = KernelConfig::DYNAMIC_SHARED_MEMORY;
constexpr int kStageRingBytes = KernelConfig::STAGE_RING_BYTES;
constexpr int kInstructionWidth = KernelConfig::INSTRUCTION_WIDTH;

} // namespace qwen
