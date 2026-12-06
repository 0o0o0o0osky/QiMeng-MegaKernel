#pragma once

// ============================================================================
// kernel_config.cuh: Hardware and CTA launch configuration for Llama-3.2-3B
// H100 single-batch persistent decode MegaKernel.
// ============================================================================

namespace llama3b {

struct KernelConfig {
    static constexpr int SM_COUNT = 132;
    static constexpr int NUM_THREADS = 512;
    static constexpr int NUM_WARPS = NUM_THREADS / 32;
    // Two 96 KiB bulk GEMV stages (192 KiB) + 6 KiB activation + 1 KiB RoPE/meta
    // + 18 KiB instruction queue + 1 KiB alignment headroom <= 224 KiB.
    static constexpr int DYNAMIC_SHARED_MEMORY = 224 * 1024;

    // Static instruction record geometry (matches Python decode scheduler).
    // Production Llama-3.2-3B queue has 135 slots per SM; 144 fits in 1 chunk.
    static constexpr int INSTRUCTION_WIDTH = 32;
    static constexpr int QUEUE_CHUNK = 144;
    static constexpr int BATCH_CAPACITY = 1;
};

constexpr int kSMs = KernelConfig::SM_COUNT;
constexpr int kThreads = KernelConfig::NUM_THREADS;
constexpr int kWarps = KernelConfig::NUM_WARPS;
constexpr int kDynamicSharedBytes = KernelConfig::DYNAMIC_SHARED_MEMORY;
constexpr int kInstructionWidth = KernelConfig::INSTRUCTION_WIDTH;

// SplitKV bucket thresholds injected from model_config.py.
#ifndef LLAMA_3B_SPLITKV_KV_0
#define LLAMA_3B_SPLITKV_KV_0 95
#define LLAMA_3B_SPLITKV_P_0 1
#define LLAMA_3B_SPLITKV_KV_1 255
#define LLAMA_3B_SPLITKV_P_1 12
#define LLAMA_3B_SPLITKV_KV_2 383
#define LLAMA_3B_SPLITKV_P_2 8
#define LLAMA_3B_MAX_PARTIALS 12
#endif

constexpr int kMaxPartials = LLAMA_3B_MAX_PARTIALS;

__device__ __forceinline__ int select_num_partials(int kv_len) {
    if (kv_len <= LLAMA_3B_SPLITKV_KV_0) return LLAMA_3B_SPLITKV_P_0;
    if (kv_len <= LLAMA_3B_SPLITKV_KV_1) return LLAMA_3B_SPLITKV_P_1;
    if (kv_len <= LLAMA_3B_SPLITKV_KV_2) return LLAMA_3B_SPLITKV_P_2;
    return LLAMA_3B_MAX_PARTIALS;
}

}  // namespace llama3b
