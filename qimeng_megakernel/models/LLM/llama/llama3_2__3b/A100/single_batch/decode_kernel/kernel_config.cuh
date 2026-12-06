#pragma once

// ============================================================================
// kernel_config.cuh: Hardware and CTA launch configuration for Llama-3.2-3B
// A100 single-batch persistent decode MegaKernel.
// ============================================================================

namespace llama3b {

struct KernelConfig {
    static constexpr int SM_COUNT = 108;
    static constexpr int NUM_THREADS = 512;
    static constexpr int NUM_WARPS = NUM_THREADS / 32;
    // Dynamic SMEM budget for op scratchpad + cached instruction queue chunk (A100 <= 160 KiB).
    static constexpr int DYNAMIC_SHARED_MEMORY = 160 * 1024;

    // Static instruction record geometry (matches Python decode scheduler).
    // Production Llama-3.2-3B queue on 108 SMs has 140 slots; 144 fits in 1 chunk (18 KiB).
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
