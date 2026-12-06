#pragma once

// ============================================================================
// kernel_config.cuh: Hardware and CTA launch configuration for Llama-3.2-1B
// A100 single-batch persistent decode MegaKernel.
// ============================================================================

namespace llama1b {

struct KernelConfig {
    static constexpr int SM_COUNT = 108;
    static constexpr int NUM_THREADS = 512;
    static constexpr int NUM_WARPS = NUM_THREADS / 32;
    // Dynamic SMEM budget for op scratchpad + cached instruction queue chunk (A100 <= 160 KiB).
    static constexpr int DYNAMIC_SHARED_MEMORY = 160 * 1024;

    // Static instruction record geometry (matches Python decode scheduler).
    // Production Llama-3.2-1B queue on 108 SMs fits in 1 chunk of 112 slots (14 KiB).
    static constexpr int INSTRUCTION_WIDTH = 32;
    static constexpr int QUEUE_CHUNK = 112;
    static constexpr int BATCH_CAPACITY = 1;
};

constexpr int kSMs = KernelConfig::SM_COUNT;
constexpr int kThreads = KernelConfig::NUM_THREADS;
constexpr int kWarps = KernelConfig::NUM_WARPS;
constexpr int kDynamicSharedBytes = KernelConfig::DYNAMIC_SHARED_MEMORY;
constexpr int kInstructionWidth = KernelConfig::INSTRUCTION_WIDTH;

// SplitKV bucket thresholds injected from model_config.py.
#ifndef LLAMA_SPLITKV_KV_0
#define LLAMA_SPLITKV_KV_0 95
#define LLAMA_SPLITKV_P_0 1
#define LLAMA_SPLITKV_KV_1 192
#define LLAMA_SPLITKV_P_1 4
#define LLAMA_SPLITKV_KV_2 256
#define LLAMA_SPLITKV_P_2 6
#define LLAMA_SPLITKV_KV_3 480
#define LLAMA_SPLITKV_P_3 8
#define LLAMA_SPLITKV_KV_4 4096
#define LLAMA_SPLITKV_P_4 12
#define LLAMA_MAX_PARTIALS 13
#endif

constexpr int kMaxPartials = LLAMA_MAX_PARTIALS;

__device__ __forceinline__ int select_num_partials(int kv_len) {
    if (kv_len <= LLAMA_SPLITKV_KV_0) return LLAMA_SPLITKV_P_0;
    if (kv_len <= LLAMA_SPLITKV_KV_1) return LLAMA_SPLITKV_P_1;
    if (kv_len <= LLAMA_SPLITKV_KV_2) return LLAMA_SPLITKV_P_2;
    if (kv_len <= LLAMA_SPLITKV_KV_3) return LLAMA_SPLITKV_P_3;
    if (kv_len <= LLAMA_SPLITKV_KV_4) return LLAMA_SPLITKV_P_4;
    return LLAMA_MAX_PARTIALS;
}

}  // namespace llama1b
