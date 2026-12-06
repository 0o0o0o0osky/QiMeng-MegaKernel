#pragma once

// ============================================================================
// kernel_config.cuh: Hardware and CTA launch configuration for Qwen2.5-3B
// A100 single-batch persistent decode MegaKernel.
// ============================================================================

namespace qwen25 {

struct KernelConfig {
    static constexpr int SM_COUNT = 108;
    static constexpr int NUM_THREADS = 512;
    static constexpr int NUM_WARPS = NUM_THREADS / 32;
    // Dynamic SMEM budget for op scratchpad + cached instruction queue chunk (A100 <= 160 KiB).
    static constexpr int DYNAMIC_SHARED_MEMORY = 160 * 1024;
    static constexpr int INSTRUCTION_WIDTH = 32;
    // 64-slot queue chunk (8 KiB) fits cleanly alongside the 150.25 KiB Attention scratchpad.
    static constexpr int QUEUE_CHUNK = 64;
    static constexpr int BATCH_CAPACITY = 1;
};

// SplitKV bucket thresholds (injected by Makefile
// from decode_schedule/model_config.py).
#ifndef QWEN_SPLITKV_KV_0
#define QWEN_SPLITKV_KV_0 160
#define QWEN_SPLITKV_P_0 1
#define QWEN_SPLITKV_KV_1 336
#define QWEN_SPLITKV_P_1 4
#define QWEN_SPLITKV_KV_2 896
#define QWEN_SPLITKV_P_2 8
#define QWEN_SPLITKV_KV_3 2816
#define QWEN_SPLITKV_P_3 16
#define QWEN_MAX_PARTIALS 24
#endif

}  // namespace qwen25
