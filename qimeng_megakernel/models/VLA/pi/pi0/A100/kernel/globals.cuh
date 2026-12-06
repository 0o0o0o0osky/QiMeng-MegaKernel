#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "include/tensor_view.cuh"
#include "kernel_config.cuh"

namespace pi0_a100 {

using qimeng_megakernel::ampere::bf16;
using qimeng_megakernel::ampere::TensorDesc2D;
using qimeng_megakernel::ampere::TensorDescTable;
using qimeng_megakernel::ampere::TensorView;

// Device-memory TensorDesc2D table indices (built once outside CUDA Graph!).
enum TensorDescId : int {
    // SigLIP (all {64, 64} SWIZZLE_128B tiles)
    DESC_SIGLIP_PATCH_IN   = 0,
    DESC_SIGLIP_PATCH_W    = 1,
    DESC_SIGLIP_VISION_X   = 2,
    DESC_SIGLIP_X_NORMED   = 3,
    DESC_SIGLIP_QKV_W      = 4,
    DESC_SIGLIP_ATTN_OUT   = 5,
    DESC_SIGLIP_OPROJ_W    = 6,
    DESC_SIGLIP_FC1_W      = 7,
    DESC_SIGLIP_FC1_BUF    = 8,
    DESC_SIGLIP_FC2_W      = 9,
    DESC_SIGLIP_PROJ_W     = 10,

    // Gemma (all {64, 64} SWIZZLE_128B tiles)
    DESC_GEMMA_ENC_X       = 11,
    DESC_GEMMA_QKV_W       = 12,
    DESC_GEMMA_QKV_BUF     = 13,
    DESC_GEMMA_K_CACHE     = 14,
    DESC_GEMMA_V_CACHE     = 15,
    DESC_GEMMA_ATTN_OUT    = 16,
    DESC_GEMMA_OPROJ_W     = 17,
    DESC_GEMMA_GATE_W      = 18,
    DESC_GEMMA_UP_W        = 19,
    DESC_GEMMA_UP_BUF      = 20,
    DESC_GEMMA_DOWN_W      = 21,

    // Action Expert ({64, 64} for A / OProj / Down / KV, {32, 64} for BN=32 weights)
    DESC_AE_X              = 22,
    DESC_AE_QKV_W_32       = 23,  // box {32, 64}
    DESC_AE_QKV_BUF        = 24,  // box {64, 64}
    DESC_AE_K_CACHE        = 25,  // box {64, 64}
    DESC_AE_V_CACHE        = 26,  // box {64, 64}
    DESC_AE_ATTN_OUT       = 27,  // box {64, 64}
    DESC_AE_OPROJ_W        = 28,  // box {64, 64}
    DESC_AE_GATE_W_32      = 29,  // box {32, 64}
    DESC_AE_UP_W_32        = 30,  // box {32, 64}
    DESC_AE_FFN_BUF        = 31,  // box {64, 64}
    DESC_AE_DOWN_W         = 32,  // box {64, 64}
    DESC_AE_NOISE          = 33,  // box {64, 64}
    DESC_AE_ACT_W_IN_32    = 34,  // box {32, 64}
    DESC_AE_ACT_H          = 35,  // box {64, 64}
    DESC_AE_ACT_W_MLP_32   = 36,  // box {32, 64}
    DESC_AE_ACT_W_OUT_32   = 37,  // box {32, 64}

    NUM_TENSOR_DESCS       = 38,
};

// Destination buffer IDs for MmaGemmOp / MmaDualGemmOp.
enum OutBufId : int {
    OUT_SIGLIP_VISION_X = 0,  // bf16 [siglip_seq, 1280]
    OUT_SIGLIP_QKV_BUF  = 1,  // bf16 [siglip_seq, 3840]
    OUT_SIGLIP_FC1_BUF  = 2,  // bf16 [6*siglip_seq, 768]
    OUT_SIGLIP_PROJ_OUT = 3,  // bf16 [siglip_seq, 2048]
    OUT_GEMMA_ENC_X     = 4,  // bf16 [gemma_seq_pad, 2048]
    OUT_GEMMA_QKV_BUF   = 5,  // bf16 [gemma_seq_pad, 2560]
    OUT_GEMMA_UP_BUF    = 6,  // bf16 [gemma_seq_pad, 16384]
    OUT_AE_QKV_BUF      = 7,  // bf16 [64, 2560]
    OUT_AE_FFN_BUF      = 8,  // bf16 [16*64, 256]
    OUT_AE_ACT_H        = 9,  // bf16 [64, 1024]
    OUT_AE_X_ACC        = 10, // fp32 [64, 1024]
    OUT_AE_NOISE        = 11, // bf16 [64, 256]
    OUT_SPLITK_FP32     = 12, // fp32 [total_splits * rows, cols]
};

// Bias / fold vector buffer IDs for SigLIP GEMM epilogues.
enum BiasBufId : int {
    BIAS_NONE           = 0,
    BIAS_SIGLIP_PATCH   = 1,
    BIAS_SIGLIP_OPROJ   = 2,
    BIAS_SIGLIP_FC2     = 3,
    BIAS_SIGLIP_PROJ    = 4,
};

// Compact whole-model Globals (< 512 bytes -> CONSTANT[0] < 1 KiB).
struct Globals {
    // Instruction table [1, SM_COUNT, depth, INSTRUCTION_WIDTH]
    TensorView<int, 1, KernelConfig::SM_COUNT, -1, KernelConfig::INSTRUCTION_WIDTH> instructions;
    // Device-memory TensorDesc2D array (single 8B pointer + count!)
    TensorDescTable desc_table;
    // Flat 1D barrier counter array [num_barriers]
    unsigned *bar = nullptr;
    int num_barriers = 0;

    // Shared deterministic FP32 Split-K scratch buffer
    float *splitk_fp32 = nullptr;

    // ---- SigLIP activation / aux pointers ----
    bf16  *siglip_vision_x   = nullptr;  // [siglip_seq, 1280]
    bf16  *siglip_x_normed   = nullptr;  // [siglip_seq, 1280]
    bf16  *siglip_ln_gamma   = nullptr;  // [2*27+1, 1152]
    bf16  *siglip_ln_beta    = nullptr;  // [2*27+1, 1152]
    bf16  *siglip_qkv_buf    = nullptr;  // [siglip_seq, 3840]
    bf16  *siglip_attn_out   = nullptr;  // [siglip_seq, 1280]
    bf16  *siglip_fc1_buf    = nullptr;  // [6*siglip_seq, 768]
    bf16  *siglip_proj_out   = nullptr;  // [siglip_seq, 2048]
    bf16  *siglip_patch_b    = nullptr;  // [1280]
    bf16  *siglip_oproj_b    = nullptr;  // [27, 1280]
    bf16  *siglip_fc2_b      = nullptr;  // [27, 1280]
    bf16  *siglip_proj_b     = nullptr;  // [2048]
    float *siglip_ln_stats   = nullptr;  // [42, siglip_seq]
    bf16  *siglip_ln_fold_qkv = nullptr; // [27, 60, 128]
    bf16  *siglip_ln_fold_fc1 = nullptr; // [27, 72, 128]

    // ---- Gemma activation / cache / aux pointers ----
    bf16  *gemma_enc_x       = nullptr;  // [gemma_seq_pad, 2048]
    float *gemma_rms_factor  = nullptr;  // [34, gemma_rms_stride]
    bf16  *gemma_qkv_buf     = nullptr;  // [gemma_seq_pad, 2560]
    bf16  *gemma_rope        = nullptr;  // [gemma_rope_rows, 256]
    bf16  *gemma_k_cache     = nullptr;  // [18, gemma_kv_stride, 256]
    bf16  *gemma_v_cache     = nullptr;  // [18, gemma_kv_stride, 256]
    bf16  *gemma_attn_partial = nullptr; // [splits, gemma_seq_pad, 2048]
    float *gemma_attn_stats  = nullptr;  // [splits, 16, gemma_seq_pad]
    bf16  *gemma_attn_out    = nullptr;  // [gemma_seq_pad, 2048]
    bf16  *gemma_up_buf      = nullptr;  // [gemma_seq_pad, 16384]

    // ---- Action Expert activation / cache / aux pointers ----
    bf16  *ae_x              = nullptr;  // [64, 1024]
    float *ae_x_acc          = nullptr;  // [64, 1024]
    float *ae_rms_factor     = nullptr;  // [3, 64]
    bf16  *ae_qkv_buf        = nullptr;  // [64, 2560]
    bf16  *ae_rope           = nullptr;  // [64, 256]
    bf16  *ae_k_cache        = nullptr;  // [18, ae_kv_stride, 256] (aliased to gemma in prod)
    bf16  *ae_v_cache        = nullptr;  // [18, ae_kv_stride, 256]
    bf16  *ae_attn_partial   = nullptr;  // [splits, 64, 2048]
    float *ae_attn_stats     = nullptr;  // [splits, 16, 64]
    bf16  *ae_attn_out       = nullptr;  // [8*64, 256]
    bf16  *ae_ffn_buf        = nullptr;  // [16*64, 256]
    bf16  *ae_noise          = nullptr;  // [64, 256]
    bf16  *ae_act_h          = nullptr;  // [64, 1024]
    float *ae_act_bias       = nullptr;  // [13, 1024]

    // ---- Runtime dimensions (1/2/3 views and 10/20/50 chunk all dynamic!) ----
    int siglip_seq = 0;        // 256 * num_views
    int gemma_seq = 0;         // siglip_seq + prompt_len
    int gemma_seq_pad = 0;     // ceil_to_128(gemma_seq)
    int gemma_rms_stride = 0;  // 1024
    int gemma_kv_stride = 0;   // 1024
    int ae_kv_stride = 0;      // 1024 in full-model inference, layout["kv_rows"] in standalone tests

    __host__ dim3 grid() const { return dim3(KernelConfig::SM_COUNT); }
    __host__ dim3 block() const { return dim3(KernelConfig::NUM_THREADS); }
    __host__ int dynamic_shared_memory() const { return KernelConfig::DYNAMIC_SHARED_MEMORY; }

    __device__ __forceinline__ unsigned *counter(int bar_id) const {
        if (unsigned(bar_id) >= unsigned(num_barriers)) {
            asm volatile("trap;");
        }
        return bar + bar_id;
    }
};

static_assert(sizeof(Globals) < 1024, "Globals must stay well below 1 KiB for CONSTANT[0] < 2 KiB");

__device__ __forceinline__ float load_gemma_rms_scale(
        const Globals &g, int norm_sel, int tok) {
    const int stride = g.gemma_rms_stride;
    if (norm_sel < 2) {
        return g.gemma_rms_factor[size_t(norm_sel) * stride + tok];
    }
    const int base = (norm_sel == 2) ? 2 : 18;
    float ss = 0.0f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        ss += g.gemma_rms_factor[size_t(base + j) * stride + tok];
    }
    return rsqrtf(ss * (1.0f / float(KernelConfig::ENC_WIDTH)) + KernelConfig::GEMMA_RMS_EPS);
}

}  // namespace pi0_a100
