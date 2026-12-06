#pragma once

#include <cstddef>

namespace pi0_a100 {

struct KernelConfig {
    static constexpr bool PACKED_AE_ACTIVATIONS = false;
    static constexpr int SM_COUNT = 108;
    static constexpr int NUM_THREADS = 256;
    static constexpr int NUM_WARPS = NUM_THREADS / 32;
    static constexpr int NUM_WARPGROUPS = NUM_THREADS / 128;

    static constexpr int INSTRUCTION_WIDTH = 16;  // 64B (16B aligned for cp.async.cg)
    static constexpr int QUEUE_CHUNK = 32;        // 2 KiB local SMEM instruction prefetch

    // 128 KiB attention scratch, 2 KiB queue, and up to 1 KiB for alignment.
    static constexpr int DYNAMIC_SHARED_MEMORY = 131 * 1024;

    // Pi0 model constants.
    static constexpr int VIS_WIDTH = 1152;
    static constexpr int VIS_WIDTH_PAD = 1280;
    static constexpr int VIS_HEADS = 16;
    static constexpr int VIS_HEAD_DIM = 72;
    static constexpr int VIS_HEAD_DIM_PAD = 80;
    static constexpr int VIS_QKV_PAD = 3840;
    static constexpr int VIS_MLP_PAD = 4608;
    static constexpr int VIS_FC2_SPLITS = 6;
    static constexpr int VIS_FC2_SEG = 768;

    static constexpr int ENC_WIDTH = 2048;
    static constexpr int ENC_QKV_OUT = 2560;
    static constexpr int ENC_MLP_WIDTH = 16384;
    static constexpr int ENC_HEADS = 8;
    static constexpr int ENC_HEAD_DIM = 256;

    static constexpr int DEC_WIDTH = 1024;
    static constexpr int DEC_QKV_OUT = 2560;
    static constexpr int DEC_MLP_WIDTH = 4096;
    static constexpr int DEC_HEADS = 8;
    static constexpr int DEC_HEAD_DIM = 256;
    static constexpr int DEC_M_PAD = 64;
    static constexpr int DEC_ACT_DIM = 32;
    static constexpr int DEC_K_SPLIT = 256;

    static constexpr float SIGLIP_LN_EPS = 1.0e-5f;
    static constexpr float GEMMA_RMS_EPS = 1.0e-6f;
    static constexpr float AE_RMS_EPS = 1.0e-6f;
};

}  // namespace pi0_a100
