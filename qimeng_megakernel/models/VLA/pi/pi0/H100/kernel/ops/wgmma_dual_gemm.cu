#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../globals.cuh"
#include "../include/barrier.cuh"
#include "../include/gemm/wgmma_tma.cuh"

namespace pi0_h100 {

// Opcode 2: Same-A Dual-B WGMMA + 2D TMA op for Gemma & AE GeGLU FFN.
//   dual_mode == 0: Gemma FFN (`BM=128, BN=128`, 2 WGs x m64n128k16 share gate_w & up_w)
//   dual_mode == 1: AE FFN    (`BM=64,  BN=32`, 128 tiles saturate 132 SMs)
template <class Config, class Step>
struct WgmmaDualGemmOp {
    static constexpr int opcode = Opcode::WgmmaDualGemm;
    static constexpr bool publishes_barrier = false;
    static constexpr int kStages = 4;

    using scratchpad = qimeng_megakernel::hopper::gemm::WgmmaDual128Scratch<kStages, 64>;

    static_assert(sizeof(scratchpad) <= size_t(Config::DYNAMIC_SHARED_MEMORY) - 1024,
                  "WgmmaDualGemmOp scratchpad exceeds DYNAMIC_SHARED_MEMORY");

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using qimeng_megakernel::hopper::bf16;
        using qimeng_megakernel::hopper::gemm::wgmma_tma_dual_b_unified;

        // Slot 1: Parse
        const int desc_a_id  = ins[1];
        const int desc_b0_id = ins[2];
        const int desc_b1_id = ins[3];
        const int a_row      = ins[4];
        const int b_row      = ins[5];
        const int k_begin    = ins[6];
        const int k_end      = ins[7];
        const int out_buf    = ins[8];
        const int out_row    = ins[9];
        const int out_col    = ins[10];
        const int mode_flags = ins[11];
        const int dep_id     = ins[13];
        const int dep_exp    = ins[14];
        const int pub_id     = ins[15];

        const int dual_mode = mode_flags & 3;
        const int norm_sel  = (mode_flags >> 2) & 63;
        const int is_ae     = (mode_flags >> 8) & 1;

        const CUtensorMap *desc_a  = g.tma_table.get(desc_a_id);
        const CUtensorMap *desc_b0 = g.tma_table.get(desc_b0_id);
        const CUtensorMap *desc_b1 = g.tma_table.get(desc_b1_id);

        // Slot 2: Wait
        if (dep_exp > 0) {
            megakernel::await_count(g.counter(dep_id), unsigned(dep_exp));
        }

        auto &sp = *reinterpret_cast<scratchpad *>(scratch);
        const int tid = threadIdx.x;
        const int tile_m = (dual_mode == 0) ? 128 : 64;

        // Slot 3: Pre-Fusion (load or reduce RMS row scale into SMEM)
        if (tid < tile_m) {
            if (is_ae) {
                sp.s_scale[tid] = g.ae_rms_factor[size_t(norm_sel) * 64 + tid];
            } else {
                const int tok = a_row + tid;
                const int stride = g.gemma_rms_stride;
                if (norm_sel < 2) {
                    sp.s_scale[tid] = g.gemma_rms_factor[size_t(norm_sel) * stride + tok];
                } else {
                    const int base = (norm_sel == 2) ? 2 : 18;
                    float ss = 0.0f;
#pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        ss += g.gemma_rms_factor[size_t(base + j) * stride + tok];
                    }
                    sp.s_scale[tid] = rsqrtf(ss * (1.0f / float(Config::ENC_WIDTH)) + Config::GEMMA_RMS_EPS);
                }
            }
        }
        __syncthreads();

        // Slot 4: Dual-B WGMMA Core
        float g_acc0[32];
        float g_acc1[32];
        float u_acc0[32];
        float u_acc1[32];
        wgmma_tma_dual_b_unified<kStages>(
            sp, desc_a, desc_b0, desc_b1, a_row, b_row, k_begin, k_end,
            dual_mode, g_acc0, g_acc1, u_acc0, u_acc1);
        // Complete mbarrier invalidation before leaving the core.
        __syncthreads();

        // Slot 5: Fused RMS scale + GeLU(gate) * up -> BF16 store
        const int max_r = (ins[12] > 0) ? ins[12] : 128;
        const int wg_id = tid >> 7;
        const bool active_wg = (dual_mode == 0) ? (wg_id < 2) : (wg_id == 0);
        if (active_wg) {
            const int tid_wg = tid & 127;
            const int warp = tid_wg >> 5;
            const int lane = tid_wg & 31;
            const int lr0 = (dual_mode == 0 ? wg_id * 64 : 0) + warp * 16 + (lane >> 2);
            const int lr1 = lr0 + 8;
            const bool w0 = (lr0 < max_r);
            const bool w1 = (lr1 < max_r);
            if (w0 || w1) {
                const int r0 = out_row + lr0;
                const int r1 = out_row + lr1;
                const int c_off = (lane & 3) * 2;
                const float sc0 = sp.s_scale[lr0];
                const float sc1 = sp.s_scale[lr1];

                bf16 *base = (out_buf == OUT_GEMMA_UP_BUF) ? g.gemma_up_buf : g.ae_ffn_buf;
                const int out_stride = (out_buf == OUT_GEMMA_UP_BUF) ? Config::ENC_MLP_WIDTH : Config::DEC_K_SPLIT;
                bf16 *dst0 = base + size_t(r0) * out_stride;
                bf16 *dst1 = base + size_t(r1) * out_stride;

                const int n_groups = (dual_mode == 0) ? 8 : 4;
                auto emit_half = [&](const float (&ga)[32], const float (&ua)[32], int col_base) {
#pragma unroll
                    for (int g_i = 0; g_i < 8; ++g_i) {
                        if (g_i >= n_groups) break;
                        const int c = col_base + g_i * 8 + c_off;

                        auto geglu = [](float gv, float uv, float sc) -> float {
                            const float x = gv * sc;
                            const float z = 1.5957691216f * (x + 0.044715f * x * x * x);
                            return (uv * sc) * (x / (1.0f + __expf(-z)));
                        };

                        if (w0) {
                            const float y00 = geglu(ga[4 * g_i + 0], ua[4 * g_i + 0], sc0);
                            const float y01 = geglu(ga[4 * g_i + 1], ua[4 * g_i + 1], sc0);
                            *reinterpret_cast<__nv_bfloat162 *>(dst0 + c) = __floats2bfloat162_rn(y00, y01);
                        }
                        if (w1) {
                            const float y10 = geglu(ga[4 * g_i + 2], ua[4 * g_i + 2], sc1);
                            const float y11 = geglu(ga[4 * g_i + 3], ua[4 * g_i + 3], sc1);
                            *reinterpret_cast<__nv_bfloat162 *>(dst1 + c) = __floats2bfloat162_rn(y10, y11);
                        }
                    }
                };
                emit_half(g_acc0, u_acc0, out_col);
                if (dual_mode == 0) {
                    emit_half(g_acc1, u_acc1, out_col + 64);
                }
            }
        }

        // Slot 6: Publish (always sync CTA before scratchpad reuse)
        if (pub_id >= 0) {
            megakernel::publish_count(g.counter(pub_id), 1);
        } else {
            __syncthreads();
        }
        return 0;
    }
};

}  // namespace pi0_h100
