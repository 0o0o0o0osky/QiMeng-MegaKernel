#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../globals.cuh"
#include "../include/barrier.cuh"
#include "../include/gemm/wgmma_tma.cuh"

namespace pi0_h100 {

enum GemmTileMode : int {
    TILE_M128_N128    = 0,
    TILE_M128_N64     = 1,
    TILE_M64_N128     = 2,
    TILE_M64_N64      = 3,
    TILE_M64_N32      = 4,
    TILE_M64_N64_PAIR = 5,
};

enum GemmEpiMode : int {
    EPI_PLAIN                     = 0,
    EPI_BIAS                      = 1,
    EPI_BIAS_RESID                = 2,
    EPI_BIAS_RESID_SIGLIP_STATS   = 3,
    EPI_SIGLIP_LNFOLD             = 4,
    EPI_SIGLIP_LNFOLD_GELU        = 5,
    EPI_SPLITK_FP32               = 6,
    EPI_GEMMA_QKV_ROPE            = 7,
    EPI_GEMMA_RESID_STATS         = 8,
    EPI_AE_QKV_ROPE               = 9,
    EPI_AE_ACT_IN                 = 10,
    EPI_AE_ACT_MLP                = 11,
    EPI_AE_ACT_OUT                = 12,
};

namespace gemm_detail {

using qimeng_megakernel::hopper::bf16;

__device__ __forceinline__ float gelu_tanh_f(float x) {
    const float u = 1.5957691216f * (x + 0.044715f * x * x * x);
    return x / (1.0f + __expf(-u));
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

__device__ __forceinline__ bf16 *resolve_bf16_out(
        const Globals &g, int out_buf_id, int &stride) {
    switch (out_buf_id) {
        case OUT_SIGLIP_VISION_X: stride = KernelConfig::VIS_WIDTH_PAD; return g.siglip_vision_x;
        case OUT_SIGLIP_QKV_BUF:  stride = KernelConfig::VIS_QKV_PAD;   return g.siglip_qkv_buf;
        case OUT_SIGLIP_FC1_BUF:  stride = KernelConfig::VIS_FC2_SEG;   return g.siglip_fc1_buf;
        case OUT_SIGLIP_PROJ_OUT: stride = KernelConfig::ENC_WIDTH;     return g.siglip_proj_out;
        case OUT_GEMMA_ENC_X:     stride = KernelConfig::ENC_WIDTH;     return g.gemma_enc_x;
        case OUT_GEMMA_QKV_BUF:   stride = KernelConfig::ENC_QKV_OUT;   return g.gemma_qkv_buf;
        case OUT_AE_QKV_BUF:      stride = KernelConfig::DEC_QKV_OUT;   return g.ae_qkv_buf;
        case OUT_AE_ACT_H:        stride = KernelConfig::DEC_WIDTH;     return g.ae_act_h;
        case OUT_AE_NOISE:        stride = KernelConfig::DEC_K_SPLIT;   return g.ae_noise;
        default:                  asm volatile("trap;"); return nullptr;
    }
}

__device__ __forceinline__ const bf16 *resolve_bf16_bias(
        const Globals &g, int bias_buf_id, int layer) {
    switch (bias_buf_id) {
        case BIAS_SIGLIP_PATCH: return g.siglip_patch_b;
        case BIAS_SIGLIP_OPROJ: return g.siglip_oproj_b + size_t(layer) * KernelConfig::VIS_WIDTH_PAD;
        case BIAS_SIGLIP_FC2:   return g.siglip_fc2_b   + size_t(layer) * KernelConfig::VIS_WIDTH_PAD;
        case BIAS_SIGLIP_PROJ:  return g.siglip_proj_b;
        default:                return nullptr;
    }
}

__device__ __forceinline__ void store_bf16_pair(bf16 *row_ptr, int col, float v0, float v1) {
    __nv_bfloat162 packed = __floats2bfloat162_rn(v0, v1);
    *reinterpret_cast<__nv_bfloat162 *>(row_ptr + col) = packed;
}

__device__ __forceinline__ void load_bf16_pair(const bf16 *row_ptr, int col, float &v0, float &v1) {
    __nv_bfloat162 packed = *reinterpret_cast<const __nv_bfloat162 *>(row_ptr + col);
    float2 f = __bfloat1622float2(packed);
    v0 = f.x;
    v1 = f.y;
}

}  // namespace gemm_detail

template <class Config, class Step>
struct WgmmaGemmOp {
    static constexpr int opcode = Opcode::WgmmaGemm;
    static constexpr bool publishes_barrier = false;
    static constexpr int kStages = 4;

    using scratchpad = qimeng_megakernel::hopper::gemm::WgmmaUnifiedScratch<kStages, 64>;

    static_assert(sizeof(scratchpad) <= size_t(Config::DYNAMIC_SHARED_MEMORY) - 1024,
                  "WgmmaGemmOp scratchpad exceeds DYNAMIC_SHARED_MEMORY");

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using namespace gemm_detail;
        using qimeng_megakernel::hopper::gemm::wgmma_tma_gemm_unified;

        // Slot 1: Parse instruction fields
        const int desc_a_id = ins[1];
        const int desc_b_id = ins[2];
        const int a_row     = ins[3];
        const int b_row     = ins[4];
        const int k_begin   = ins[5];
        const int k_end     = ins[6];
        const int out_buf   = ins[7];
        const int out_row   = ins[8];
        const int out_col   = ins[9];
        const int cfg       = ins[10];
        const int extra0    = ins[11];
        const int extra1    = ins[12];
        const int dep_id    = ins[13];
        const int dep_exp   = ins[14];
        const int pub_id    = ins[15];

        const int tile_mode = cfg & 7;
        const int epi_mode  = (cfg >> 3) & 31;
        const int aux0      = (cfg >> 8) & 255;
        const int aux1      = (cfg >> 16) & 255;
        const int aux2      = (cfg >> 24) & 255;

        const CUtensorMap *desc_a = g.tma_table.get(desc_a_id);
        const CUtensorMap *desc_b = g.tma_table.get(desc_b_id);

        // Slot 2: Guarded cross-SM dependency wait
        if (dep_exp > 0) {
            megakernel::await_count(g.counter(dep_id), unsigned(dep_exp));
        }

        auto &sp = *reinterpret_cast<scratchpad *>(scratch);
        const int tid = threadIdx.x;
        const int tile_m = (tile_mode == TILE_M128_N128 || tile_mode == TILE_M128_N64) ? 128 : 64;
        const int tile_n = (tile_mode == TILE_M128_N128 || tile_mode == TILE_M64_N128) ? 128
                         : (tile_mode == TILE_M64_N32 ? 32 : 64);

        // Slot 3: Pre-Fusion (prepare per-row scale/mu & per-col bias/fold in SMEM)
        if (epi_mode == EPI_SIGLIP_LNFOLD || epi_mode == EPI_SIGLIP_LNFOLD_GELU) {
            const int sr = extra0;
            const int n_tiles = aux1;
            const int seq = g.siglip_seq;
            if (tid < tile_m) {
                float sx = 0.0f, sxx = 0.0f;
                const int tok = a_row + tid;
                for (int t = 0; t < n_tiles; ++t) {
                    sx  += g.siglip_ln_stats[size_t(sr + t) * seq + tok];
                    sxx += g.siglip_ln_stats[size_t(sr + n_tiles + t) * seq + tok];
                }
                const float inv_w = 1.0f / float(Config::VIS_WIDTH);
                const float mu = sx * inv_w;
                sp.s_mu[tid] = mu;
                sp.s_scale[tid] = rsqrtf(sxx * inv_w - mu * mu + Config::SIGLIP_LN_EPS);
            }
            if (tid < tile_n) {
                const bf16 *fold_base = (epi_mode == EPI_SIGLIP_LNFOLD)
                    ? (g.siglip_ln_fold_qkv + size_t(aux0) * 60 * 128)
                    : (g.siglip_ln_fold_fc1 + size_t(aux0) * 72 * 128);
                const int col_in_layer = extra1 + tid;
                const int tile128 = col_in_layer >> 7;
                const int in128 = col_in_layer & 127;
                sp.s_vec0[tid] = __bfloat162float(fold_base[(2 * tile128) * 128 + in128]);
                sp.s_vec1[tid] = __bfloat162float(fold_base[(2 * tile128 + 1) * 128 + in128]);
            }
            __syncthreads();
        } else if (epi_mode == EPI_BIAS || epi_mode == EPI_BIAS_RESID ||
                   epi_mode == EPI_BIAS_RESID_SIGLIP_STATS) {
            const bf16 *bptr = resolve_bf16_bias(g, aux1, aux0);
            if (tid < tile_n) {
                sp.s_vec0[tid] = bptr ? __bfloat162float(bptr[out_col + tid]) : 0.0f;
            }
            __syncthreads();
        } else if (epi_mode == EPI_GEMMA_QKV_ROPE) {
            if (tid < tile_m) {
                const int norm_sel = aux1;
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
            __syncthreads();
        } else if (epi_mode == EPI_AE_QKV_ROPE) {
            if (tid < 64) {
                sp.s_scale[tid] = g.ae_rms_factor[size_t(aux1) * 64 + tid];
            }
            __syncthreads();
        } else if (epi_mode == EPI_AE_ACT_IN || epi_mode == EPI_AE_ACT_MLP ||
                   epi_mode == EPI_AE_ACT_OUT) {
            if (tid < tile_n) {
                sp.s_vec0[tid] = g.ae_act_bias[size_t(aux0) * Config::DEC_WIDTH + out_col + tid];
                if (epi_mode == EPI_AE_ACT_MLP) {
                    sp.s_vec1[tid] = g.ae_act_bias[size_t(12) * Config::DEC_WIDTH + out_col + tid];
                }
            }
            if (epi_mode == EPI_AE_ACT_OUT && tid < 64) {
                sp.s_scale[tid] = g.ae_rms_factor[size_t(aux1) * 64 + tid];
            }
            __syncthreads();
        }

        // Slot 4: WGMMA + 2D TMA Core
        float acc0[32];
        float acc1[32];
        wgmma_tma_gemm_unified<kStages>(
            sp, desc_a, desc_b, a_row, b_row, k_begin, k_end, tile_mode, acc0, acc1);
        // Complete mbarrier invalidation before leaving the core.
        __syncthreads();

        // Slot 5: Post-Fusion & Store
        const int wg_id = tid >> 7;
        const bool active_wg =
            (tile_mode == TILE_M128_N128 || tile_mode == TILE_M128_N64 || tile_mode == TILE_M64_N128)
                ? (wg_id < 2)
                : (wg_id == 0);

        if (active_wg) {
            const int tid_wg = tid & 127;
            const int warp = tid_wg >> 5;
            const int lane = tid_wg & 31;
            const int wg_m_off = (tile_mode == TILE_M128_N128 || tile_mode == TILE_M128_N64) ? (wg_id * 64) : 0;
            const int wg_n_off = (tile_mode == TILE_M64_N128) ? (wg_id * 64) : 0;
            const int lr0 = wg_m_off + warp * 16 + (lane >> 2);
            const int lr1 = lr0 + 8;
            const int r0 = out_row + lr0;
            const int r1 = out_row + lr1;
            const int c_off = (lane & 3) * 2;
            const int n_groups = (tile_mode == TILE_M64_N32) ? 4 : 8;
            const int n_halves = (tile_mode == TILE_M128_N128) ? 2 : 1;

            if (epi_mode == EPI_SPLITK_FP32) {
                const int out_stride = extra1;
                const int max_r = (extra0 > 0) ? extra0 : 128;
                const bool w0 = (lr0 < max_r);
                const bool w1 = (lr1 < max_r);
                if (w0 || w1) {
                    float *dst0 = g.splitk_fp32 + size_t(r0) * out_stride;
                    float *dst1 = g.splitk_fp32 + size_t(r1) * out_stride;
                    auto store_splitk_half = [&](const float (&a)[32], int col_base) {
#pragma unroll
                        for (int g_i = 0; g_i < 8; ++g_i) {
                            if (g_i >= n_groups) break;
                            const int c = col_base + g_i * 8 + c_off;
                            if (w0) *reinterpret_cast<float2 *>(dst0 + c) = make_float2(a[4 * g_i + 0], a[4 * g_i + 1]);
                            if (w1) *reinterpret_cast<float2 *>(dst1 + c) = make_float2(a[4 * g_i + 2], a[4 * g_i + 3]);
                        }
                    };
                    store_splitk_half(acc0, out_col + wg_n_off);
                    if (n_halves == 2) {
                        store_splitk_half(acc1, out_col + wg_n_off + 64);
                    }
                }
            } else if (epi_mode == EPI_AE_ACT_MLP) {
                const int nv = aux1;
                float *dst0 = g.ae_x_acc + size_t(r0) * Config::DEC_WIDTH;
                float *dst1 = g.ae_x_acc + size_t(r1) * Config::DEC_WIDTH;
#pragma unroll
                for (int g_i = 0; g_i < 4; ++g_i) {
                    const int lc = g_i * 8 + c_off;
                    const int c = out_col + lc;
                    float v00 = acc0[4 * g_i + 0] + sp.s_vec0[lc + 0];
                    float v01 = acc0[4 * g_i + 1] + sp.s_vec0[lc + 1];
                    float v10 = acc0[4 * g_i + 2] + sp.s_vec0[lc + 0];
                    float v11 = acc0[4 * g_i + 3] + sp.s_vec0[lc + 1];
                    if (r0 == 0) { v00 = sp.s_vec1[lc + 0]; v01 = sp.s_vec1[lc + 1]; }
                    else if (r0 >= nv) { v00 = 0.0f; v01 = 0.0f; }
                    if (r1 >= nv) { v10 = 0.0f; v11 = 0.0f; }
                    *reinterpret_cast<float2 *>(dst0 + c) = make_float2(v00, v01);
                    *reinterpret_cast<float2 *>(dst1 + c) = make_float2(v10, v11);
                }
            } else {
                int out_stride = 0;
                bf16 *base = resolve_bf16_out(g, out_buf, out_stride);
                bf16 *dst0 = base + size_t(r0) * out_stride;
                bf16 *dst1 = base + size_t(r1) * out_stride;

                const float sc0 = (epi_mode == EPI_SIGLIP_LNFOLD || epi_mode == EPI_SIGLIP_LNFOLD_GELU ||
                                   epi_mode == EPI_GEMMA_QKV_ROPE || epi_mode == EPI_AE_QKV_ROPE ||
                                   epi_mode == EPI_AE_ACT_OUT) ? sp.s_scale[lr0] : 1.0f;
                const float sc1 = (epi_mode == EPI_SIGLIP_LNFOLD || epi_mode == EPI_SIGLIP_LNFOLD_GELU ||
                                   epi_mode == EPI_GEMMA_QKV_ROPE || epi_mode == EPI_AE_QKV_ROPE ||
                                   epi_mode == EPI_AE_ACT_OUT) ? sp.s_scale[lr1] : 1.0f;
                const float mu0 = (epi_mode == EPI_SIGLIP_LNFOLD || epi_mode == EPI_SIGLIP_LNFOLD_GELU) ? sp.s_mu[lr0] : 0.0f;
                const float mu1 = (epi_mode == EPI_SIGLIP_LNFOLD || epi_mode == EPI_SIGLIP_LNFOLD_GELU) ? sp.s_mu[lr1] : 0.0f;

                float sx0 = 0.0f, sxx0 = 0.0f, sx1 = 0.0f, sxx1 = 0.0f;

                const bool is_gemma_qkv = (epi_mode == EPI_GEMMA_QKV_ROPE);
                const bool is_ae_qkv = (epi_mode == EPI_AE_QKV_ROPE);
                const bf16 *rope0 = is_gemma_qkv ? (g.gemma_rope + size_t(r0) * 256)
                                  : (is_ae_qkv ? (g.ae_rope + size_t(r0) * 256) : nullptr);
                const bf16 *rope1 = is_gemma_qkv ? (g.gemma_rope + size_t(r1) * 256)
                                  : (is_ae_qkv ? (g.ae_rope + size_t(r1) * 256) : nullptr);

                bf16 *kv_dst0 = nullptr, *kv_dst1 = nullptr;
                int kv_col_base = 0;
                if (is_gemma_qkv && out_col >= 2048) {
                    const bool is_k = (out_col < 2304);
                    bf16 *cache = is_k ? g.gemma_k_cache : g.gemma_v_cache;
                    const size_t loff = size_t(aux0) * g.gemma_kv_stride;
                    kv_dst0 = cache + (loff + r0) * 256;
                    kv_dst1 = cache + (loff + r1) * 256;
                    kv_col_base = is_k ? 2048 : 2304;
                } else if (is_ae_qkv && out_col >= 2048) {
                    const bool is_k = (out_col < 2304);
                    bf16 *cache = is_k ? g.ae_k_cache : g.ae_v_cache;
                    const size_t loff = size_t(aux0) * g.ae_kv_stride + size_t(extra0);
                    kv_dst0 = cache + (loff + r0) * 256;
                    kv_dst1 = cache + (loff + r1) * 256;
                    kv_col_base = is_k ? 2048 : 2304;
                }

                auto emit_bf16_half = [&](const float (&a)[32], int lc_base) {
#pragma unroll
                    for (int g_i = 0; g_i < 8; ++g_i) {
                        if (g_i >= n_groups) break;
                        const int lc = lc_base + g_i * 8 + c_off;
                        const int c = out_col + lc;

                        float v00 = a[4 * g_i + 0];
                        float v01 = a[4 * g_i + 1];
                        float v10 = a[4 * g_i + 2];
                        float v11 = a[4 * g_i + 3];

                        if (epi_mode == EPI_SIGLIP_LNFOLD || epi_mode == EPI_SIGLIP_LNFOLD_GELU) {
                            const float cv0 = sp.s_vec0[lc + 0], cv1 = sp.s_vec0[lc + 1];
                            const float bv0 = sp.s_vec1[lc + 0], bv1 = sp.s_vec1[lc + 1];
                            v00 = sc0 * (v00 - mu0 * cv0) + bv0;
                            v01 = sc0 * (v01 - mu0 * cv1) + bv1;
                            v10 = sc1 * (v10 - mu1 * cv0) + bv0;
                            v11 = sc1 * (v11 - mu1 * cv1) + bv1;
                            if (epi_mode == EPI_SIGLIP_LNFOLD_GELU) {
                                v00 = gelu_tanh_f(v00);
                                v01 = gelu_tanh_f(v01);
                                v10 = gelu_tanh_f(v10);
                                v11 = gelu_tanh_f(v11);
                            }
                        } else if (epi_mode == EPI_BIAS) {
                            v00 += sp.s_vec0[lc + 0]; v01 += sp.s_vec0[lc + 1];
                            v10 += sp.s_vec0[lc + 0]; v11 += sp.s_vec0[lc + 1];
                        } else if (epi_mode == EPI_BIAS_RESID || epi_mode == EPI_BIAS_RESID_SIGLIP_STATS) {
                            float res00, res01, res10, res11;
                            load_bf16_pair(dst0, c, res00, res01);
                            load_bf16_pair(dst1, c, res10, res11);
                            v00 += sp.s_vec0[lc + 0] + res00;
                            v01 += sp.s_vec0[lc + 1] + res01;
                            v10 += sp.s_vec0[lc + 0] + res10;
                            v11 += sp.s_vec0[lc + 1] + res11;
                            if (epi_mode == EPI_BIAS_RESID_SIGLIP_STATS) {
                                if (c < Config::VIS_WIDTH) {
                                    sx0 += v00; sxx0 += v00 * v00;
                                    sx1 += v10; sxx1 += v10 * v10;
                                }
                                if (c + 1 < Config::VIS_WIDTH) {
                                    sx0 += v01; sxx0 += v01 * v01;
                                    sx1 += v11; sxx1 += v11 * v11;
                                }
                            }
                        } else if (epi_mode == EPI_GEMMA_RESID_STATS) {
                            float res00, res01, res10, res11;
                            load_bf16_pair(dst0, c, res00, res01);
                            load_bf16_pair(dst1, c, res10, res11);
                            v00 += res00; v01 += res01;
                            v10 += res10; v11 += res11;
                            sxx0 += v00 * v00 + v01 * v01;
                            sxx1 += v10 * v10 + v11 * v11;
                        } else if (is_gemma_qkv || is_ae_qkv) {
                            v00 *= sc0; v01 *= sc0;
                            v10 *= sc1; v11 *= sc1;
                            if (c < 2304) {
                                float cs0, sn0, cs1, sn1;
                                load_bf16_pair(rope0, c & 255, cs0, sn0);
                                load_bf16_pair(rope1, c & 255, cs1, sn1);
                                const float nv00 = fmaf(-v01, sn0, v00 * cs0);
                                const float nv01 = fmaf( v00, sn0, v01 * cs0);
                                const float nv10 = fmaf(-v11, sn1, v10 * cs1);
                                const float nv11 = fmaf( v10, sn1, v11 * cs1);
                                v00 = nv00; v01 = nv01;
                                v10 = nv10; v11 = nv11;
                            }
                        } else if (epi_mode == EPI_AE_ACT_IN) {
                            v00 = silu_f(v00 + sp.s_vec0[lc + 0]);
                            v01 = silu_f(v01 + sp.s_vec0[lc + 1]);
                            v10 = silu_f(v10 + sp.s_vec0[lc + 0]);
                            v11 = silu_f(v11 + sp.s_vec0[lc + 1]);
                        } else if (epi_mode == EPI_AE_ACT_OUT) {
                            float cur00, cur01, cur10, cur11;
                            load_bf16_pair(dst0, c, cur00, cur01);
                            load_bf16_pair(dst1, c, cur10, cur11);
                            const float d00 = __bfloat162float(__float2bfloat16_rn(v00 * sc0 + sp.s_vec0[lc + 0]));
                            const float d01 = __bfloat162float(__float2bfloat16_rn(v01 * sc0 + sp.s_vec0[lc + 1]));
                            const float d10 = __bfloat162float(__float2bfloat16_rn(v10 * sc1 + sp.s_vec0[lc + 0]));
                            const float d11 = __bfloat162float(__float2bfloat16_rn(v11 * sc1 + sp.s_vec0[lc + 1]));
                            v00 = cur00 + d00; v01 = cur01 + d01;
                            v10 = cur10 + d10; v11 = cur11 + d11;
                        }

                        store_bf16_pair(dst0, c, v00, v01);
                        store_bf16_pair(dst1, c, v10, v11);
                        if (kv_dst0 != nullptr) {
                            store_bf16_pair(kv_dst0, c - kv_col_base, v00, v01);
                            store_bf16_pair(kv_dst1, c - kv_col_base, v10, v11);
                        }
                    }
                };
                emit_bf16_half(acc0, wg_n_off);
                if (n_halves == 2) {
                    emit_bf16_half(acc1, wg_n_off + 64);
                }

                if (epi_mode == EPI_BIAS_RESID_SIGLIP_STATS) {
                    sx0  += __shfl_xor_sync(0xffffffffu, sx0,  1);
                    sx0  += __shfl_xor_sync(0xffffffffu, sx0,  2);
                    sxx0 += __shfl_xor_sync(0xffffffffu, sxx0, 1);
                    sxx0 += __shfl_xor_sync(0xffffffffu, sxx0, 2);
                    sx1  += __shfl_xor_sync(0xffffffffu, sx1,  1);
                    sx1  += __shfl_xor_sync(0xffffffffu, sx1,  2);
                    sxx1 += __shfl_xor_sync(0xffffffffu, sxx1, 1);
                    sxx1 += __shfl_xor_sync(0xffffffffu, sxx1, 2);
                    if ((lane & 3) == 0) {
                        const int stats_tiles = extra0;
                        const int col_tile = aux2;
                        const int seq = g.siglip_seq;
                        g.siglip_ln_stats[size_t(col_tile) * seq + r0] = sx0;
                        g.siglip_ln_stats[size_t(col_tile) * seq + r1] = sx1;
                        g.siglip_ln_stats[size_t(stats_tiles + col_tile) * seq + r0] = sxx0;
                        g.siglip_ln_stats[size_t(stats_tiles + col_tile) * seq + r1] = sxx1;
                    }
                } else if (epi_mode == EPI_GEMMA_RESID_STATS) {
                    sxx0 += __shfl_xor_sync(0xffffffffu, sxx0, 1);
                    sxx0 += __shfl_xor_sync(0xffffffffu, sxx0, 2);
                    sxx1 += __shfl_xor_sync(0xffffffffu, sxx1, 1);
                    sxx1 += __shfl_xor_sync(0xffffffffu, sxx1, 2);
                    if (tile_mode == TILE_M64_N128) {
                        if (wg_id == 1 && (lane & 3) == 0) {
                            sp.s_vec0[lr0] = sxx0;
                            sp.s_vec0[lr1] = sxx1;
                        }
                        __syncthreads();
                        if (wg_id == 0 && (lane & 3) == 0) {
                            const int stats_row = extra0 + aux2;
                            const int stride = g.gemma_rms_stride;
                            g.gemma_rms_factor[size_t(stats_row) * stride + r0] = sxx0 + sp.s_vec0[lr0];
                            g.gemma_rms_factor[size_t(stats_row) * stride + r1] = sxx1 + sp.s_vec0[lr1];
                        }
                    } else if ((lane & 3) == 0) {
                        const int stats_row = extra0 + aux2;
                        const int stride = g.gemma_rms_stride;
                        g.gemma_rms_factor[size_t(stats_row) * stride + r0] = sxx0;
                        g.gemma_rms_factor[size_t(stats_row) * stride + r1] = sxx1;
                    }
                }
            }
        }

        // Slot 6: Cross-SM release publish (always sync CTA before scratchpad reuse)
        if (pub_id >= 0) {
            megakernel::publish_count(g.counter(pub_id), 1);
        } else {
            __syncthreads();
        }
        return 0;
    }
};

}  // namespace pi0_h100
