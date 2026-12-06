#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../globals.cuh"
#include "../include/barrier.cuh"
#include "../include/gemm/mma_cpasync.cuh"

namespace pi0_a100 {

enum NormAuxSubOp : int {
    SUBOP_SIGLIP_STATS         = 0,  // Optional FC2 split-K reduce + bias + resid -> vision_x, then sum(x), sum(x^2)
    SUBOP_SIGLIP_FINAL_NORM    = 1,  // Optional FC2 split-K reduce + bias + resid -> vision_x, then LayerNorm -> siglip_x_normed
    SUBOP_SIGLIP_SPLITK_REDUCE = 2,  // Standalone FC2 split-K reduce + bias + resid -> vision_x (layer test)
    SUBOP_GEMMA_RMSN           = 3,  // Optional Down split-K reduce + resid -> encoder_x, then RMS inv -> rms_factor
    SUBOP_GEMMA_SPLITK_REDUCE  = 4,  // Standalone Down split-K reduce + resid -> encoder_x (layer/module test)
    SUBOP_AE_RMSN              = 5,  // Optional OProj/Down split-K reduce -> x_acc, cast -> x, RMS inv -> rms_factor
    SUBOP_AE_SPLITK_REDUCE     = 6,  // Standalone OProj/Down split-K reduce -> x_acc (layer/module test)
};

// Opcode 5: Warp-per-token normalization, stats, and deterministic FP32 Split-K reduction.
template <class Config, class Step>
struct NormAuxOp {
    static constexpr int opcode = Opcode::NormAux;
    static constexpr bool publishes_barrier = false;

    struct alignas(128) scratchpad {
        float warp_sq[Config::NUM_WARPS];
    };

    static __device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, d);
        }
        return v;
    }

    template <int K>
    static __device__ __forceinline__ void add_splitk_unrolled(
            float4 &acc, const float *base, size_t plane_elems, size_t offset) {
        float4 p[K];
#pragma unroll
        for (int s = 0; s < K; ++s) {
            p[s] = *reinterpret_cast<const float4 *>(base + size_t(s) * plane_elems + offset);
        }
#pragma unroll
        for (int s = 0; s < K; ++s) {
            acc.x += p[s].x; acc.y += p[s].y; acc.z += p[s].z; acc.w += p[s].w;
        }
    }

    static __device__ __forceinline__ void add_splitk_float4(
            float4 &acc, const float *base, size_t plane_elems, int num_splits, size_t offset) {
        if (num_splits == 4)      add_splitk_unrolled<4>(acc, base, plane_elems, offset);
        else if (num_splits == 6) add_splitk_unrolled<6>(acc, base, plane_elems, offset);
        else if (num_splits == 8) add_splitk_unrolled<8>(acc, base, plane_elems, offset);
        else {
            for (int s = 0; s < num_splits; ++s) {
                const float4 p = *reinterpret_cast<const float4 *>(base + size_t(s) * plane_elems + offset);
                acc.x += p.x; acc.y += p.y; acc.z += p.z; acc.w += p.w;
            }
        }
    }

    static __device__ __noinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using qimeng_megakernel::ampere::bf16;

        // Slot 1: Parse
        const int sub_op      = ins[1];
        const int token_row   = ins[2];
        const int num_tokens  = ins[3];
        const int param0      = ins[4];  // stats_row / weight_row / norm_sel
        const int param1      = ins[5];  // sq_row / fc2_layer
        const int num_splits  = ins[6];  // 0 = no split-K reduce; >0 = reduce num_splits planes from splitk_fp32
        const int split_rows  = ins[7];  // rows per split plane (siglip_seq, gemma_seq_pad, or 64)
        const int bias_layer  = ins[8];  // layer index for siglip_fc2_b when reducing FC2
        const int dep_id      = ins[13];
        const int dep_exp     = ins[14];
        const int pub_id      = ins[15];

        // Slot 2: Wait
        if (dep_exp > 0) {
            megakernel::await_count(g.counter(dep_id), unsigned(dep_exp));
        }

        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;

        // Fast 256-thread cooperative single-token path for AE RMSN / Split-K reduce
        // (1024 floats = 256 float4 -> exactly 1 float4 per thread across 64 CTAs!).
        if ((sub_op == SUBOP_AE_RMSN || sub_op == SUBOP_AE_SPLITK_REDUCE) && num_tokens == 1) {
            constexpr int kW = Config::DEC_WIDTH;  // 1024
            const int tok = token_row;
            const int c = tid * 4;
            float *x_acc_row = g.ae_x_acc + size_t(tok) * kW;
            float4 v = *reinterpret_cast<const float4 *>(x_acc_row + c);
            if (num_splits > 0) {
                add_splitk_float4(v, g.splitk_fp32, size_t(split_rows) * kW, num_splits, size_t(tok) * kW + c);
                *reinterpret_cast<float4 *>(x_acc_row + c) = v;
            }
            if (sub_op == SUBOP_AE_RMSN) {
                bf16 *x_bf_row = g.ae_x + size_t(tok) * kW;
                const __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
                const __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
                uint2 bout;
                bout.x = *reinterpret_cast<const uint32_t *>(&b01);
                bout.y = *reinterpret_cast<const uint32_t *>(&b23);
                if (Config::PACKED_AE_ACTIVATIONS && param0 < 2) {
                    qimeng_megakernel::ampere::gemm::store_mma_a_pairs(g.ae_x, tok, c, kW, bout);
                } else {
                    *reinterpret_cast<uint2 *>(x_bf_row + c) = bout;
                }

                float sq = (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
                sq = warp_sum(sq);
                auto &sp = *reinterpret_cast<scratchpad *>(scratch);
                if (lane == 0) {
                    sp.warp_sq[warp] = sq;
                }
                __syncthreads();
                if (tid == 0) {
                    float total = 0.0f;
#pragma unroll
                    for (int w = 0; w < Config::NUM_WARPS; ++w) {
                        total += sp.warp_sq[w];
                    }
                    g.ae_rms_factor[size_t(param0) * 64 + tok] =
                        rsqrtf(total * (1.0f / float(kW)) + Config::AE_RMS_EPS);
                    if (pub_id >= 0) {
                        asm volatile("red.release.gpu.global.add.u32 [%0], %1;"
                                     :: "l"(g.counter(pub_id)), "r"(1) : "memory");
                    }
                }
                __syncthreads();
                return 0;
            }
            if (pub_id >= 0) {
                megakernel::publish_count(g.counter(pub_id), 1);
            }
            return 0;
        }

        // Each warp processes 1 token (up to 8 tokens per CTA, loop if num_tokens > 8).
        for (int t = warp; t < num_tokens; t += Config::NUM_WARPS) {
            const int tok = token_row + t;

            if (sub_op == SUBOP_SIGLIP_STATS || sub_op == SUBOP_SIGLIP_FINAL_NORM ||
                sub_op == SUBOP_SIGLIP_SPLITK_REDUCE) {
                constexpr int kW = Config::VIS_WIDTH;          // 1152
                constexpr int kWPad = Config::VIS_WIDTH_PAD;   // 1280
                bf16 *x_row = g.siglip_vision_x + size_t(tok) * kWPad;
                const bf16 *bias = (num_splits > 0)
                    ? (g.siglip_fc2_b + size_t(bias_layer) * kWPad)
                    : nullptr;

                float sx = 0.0f;
                float sxx = 0.0f;
                for (int c = lane * 4; c < kW; c += 128) {
                    const uint2 xb = *reinterpret_cast<const uint2 *>(x_row + c);
                    const __nv_bfloat162 x01 = *reinterpret_cast<const __nv_bfloat162 *>(&xb.x);
                    const __nv_bfloat162 x23 = *reinterpret_cast<const __nv_bfloat162 *>(&xb.y);
                    float2 f01 = __bfloat1622float2(x01);
                    float2 f23 = __bfloat1622float2(x23);
                    if (num_splits > 0) {
                        const uint2 bb = *reinterpret_cast<const uint2 *>(bias + c);
                        float2 a01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&bb.x));
                        float2 a23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&bb.y));
                        float4 acc = make_float4(a01.x, a01.y, a23.x, a23.y);
                        add_splitk_float4(acc, g.splitk_fp32, size_t(split_rows) * kWPad, num_splits, size_t(tok) * kWPad + c);
                        const __nv_bfloat162 u01 = __floats2bfloat162_rn(f01.x + acc.x, f01.y + acc.y);
                        const __nv_bfloat162 u23 = __floats2bfloat162_rn(f23.x + acc.z, f23.y + acc.w);
                        uint2 uout;
                        uout.x = *reinterpret_cast<const uint32_t *>(&u01);
                        uout.y = *reinterpret_cast<const uint32_t *>(&u23);
                        *reinterpret_cast<uint2 *>(x_row + c) = uout;
                        f01 = __bfloat1622float2(u01);
                        f23 = __bfloat1622float2(u23);
                    }
                    sx  += (f01.x + f01.y) + (f23.x + f23.y);
                    sxx += (f01.x * f01.x + f01.y * f01.y) + (f23.x * f23.x + f23.y * f23.y);
                }

                if (sub_op == SUBOP_SIGLIP_STATS) {
                    sx = warp_sum(sx);
                    sxx = warp_sum(sxx);
                    if (lane == 0) {
                        const int seq = g.siglip_seq;
                        g.siglip_ln_stats[size_t(param0) * seq + tok] = sx;
                        g.siglip_ln_stats[size_t(param1) * seq + tok] = sxx;
                    }
                } else if (sub_op == SUBOP_SIGLIP_FINAL_NORM) {
                    sx = warp_sum(sx);
                    const float mean = sx / float(kW);
                    float sq = 0.0f;
                    for (int c = lane; c < kW; c += 32) {
                        const float dv = __bfloat162float(x_row[c]) - mean;
                        sq += dv * dv;
                    }
                    sq = warp_sum(sq);
                    const float inv_std = rsqrtf(sq / float(kW) + Config::SIGLIP_LN_EPS);
                    const bf16 *gamma = g.siglip_ln_gamma + size_t(param0) * kW;
                    const bf16 *beta  = g.siglip_ln_beta  + size_t(param0) * kW;
                    bf16 *out_row = g.siglip_x_normed + size_t(tok) * kWPad;
                    for (int c = lane; c < kWPad; c += 32) {
                        if (c < kW) {
                            const float xn = (__bfloat162float(x_row[c]) - mean) * inv_std;
                            const float y = xn * __bfloat162float(gamma[c]) + __bfloat162float(beta[c]);
                            out_row[c] = __float2bfloat16_rn(y);
                        } else {
                            out_row[c] = __float2bfloat16_rn(0.0f);
                        }
                    }
                }
            } else if (sub_op == SUBOP_GEMMA_RMSN || sub_op == SUBOP_GEMMA_SPLITK_REDUCE) {
                constexpr int kW = Config::ENC_WIDTH;  // 2048
                bf16 *x_row = g.gemma_enc_x + size_t(tok) * kW;
                float sq = 0.0f;
                for (int c = lane * 4; c < kW; c += 128) {
                    const uint2 xb = *reinterpret_cast<const uint2 *>(x_row + c);
                    float2 f01 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&xb.x));
                    float2 f23 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&xb.y));
                    if (num_splits > 0) {
                        float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                        add_splitk_float4(acc, g.splitk_fp32, size_t(split_rows) * kW, num_splits, size_t(tok) * kW + c);
                        f01 = make_float2(f01.x + acc.x, f01.y + acc.y);
                        f23 = make_float2(f23.x + acc.z, f23.y + acc.w);
                        const __nv_bfloat162 u01 = __floats2bfloat162_rn(f01.x, f01.y);
                        const __nv_bfloat162 u23 = __floats2bfloat162_rn(f23.x, f23.y);
                        uint2 uout;
                        uout.x = *reinterpret_cast<const uint32_t *>(&u01);
                        uout.y = *reinterpret_cast<const uint32_t *>(&u23);
                        *reinterpret_cast<uint2 *>(x_row + c) = uout;
                        f01 = __bfloat1622float2(u01);
                        f23 = __bfloat1622float2(u23);
                    }
                    sq += (f01.x * f01.x + f01.y * f01.y) + (f23.x * f23.x + f23.y * f23.y);
                }
                if (sub_op == SUBOP_GEMMA_RMSN) {
                    sq = warp_sum(sq);
                    if (lane == 0) {
                        g.gemma_rms_factor[size_t(param0) * g.gemma_rms_stride + tok] =
                            rsqrtf(sq / float(kW) + Config::GEMMA_RMS_EPS);
                    }
                }
            } else if (sub_op == SUBOP_AE_RMSN || sub_op == SUBOP_AE_SPLITK_REDUCE) {
                constexpr int kW = Config::DEC_WIDTH;  // 1024
                float *x_acc_row = g.ae_x_acc + size_t(tok) * kW;
                bf16 *x_bf_row = g.ae_x + size_t(tok) * kW;
                float sq = 0.0f;
                for (int c = lane * 4; c < kW; c += 128) {
                    float4 v = *reinterpret_cast<const float4 *>(x_acc_row + c);
                    if (num_splits > 0) {
                        add_splitk_float4(v, g.splitk_fp32, size_t(split_rows) * kW, num_splits, size_t(tok) * kW + c);
                        *reinterpret_cast<float4 *>(x_acc_row + c) = v;
                    }
                    if (sub_op == SUBOP_AE_RMSN) {
                        const __nv_bfloat162 b01 = __floats2bfloat162_rn(v.x, v.y);
                        const __nv_bfloat162 b23 = __floats2bfloat162_rn(v.z, v.w);
                        uint2 bout;
                        bout.x = *reinterpret_cast<const uint32_t *>(&b01);
                        bout.y = *reinterpret_cast<const uint32_t *>(&b23);
                        if (Config::PACKED_AE_ACTIVATIONS && param0 < 2) {
                            qimeng_megakernel::ampere::gemm::store_mma_a_pairs(g.ae_x, tok, c, kW, bout);
                        } else {
                            *reinterpret_cast<uint2 *>(x_bf_row + c) = bout;
                        }
                        sq += (v.x * v.x + v.y * v.y) + (v.z * v.z + v.w * v.w);
                    }
                }
                if (sub_op == SUBOP_AE_RMSN) {
                    sq = warp_sum(sq);
                    if (lane == 0) {
                        g.ae_rms_factor[size_t(param0) * 64 + tok] =
                            rsqrtf(sq / float(kW) + Config::AE_RMS_EPS);
                    }
                }
            }
        }

        // Slot 6: Publish
        if (pub_id >= 0) {
            megakernel::publish_count(g.counter(pub_id), 1);
        }
        return 0;
    }
};

}  // namespace pi0_a100
