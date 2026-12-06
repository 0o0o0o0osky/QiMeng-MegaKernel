#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include "../globals.cuh"
#include "../include/attention/flash_mqa.cuh"
#include "../include/barrier.cuh"

namespace pi0_h100 {

enum AttnMode : int {
    ATTN_SIGLIP_MHA = 0,  // D=72/80 (DChunks=2), 2 WGs = 128 q-rows, direct out
    ATTN_GEMMA_MQA  = 1,  // D=256   (DChunks=4), 2 WGs = 128 q-rows, split-KV
    ATTN_AE_MQA     = 2,  // D=256   (DChunks=4), 2 WGs = 2 Q-heads (h0, h0+1), split-KV + state mask
};

// Opcode 3: WGMMA FlashAttention (SigLIP MHA + Gemma MQA + AE BlockPrefixCausal MQA).
template <class Config, class Step>
struct FlashAttnOp {
    static constexpr int opcode = Opcode::FlashAttn;
    static constexpr bool publishes_barrier = false;

    using scratchpad = qimeng_megakernel::hopper::attention::FlashAttnScratch;

    static_assert(sizeof(scratchpad) <= size_t(Config::DYNAMIC_SHARED_MEMORY) - 1024,
                  "FlashAttnOp scratchpad exceeds DYNAMIC_SHARED_MEMORY");

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using namespace qimeng_megakernel::hopper::attention;
        using qimeng_megakernel::hopper::bf16;
        using qimeng_megakernel::hopper::tma_load_2d;

        // Slot 1: Parse
        const int mode_layer   = ins[1];
        const int q_row_start  = ins[2];
        const int kv_blk0      = ins[3];
        const int kv_nblk      = ins[4];
        const int kv_valid_end = ins[5];
        const int prefix_len   = ins[6];
        const int state_key    = ins[7];
        const int kv_base_row  = ins[8];
        const int direct_out   = ins[9];
        const int dep_id       = ins[13];
        const int dep_exp      = ins[14];
        const int pub_id       = ins[15];

        const int attn_mode = mode_layer & 3;
        const int head_idx  = (mode_layer >> 8) & 255;
        const int kv_split  = (mode_layer >> 16) & 255;

        // Slot 2: Wait
        if (dep_exp > 0) {
            megakernel::await_count(g.counter(dep_id), unsigned(dep_exp));
        }

        auto &sp = *reinterpret_cast<scratchpad *>(scratch);
        const int tid = threadIdx.x;
        const int wg_id = tid >> 7;
        const int tid_wg = tid & 127;
        const int warp = tid_wg >> 5;
        const int lane = tid_wg & 31;
        const int lr0 = warp * 16 + (lane >> 2);
        const int lr1 = lr0 + 8;
        const int c_off = (lane & 3) * 2;

        float o_acc[4][32];
#pragma unroll
        for (int dc = 0; dc < 4; ++dc) {
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                o_acc[dc][i] = 0.0f;
            }
        }
        float m0 = -CUDART_INF_F, l0 = 0.0f;
        float m1 = -CUDART_INF_F, l1 = 0.0f;

        if (attn_mode == ATTN_SIGLIP_MHA) {
            // SigLIP: D=72 valid / 80 stride, 256 tokens/view (4 KV blocks of 64), direct out.
            constexpr float kSiglipScaleLog2 = 0.11785113019775793f * kLog2E;
            const int q_col = head_idx * Config::VIS_HEAD_DIM_PAD;
            const int k_col = Config::VIS_WIDTH_PAD + q_col;
            const int v_col = 2 * Config::VIS_WIDTH_PAD + q_col;

            load_siglip_tile_swizzle128(
                sp.smem_q[0][0], sp.smem_q[0][1],
                g.siglip_qkv_buf + size_t(q_row_start) * Config::VIS_QKV_PAD,
                Config::VIS_QKV_PAD, q_col);
            load_siglip_tile_swizzle128(
                sp.smem_q[1][0], sp.smem_q[1][1],
                g.siglip_qkv_buf + size_t(q_row_start + 64) * Config::VIS_QKV_PAD,
                Config::VIS_QKV_PAD, q_col);
            __syncthreads();

            for (int b = 0; b < kv_nblk; ++b) {
                const int st = b & 1;
                const int k_row = kv_base_row + (kv_blk0 + b) * 64;
                load_siglip_tile_swizzle128(
                    sp.smem_k[st][0], sp.smem_k[st][1],
                    g.siglip_qkv_buf + size_t(k_row) * Config::VIS_QKV_PAD,
                    Config::VIS_QKV_PAD, k_col);
                load_siglip_tile_swizzle128(
                    sp.smem_v[st][0], sp.smem_v[st][1],
                    g.siglip_qkv_buf + size_t(k_row) * Config::VIS_QKV_PAD,
                    Config::VIS_QKV_PAD, v_col);
                __syncthreads();

                float s_acc[32];
                flash_wgmma_qk<2>(s_acc, sp.smem_q[wg_id], sp.smem_k[st]);
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    s_acc[i] *= kSiglipScaleLog2;
                }

                uint32_t p_reg[4][4];
                flash_online_softmax_pack<2>(s_acc, o_acc, m0, l0, m1, l1, p_reg);
                flash_wgmma_pv<2>(o_acc, p_reg, sp.smem_v[st]);
                __syncthreads();
            }

            const float inv_l0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
            const float inv_l1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;
            const int gr0 = q_row_start + wg_id * 64 + lr0;
            const int gr1 = q_row_start + wg_id * 64 + lr1;
            bf16 *out0 = g.siglip_attn_out + size_t(gr0) * Config::VIS_WIDTH_PAD + q_col;
            bf16 *out1 = g.siglip_attn_out + size_t(gr1) * Config::VIS_WIDTH_PAD + q_col;
#pragma unroll
            for (int dc = 0; dc < 2; ++dc) {
#pragma unroll
                for (int g_i = 0; g_i < 8; ++g_i) {
                    const int d = dc * 64 + g_i * 8 + c_off;
                    if (d < Config::VIS_HEAD_DIM) {
                        *reinterpret_cast<__nv_bfloat162 *>(out0 + d) =
                            __floats2bfloat162_rn(o_acc[dc][4 * g_i + 0] * inv_l0,
                                                  o_acc[dc][4 * g_i + 1] * inv_l0);
                        *reinterpret_cast<__nv_bfloat162 *>(out1 + d) =
                            __floats2bfloat162_rn(o_acc[dc][4 * g_i + 2] * inv_l1,
                                                  o_acc[dc][4 * g_i + 3] * inv_l1);
                    } else if (d < Config::VIS_HEAD_DIM_PAD) {
                        *reinterpret_cast<__nv_bfloat162 *>(out0 + d) = __floats2bfloat162_rn(0.0f, 0.0f);
                        *reinterpret_cast<__nv_bfloat162 *>(out1 + d) = __floats2bfloat162_rn(0.0f, 0.0f);
                    }
                }
            }
        } else {
            // Gemma MQA (`ATTN_GEMMA_MQA`) or AE MQA (`ATTN_AE_MQA`): D = 256 (4 chunks), 2D TMA.
            constexpr float kMqaScaleLog2 = 0.0625f * kLog2E;
            const bool is_ae = (attn_mode == ATTN_AE_MQA);
            const CUtensorMap *desc_q = g.tma_table.get(is_ae ? DESC_AE_QKV_BUF : DESC_GEMMA_QKV_BUF);
            const CUtensorMap *desc_k = g.tma_table.get(is_ae ? DESC_AE_K_CACHE : DESC_GEMMA_K_CACHE);
            const CUtensorMap *desc_v = g.tma_table.get(is_ae ? DESC_AE_V_CACHE : DESC_GEMMA_V_CACHE);

            sp.bar.init(1);

            if (tid == 0) {
                sp.bar.expect_tx(2, 8u * scratchpad::kChunkBytes);
                const int q_r0 = is_ae ? 0 : q_row_start;
                const int q_r1 = is_ae ? 0 : (q_row_start + 64);
                const int q_c0 = head_idx * 256;
                const int q_c1 = is_ae ? ((head_idx + 1) * 256) : q_c0;
#pragma unroll
                for (int dc = 0; dc < 4; ++dc) {
                    tma_load_2d(sp.smem_q[0][dc], desc_q, sp.bar.ptr(2), q_c0 + dc * 64, q_r0);
                    tma_load_2d(sp.smem_q[1][dc], desc_q, sp.bar.ptr(2), q_c1 + dc * 64, q_r1);
                }
            }

            auto issue_kv = [&](int b_idx) {
                const int st = b_idx & 1;
                const int k_row = kv_base_row + (kv_blk0 + b_idx) * 64;
                if (tid == 0) {
                    sp.bar.expect_tx(st, 8u * scratchpad::kChunkBytes);
#pragma unroll
                    for (int dc = 0; dc < 4; ++dc) {
                        tma_load_2d(sp.smem_k[st][dc], desc_k, sp.bar.ptr(st), dc * 64, k_row);
                        tma_load_2d(sp.smem_v[st][dc], desc_v, sp.bar.ptr(st), dc * 64, k_row);
                    }
                }
            };

            if (kv_nblk > 0) {
                issue_kv(0);
            }
            sp.bar.wait(2, 0);

            for (int b = 0; b < kv_nblk; ++b) {
                const int st = b & 1;
                const int phase = (b >> 1) & 1;
                if (b + 1 < kv_nblk) {
                    issue_kv(b + 1);
                }
                sp.bar.wait(st, phase);

                float s_acc[32];
                flash_wgmma_qk<4>(s_acc, sp.smem_q[wg_id], sp.smem_k[st]);

                const int k_start = (kv_blk0 + b) * 64;
                const int valid_k = kv_valid_end - k_start;
                const bool need_oob_mask = (valid_k < 64);
                const bool need_state_mask = (is_ae && lr0 == 0 && (k_start + 64 > prefix_len));

#pragma unroll
                for (int g_i = 0; g_i < 8; ++g_i) {
                    const int c0 = g_i * 8 + c_off;
                    const int c1 = c0 + 1;
                    float s00 = s_acc[4 * g_i + 0] * kMqaScaleLog2;
                    float s01 = s_acc[4 * g_i + 1] * kMqaScaleLog2;
                    float s10 = s_acc[4 * g_i + 2] * kMqaScaleLog2;
                    float s11 = s_acc[4 * g_i + 3] * kMqaScaleLog2;
                    if (need_oob_mask) {
                        if (c0 >= valid_k) { s00 = -CUDART_INF_F; s10 = -CUDART_INF_F; }
                        if (c1 >= valid_k) { s01 = -CUDART_INF_F; s11 = -CUDART_INF_F; }
                    }
                    if (need_state_mask) {
                        const int key0 = k_start + c0;
                        const int key1 = k_start + c1;
                        if (!(key0 < prefix_len || key0 == state_key)) s00 = -CUDART_INF_F;
                        if (!(key1 < prefix_len || key1 == state_key)) s01 = -CUDART_INF_F;
                    }
                    s_acc[4 * g_i + 0] = s00;
                    s_acc[4 * g_i + 1] = s01;
                    s_acc[4 * g_i + 2] = s10;
                    s_acc[4 * g_i + 3] = s11;
                }

                uint32_t p_reg[4][4];
                flash_online_softmax_pack<4>(s_acc, o_acc, m0, l0, m1, l1, p_reg);
                flash_wgmma_pv<4>(o_acc, p_reg, sp.smem_v[st]);
                if (b + 1 < kv_nblk) {
                    __syncthreads();
                }
            }

            sp.bar.inval();

            const float inv_l0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
            const float inv_l1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;

            if (is_ae) {
                const int my_head = head_idx + wg_id;
                const int max_r = (ins[10] > 0) ? ins[10] : 64;
                const bool w0 = (lr0 < max_r);
                const bool w1 = (lr1 < max_r);
                if (direct_out) {
                    if (w0 || w1) {
                        bf16 *out0 = g.ae_attn_out + size_t(my_head * 64 + lr0) * 256;
                        bf16 *out1 = g.ae_attn_out + size_t(my_head * 64 + lr1) * 256;
#pragma unroll
                        for (int dc = 0; dc < 4; ++dc) {
#pragma unroll
                            for (int g_i = 0; g_i < 8; ++g_i) {
                                const int d = dc * 64 + g_i * 8 + c_off;
                                if (w0) {
                                    *reinterpret_cast<__nv_bfloat162 *>(out0 + d) =
                                        __floats2bfloat162_rn(o_acc[dc][4 * g_i + 0] * inv_l0,
                                                              o_acc[dc][4 * g_i + 1] * inv_l0);
                                }
                                if (w1) {
                                    *reinterpret_cast<__nv_bfloat162 *>(out1 + d) =
                                        __floats2bfloat162_rn(o_acc[dc][4 * g_i + 2] * inv_l1,
                                                              o_acc[dc][4 * g_i + 3] * inv_l1);
                                }
                            }
                        }
                    }
                } else {
                    if (w0 || w1) {
                        const size_t sp_base = size_t(kv_split) * 64 * Config::ENC_WIDTH;
                        bf16 *out0 = g.ae_attn_partial + sp_base + size_t(lr0) * Config::ENC_WIDTH + my_head * 256;
                        bf16 *out1 = g.ae_attn_partial + sp_base + size_t(lr1) * Config::ENC_WIDTH + my_head * 256;
#pragma unroll
                        for (int dc = 0; dc < 4; ++dc) {
#pragma unroll
                            for (int g_i = 0; g_i < 8; ++g_i) {
                                const int d = dc * 64 + g_i * 8 + c_off;
                                if (w0) {
                                    *reinterpret_cast<__nv_bfloat162 *>(out0 + d) =
                                        __floats2bfloat162_rn(o_acc[dc][4 * g_i + 0] * inv_l0,
                                                              o_acc[dc][4 * g_i + 1] * inv_l0);
                                }
                                if (w1) {
                                    *reinterpret_cast<__nv_bfloat162 *>(out1 + d) =
                                        __floats2bfloat162_rn(o_acc[dc][4 * g_i + 2] * inv_l1,
                                                              o_acc[dc][4 * g_i + 3] * inv_l1);
                                }
                            }
                        }
                        if ((lane & 3) == 0) {
                            const size_t st_base = size_t(kv_split) * 16 * 64 + size_t(my_head * 2) * 64;
                            if (w0) {
                                g.ae_attn_stats[st_base + lr0] = m0;
                                g.ae_attn_stats[st_base + 64 + lr0] = l0;
                            }
                            if (w1) {
                                g.ae_attn_stats[st_base + lr1] = m1;
                                g.ae_attn_stats[st_base + 64 + lr1] = l1;
                            }
                        }
                    }
                }
            } else {
                const int gr0 = q_row_start + wg_id * 64 + lr0;
                const int gr1 = q_row_start + wg_id * 64 + lr1;
                if (direct_out) {
                    bf16 *out0 = g.gemma_attn_out + size_t(gr0) * Config::ENC_WIDTH + head_idx * 256;
                    bf16 *out1 = g.gemma_attn_out + size_t(gr1) * Config::ENC_WIDTH + head_idx * 256;
#pragma unroll
                    for (int dc = 0; dc < 4; ++dc) {
#pragma unroll
                        for (int g_i = 0; g_i < 8; ++g_i) {
                            const int d = dc * 64 + g_i * 8 + c_off;
                            *reinterpret_cast<__nv_bfloat162 *>(out0 + d) =
                                __floats2bfloat162_rn(o_acc[dc][4 * g_i + 0] * inv_l0,
                                                      o_acc[dc][4 * g_i + 1] * inv_l0);
                            *reinterpret_cast<__nv_bfloat162 *>(out1 + d) =
                                __floats2bfloat162_rn(o_acc[dc][4 * g_i + 2] * inv_l1,
                                                      o_acc[dc][4 * g_i + 3] * inv_l1);
                        }
                    }
                } else {
                    const int seq_pad = g.gemma_seq_pad;
                    const size_t sp_base = size_t(kv_split) * seq_pad * Config::ENC_WIDTH;
                    bf16 *out0 = g.gemma_attn_partial + sp_base + size_t(gr0) * Config::ENC_WIDTH + head_idx * 256;
                    bf16 *out1 = g.gemma_attn_partial + sp_base + size_t(gr1) * Config::ENC_WIDTH + head_idx * 256;
#pragma unroll
                    for (int dc = 0; dc < 4; ++dc) {
#pragma unroll
                        for (int g_i = 0; g_i < 8; ++g_i) {
                            const int d = dc * 64 + g_i * 8 + c_off;
                            *reinterpret_cast<__nv_bfloat162 *>(out0 + d) =
                                __floats2bfloat162_rn(o_acc[dc][4 * g_i + 0] * inv_l0,
                                                      o_acc[dc][4 * g_i + 1] * inv_l0);
                            *reinterpret_cast<__nv_bfloat162 *>(out1 + d) =
                                __floats2bfloat162_rn(o_acc[dc][4 * g_i + 2] * inv_l1,
                                                      o_acc[dc][4 * g_i + 3] * inv_l1);
                        }
                    }
                    if ((lane & 3) == 0) {
                        const size_t st_base = size_t(kv_split) * 16 * seq_pad + size_t(head_idx * 2) * seq_pad;
                        g.gemma_attn_stats[st_base + gr0] = m0;
                        g.gemma_attn_stats[st_base + gr1] = m1;
                        g.gemma_attn_stats[st_base + seq_pad + gr0] = l0;
                        g.gemma_attn_stats[st_base + seq_pad + gr1] = l1;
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

}  // namespace pi0_h100
