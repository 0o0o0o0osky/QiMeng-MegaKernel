#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include "../globals.cuh"
#include "../include/attention/flash_mqa.cuh"
#include "../include/barrier.cuh"

namespace pi0_a100 {

enum AttnMode : int {
    ATTN_SIGLIP_MHA = 0,  // D=72/80 (DChunks=2), 2 WGs = 128 q-rows, direct out
    ATTN_GEMMA_MQA  = 1,  // D=256   (DChunks=4), 2 WGs = 128 q-rows, split-KV
    ATTN_AE_HEAD_BLOCK     = 3,  // one head and one KV block per CTA
    ATTN_AE_MQA     = 2,  // D=256   (DChunks=4), 2 WGs = 2 Q-heads (h0, h0+1), split-KV + state mask
};

// Opcode 3: SM80 MMA FlashAttention (SigLIP MHA + Gemma MQA + AE BlockPrefixCausal MQA).
template <class Config, class Step>
struct FlashAttnOp {
    static constexpr int opcode = Opcode::FlashAttn;
    static constexpr bool publishes_barrier = false;

    using scratchpad = qimeng_megakernel::ampere::attention::FlashAttnScratch;

    static_assert(sizeof(scratchpad) <= size_t(Config::DYNAMIC_SHARED_MEMORY) - 1024,
                  "FlashAttnOp scratchpad exceeds DYNAMIC_SHARED_MEMORY");

    template <int Rows>
    static __device__ __noinline__ void small_head_block(const Step &g, const int *ins, scratchpad &sp) {
        using namespace qimeng_megakernel::ampere;
        using namespace qimeng_megakernel::ampere::gemm;
        const int tid = threadIdx.x, warp = tid / 32, lane = tid % 32;
        const int head = (ins[1] >> 8) & 255, split = (ins[1] >> 16) & 255;
        static_assert(Rows == 16 || Rows == 32 || Rows == 64);
        // A group of warps owns 16 query rows and shares one K/V block.
        constexpr int query_groups = Rows / 16;
        constexpr int warps_per_group = Config::NUM_WARPS / query_groups;
        const int group = warp / warps_per_group;
        const int local_warp = warp % warps_per_group;
        const int first_query = ins[2];
        const int kv_blk0 = ins[3];
        const int kv_nblk = ins[4];
        const int direct_out = ins[9];
        const int row = lane / 4, col = local_warp * 8 * query_groups + (lane % 4) * 2;
        const int query = first_query + 16 * group;
        static_assert(Config::DEC_HEAD_DIM == 256);

        copy_head_256<Rows, Config::DEC_QKV_OUT, Config::NUM_WARPS>(
            sp.smem_q[0], g.ae_qkv_buf + first_query * Config::DEC_QKV_OUT + head * Config::DEC_HEAD_DIM);
        copy_head_256<64, Config::DEC_HEAD_DIM, Config::NUM_WARPS>(
            sp.smem_k, g.ae_k_cache + size_t(ins[8] + kv_blk0 * 64) * Config::DEC_HEAD_DIM);
        cp_async_commit_group();

        constexpr int score_panels = (Rows + 31) / 32;
        float *s = reinterpret_cast<float *>(sp.smem_q[1][0]);
        bf16 *p = sp.smem_q[1][score_panels];
        float *inv = reinterpret_cast<float *>(sp.smem_q[1][score_panels + 1]);
        float *m_prev = inv + 64;
        float *l_prev = inv + 128;
        float *alpha_smem = inv + 192;

        float out[16 * query_groups] = {};
        for (int b = 0; b < kv_nblk; ++b) {
            const int key = (kv_blk0 + b) * 64;
            const int first = ins[8] + key;
            copy_head_256<64, Config::DEC_HEAD_DIM, Config::NUM_WARPS>(
                sp.smem_v, g.ae_v_cache + size_t(first) * Config::DEC_HEAD_DIM);
            cp_async_commit_group();
            // QK needs Q + K[b] (group 1 in flight = V[b]).
            cp_async_wait_group<1>();
            __syncthreads();

            float scores[4 * query_groups] = {};
#pragma unroll
            for (int d = 0; d < 4; ++d) {
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t a[4], b_frag[4];
                    load_a_frag_k16(a, sp.smem_q[0][d], group, lane, ks);
#pragma unroll
                    for (int n = 0; n < query_groups; ++n) {
                        const int panel = (local_warp * query_groups + n) / 2;
                        if ((n & 1) == 0)
                            load_b_frag_n16_k16(b_frag, sp.smem_k[d], lane, panel * 16, ks);
                        const int frag = (local_warp * query_groups + n) % 2;
                        mma_m16n8k16_bf16(scores[4 * n], scores[4 * n + 1], scores[4 * n + 2], scores[4 * n + 3],
                                          a, b_frag[2 * frag], b_frag[2 * frag + 1]);
                    }
                }
            }
#pragma unroll
            for (int i = 0; i < 4 * query_groups; ++i) {
                const int r = row + ((i % 4) / 2) * 8, c = col + (i / 4) * 8 + (i % 2);
                const int k = key + c;
                const bool valid = k < ins[5] && (query + r || k < ins[6] || k == ins[7]);
                s[(group * 16 + r) * 64 + c] = valid ? scores[i] * 0.09016844005556f : -CUDART_INF_F;
            }
            __syncthreads();

#pragma unroll
            for (int h = 0; h < 2 * query_groups; ++h) {
                const int r = warp + 8 * h;
                float a = s[r * 64 + lane * 2], bv = s[r * 64 + lane * 2 + 1], maximum = fmaxf(a, bv);
#pragma unroll
                for (int j = 16; j; j >>= 1)
                    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, j));
                const float prev_m = (b == 0) ? -CUDART_INF_F : m_prev[r];
                const float new_m = fmaxf(prev_m, maximum);
                const float alpha = (prev_m == -CUDART_INF_F || new_m == -CUDART_INF_F) ? 0.f : exp2f(prev_m - new_m);
                a = (a == -CUDART_INF_F || new_m == -CUDART_INF_F) ? 0.f : exp2f(a - new_m);
                bv = (bv == -CUDART_INF_F || new_m == -CUDART_INF_F) ? 0.f : exp2f(bv - new_m);
                float sum = a + bv;
#pragma unroll
                for (int j = 16; j; j >>= 1)
                    sum += __shfl_xor_sync(0xffffffff, sum, j);
                const int c = lane * 2;
                *reinterpret_cast<__nv_bfloat162 *>(p + r * 64 + ((c / 8) ^ (r & 7)) * 8 + c % 8) =
                    __floats2bfloat162_rn(a, bv);
                if (lane == 0) {
                    const float new_l = (b == 0 ? 0.f : l_prev[r] * alpha) + sum;
                    if (b > 0) alpha_smem[r] = alpha;
                    if (b + 1 < kv_nblk) {
                        m_prev[r] = new_m;
                        l_prev[r] = new_l;
                    } else {
                        inv[r] = new_l > 0 ? 1.f / new_l : 0.f;
                        if (!direct_out && first_query + r < ins[10]) {
                            const size_t off = (split * 16 + head * 2) * 64 + first_query + r;
                            g.ae_attn_stats[off] = new_m;
                            g.ae_attn_stats[off + 64] = new_l;
                        }
                    }
                }
            }
            cp_async_wait_group<0>();
            __syncthreads();

            if (b + 1 < kv_nblk) {
                copy_head_256<64, Config::DEC_HEAD_DIM, Config::NUM_WARPS>(
                    sp.smem_k, g.ae_k_cache + size_t(first + 64) * Config::DEC_HEAD_DIM);
                cp_async_commit_group();
            }
            if (b > 0) {
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const float sc = alpha_smem[group * 16 + row + h * 8];
#pragma unroll
                    for (int j = 0; j < 4 * query_groups; ++j) {
                        out[4 * j + 2 * h + 0] *= sc;
                        out[4 * j + 2 * h + 1] *= sc;
                    }
                }
            }
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                uint32_t a[4];
                load_a_frag_k16(a, p, group, lane, ks);
#pragma unroll
                for (int j = 0; j < 2 * query_groups; ++j) {
                    const int col16 = local_warp * 2 * query_groups + j;
                    const int r = ks * 16 + lane % 16, c = (col16 % 4) * 2 + lane / 16;
                    uint32_t b_frag[4];
                    ldmatrix_x4_trans(b_frag, reinterpret_cast<const uint4 *>(sp.smem_v[col16 / 4]) + r * 8 +
                                                  (c ^ (r & 7)));
#pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        const int i = 8 * j + 4 * n;
                        mma_m16n8k16_bf16(out[i], out[i + 1], out[i + 2], out[i + 3], a, b_frag[2 * n], b_frag[2 * n + 1]);
                    }
                }
            }
            if (b + 1 < kv_nblk) {
                __syncthreads();
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int r = row + h * 8;
            if (query + r < ins[10]) {
                bf16 *dst = (direct_out
                    ? (g.ae_attn_out + size_t(head * 64 + query + r) * 256)
                    : (g.ae_attn_partial + (size_t(split) * 64 + query + r) * Config::ENC_WIDTH + head * 256))
                    + local_warp * 32 * query_groups + (lane % 4) * 2;
                const float sc = inv[group * 16 + r];
#pragma unroll
                for (int j = 0; j < 4 * query_groups; ++j)
                    *reinterpret_cast<__nv_bfloat162 *>(dst + j * 8) = __floats2bfloat162_rn(
                        out[4 * j + 2 * h] * sc, out[4 * j + 2 * h + 1] * sc);
            }
        }
    }

    static __device__ __forceinline__ void store_head_tile_256(
            bf16 *out0, bf16 *out1, bool w0, bool w1, int c_off,
            const float (&o_acc)[4][32], float inv_l0, float inv_l1) {
        using qimeng_megakernel::ampere::bf16;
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

    static __device__ __noinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using namespace qimeng_megakernel::ampere::attention;
        using qimeng_megakernel::ampere::bf16;
        using qimeng_megakernel::ampere::cp_async_commit_group;
        using qimeng_megakernel::ampere::cp_async_load_2d_swizzle128;
        using qimeng_megakernel::ampere::cp_async_wait_group;
        using qimeng_megakernel::ampere::TensorDesc2D;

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
        if (attn_mode == ATTN_AE_HEAD_BLOCK) {
            if (ins[10] <= 16 || ins[11] == 16) small_head_block<16>(g, ins, sp);
            else if (ins[11] == 64) small_head_block<64>(g, ins, sp);
            else small_head_block<32>(g, ins, sp);
            if (pub_id >= 0) megakernel::publish_count(g.counter(pub_id), 1);
            else __syncthreads();
            return 0;
        }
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
            // When query_rows == 64 (1-view), both WGs share Q[0..63] and split 4 KV blocks 2+2.
            constexpr float kSiglipScaleLog2 = 0.11785113019775793f * kLog2E;
            const int q_col = head_idx * Config::VIS_HEAD_DIM_PAD;
            const int k_col = Config::VIS_WIDTH_PAD + q_col;
            const int v_col = 2 * Config::VIS_WIDTH_PAD + q_col;
            const bool split_wg_kv = (ins[11] == 64 && kv_nblk == 4);
            auto load_siglip = [&](bf16 *c0, bf16 *c1, int r_idx, int c_idx) {
                const bf16 *src = g.siglip_qkv_buf + size_t(r_idx) * Config::VIS_QKV_PAD;
                if (split_wg_kv) load_siglip_tile_swizzle128<128>(c0, c1, src, Config::VIS_QKV_PAD, c_idx, tid_wg);
                else load_siglip_tile_swizzle128(c0, c1, src, Config::VIS_QKV_PAD, c_idx);
            };

            load_siglip_tile_swizzle128(
                sp.smem_q[0][0], sp.smem_q[0][1],
                g.siglip_qkv_buf + size_t(q_row_start) * Config::VIS_QKV_PAD,
                Config::VIS_QKV_PAD, q_col);
            if (!split_wg_kv) {
                load_siglip_tile_swizzle128(
                    sp.smem_q[1][0], sp.smem_q[1][1],
                    g.siglip_qkv_buf + size_t(q_row_start + 64) * Config::VIS_QKV_PAD,
                    Config::VIS_QKV_PAD, q_col);
                if (kv_nblk > 0) {
                    load_siglip(sp.smem_k[0], sp.smem_k[1], kv_base_row + kv_blk0 * 64, k_col);
                }
            } else {
                load_siglip(sp.smem_k[wg_id * 2], sp.smem_k[wg_id * 2 + 1], kv_base_row + (kv_blk0 + wg_id * 2) * 64, k_col);
            }
            cp_async_commit_group();
            cp_async_wait_group<0>();
            __syncthreads();

            const int steps = split_wg_kv ? 2 : kv_nblk;
            const bf16 (*my_q)[64 * 64] = split_wg_kv ? sp.smem_q[0] : sp.smem_q[wg_id];
            bf16 (*my_k)[64 * 64] = split_wg_kv ? &sp.smem_k[wg_id * 2] : sp.smem_k;
            bf16 (*my_v)[64 * 64] = split_wg_kv ? &sp.smem_v[wg_id * 2] : sp.smem_v;

            for (int step = 0; step < steps; ++step) {
                const int blk = kv_blk0 + (split_wg_kv ? (wg_id * 2 + step) : step);
                load_siglip(my_v[0], my_v[1], kv_base_row + blk * 64, v_col);
                cp_async_commit_group();

                float s_acc[32];
                flash_mma_qk<2, Config::VIS_HEAD_DIM>(s_acc, my_q, my_k);
#pragma unroll
                for (int i = 0; i < 32; ++i) {
                    s_acc[i] *= kSiglipScaleLog2;
                }

                uint32_t p_reg[4][4];
                flash_online_softmax_pack<2>(s_acc, o_acc, m0, l0, m1, l1, p_reg);

                cp_async_wait_group<0>();
                __syncthreads();

                if (step + 1 < steps) {
                    load_siglip(my_k[0], my_k[1], kv_base_row + (blk + 1) * 64, k_col);
                    cp_async_commit_group();
                }

                flash_mma_pv<2, Config::VIS_HEAD_DIM>(o_acc, p_reg, my_v);

                if (step + 1 < steps) {
                    cp_async_wait_group<0>();
                    __syncthreads();
                }
            }

            if (split_wg_kv) {
                float *red = reinterpret_cast<float *>(sp.smem_q[1][0]);
                const int base_off = tid_wg * 40;
                if (wg_id == 1) {
                    red[base_off + 0] = m0;
                    red[base_off + 1] = m1;
                    red[base_off + 2] = l0;
                    red[base_off + 3] = l1;
#pragma unroll
                    for (int i = 0; i < 32; ++i) red[base_off + 4 + i] = o_acc[0][i];
#pragma unroll
                    for (int i = 0; i < 4; ++i) red[base_off + 36 + i] = o_acc[1][i];
                }
                __syncthreads();
                if (wg_id == 0) {
                    const float rm0 = red[base_off + 0], rm1 = red[base_off + 1];
                    const float rl0 = red[base_off + 2], rl1 = red[base_off + 3];
                    const float nm0 = fmaxf(m0, rm0), nm1 = fmaxf(m1, rm1);
                    const float a0 = (m0 == -CUDART_INF_F || nm0 == -CUDART_INF_F) ? 0.f : exp2f(m0 - nm0);
                    const float b0 = (rm0 == -CUDART_INF_F || nm0 == -CUDART_INF_F) ? 0.f : exp2f(rm0 - nm0);
                    const float a1 = (m1 == -CUDART_INF_F || nm1 == -CUDART_INF_F) ? 0.f : exp2f(m1 - nm1);
                    const float b1 = (rm1 == -CUDART_INF_F || nm1 == -CUDART_INF_F) ? 0.f : exp2f(rm1 - nm1);
                    l0 = l0 * a0 + rl0 * b0;
                    l1 = l1 * a1 + rl1 * b1;
#pragma unroll
                    for (int i = 0; i < 32; ++i) {
                        const float s0 = (i & 2) ? a1 : a0, s1 = (i & 2) ? b1 : b0;
                        o_acc[0][i] = o_acc[0][i] * s0 + red[base_off + 4 + i] * s1;
                    }
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const float s0 = (i & 2) ? a1 : a0, s1 = (i & 2) ? b1 : b0;
                        o_acc[1][i] = o_acc[1][i] * s0 + red[base_off + 36 + i] * s1;
                    }
                }
            }

            if (!split_wg_kv || wg_id == 0) {
                const float inv_l0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
                const float inv_l1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;
                const int wg_row_off = split_wg_kv ? 0 : (wg_id * 64);
                const int gr0 = q_row_start + wg_row_off + lr0;
                const int gr1 = q_row_start + wg_row_off + lr1;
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
            }
        } else {
            // Gemma MQA (`ATTN_GEMMA_MQA`) or AE MQA (`ATTN_AE_MQA`): D = 256 (4 chunks), cp.async.cg.
            constexpr float kMqaScaleLog2 = 0.0625f * kLog2E;
            const bool is_ae = (attn_mode == ATTN_AE_MQA);
            const TensorDesc2D *desc_q = g.desc_table.get(is_ae ? DESC_AE_QKV_BUF : DESC_GEMMA_QKV_BUF);
            const TensorDesc2D *desc_k = g.desc_table.get(is_ae ? DESC_AE_K_CACHE : DESC_GEMMA_K_CACHE);
            const TensorDesc2D *desc_v = g.desc_table.get(is_ae ? DESC_AE_V_CACHE : DESC_GEMMA_V_CACHE);

            const int q_r0 = is_ae ? 0 : q_row_start;
            const int q_r1 = is_ae ? 0 : (q_row_start + 64);
            const int q_c0 = head_idx * 256;
            const int q_c1 = is_ae ? ((head_idx + 1) * 256) : q_c0;
#pragma unroll
            for (int dc = 0; dc < 4; ++dc) {
                cp_async_load_2d_swizzle128<64>(sp.smem_q[0][dc], desc_q, q_c0 + dc * 64, q_r0);
                cp_async_load_2d_swizzle128<64>(sp.smem_q[1][dc], desc_q, q_c1 + dc * 64, q_r1);
            }
            if (kv_nblk > 0) {
                const int k_row0 = kv_base_row + kv_blk0 * 64;
#pragma unroll
                for (int dc = 0; dc < 4; ++dc) {
                    cp_async_load_2d_swizzle128<64>(sp.smem_k[dc], desc_k, dc * 64, k_row0);
                }
            }
            cp_async_commit_group();
            cp_async_wait_group<0>();
            __syncthreads();

            for (int b = 0; b < kv_nblk; ++b) {
                const int k_row = kv_base_row + (kv_blk0 + b) * 64;
#pragma unroll
                for (int dc = 0; dc < 4; ++dc) {
                    cp_async_load_2d_swizzle128<64>(sp.smem_v[dc], desc_v, dc * 64, k_row);
                }
                cp_async_commit_group();

                float s_acc[32];
                flash_mma_qk<4>(s_acc, sp.smem_q[wg_id], sp.smem_k);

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

                cp_async_wait_group<0>();
                __syncthreads();

                if (b + 1 < kv_nblk) {
                    const int k_row_next = kv_base_row + (kv_blk0 + b + 1) * 64;
#pragma unroll
                    for (int dc = 0; dc < 4; ++dc) {
                        cp_async_load_2d_swizzle128<64>(sp.smem_k[dc], desc_k, dc * 64, k_row_next);
                    }
                    cp_async_commit_group();
                }

                flash_mma_pv<4>(o_acc, p_reg, sp.smem_v);

                if (b + 1 < kv_nblk) {
                    cp_async_wait_group<0>();
                    __syncthreads();
                }
            }

            const float inv_l0 = l0 > 0.0f ? (1.0f / l0) : 0.0f;
            const float inv_l1 = l1 > 0.0f ? (1.0f / l1) : 0.0f;

            if (is_ae) {
                const int my_head = head_idx + wg_id;
                const int max_r = (ins[10] > 0) ? ins[10] : 64;
                const bool w0 = lr0 < max_r;
                const bool w1 = lr1 < max_r;
                if (w0 || w1) {
                    bf16 *out0 = direct_out
                        ? (g.ae_attn_out + size_t(my_head * 64 + lr0) * 256)
                        : (g.ae_attn_partial + size_t(kv_split) * 64 * Config::ENC_WIDTH + size_t(lr0) * Config::ENC_WIDTH + my_head * 256);
                    bf16 *out1 = direct_out
                        ? (g.ae_attn_out + size_t(my_head * 64 + lr1) * 256)
                        : (g.ae_attn_partial + size_t(kv_split) * 64 * Config::ENC_WIDTH + size_t(lr1) * Config::ENC_WIDTH + my_head * 256);
                    store_head_tile_256(out0, out1, w0, w1, c_off, o_acc, inv_l0, inv_l1);
                    if (!direct_out && (lane & 3) == 0) {
                        const size_t st_base = (size_t(kv_split) * 16 + my_head * 2) * 64;
                        if (w0) { g.ae_attn_stats[st_base + lr0] = m0; g.ae_attn_stats[st_base + 64 + lr0] = l0; }
                        if (w1) { g.ae_attn_stats[st_base + lr1] = m1; g.ae_attn_stats[st_base + 64 + lr1] = l1; }
                    }
                }
            } else {
                const int gr0 = q_row_start + wg_id * 64 + lr0;
                const int gr1 = q_row_start + wg_id * 64 + lr1;
                const int seq_pad = g.gemma_seq_pad;
                bf16 *out0 = direct_out
                    ? (g.gemma_attn_out + size_t(gr0) * Config::ENC_WIDTH + head_idx * 256)
                    : (g.gemma_attn_partial + size_t(kv_split) * seq_pad * Config::ENC_WIDTH + size_t(gr0) * Config::ENC_WIDTH + head_idx * 256);
                bf16 *out1 = direct_out
                    ? (g.gemma_attn_out + size_t(gr1) * Config::ENC_WIDTH + head_idx * 256)
                    : (g.gemma_attn_partial + size_t(kv_split) * seq_pad * Config::ENC_WIDTH + size_t(gr1) * Config::ENC_WIDTH + head_idx * 256);
                store_head_tile_256(out0, out1, true, true, c_off, o_acc, inv_l0, inv_l1);
                if (!direct_out && (lane & 3) == 0) {
                    const size_t st_base = size_t(kv_split) * 16 * seq_pad + size_t(head_idx * 2) * seq_pad;
                    g.gemma_attn_stats[st_base + gr0] = m0;
                    g.gemma_attn_stats[st_base + gr1] = m1;
                    g.gemma_attn_stats[st_base + seq_pad + gr0] = l0;
                    g.gemma_attn_stats[st_base + seq_pad + gr1] = l1;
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

}  // namespace pi0_a100
