#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include "../globals.cuh"
#include "../include/barrier.cuh"

namespace pi0_h100 {

// Opcode 4: Split-KV attention reduction for Gemma and Action Expert.
template <class Config, class Step>
struct AttnReduceOp {
    static constexpr int opcode = Opcode::AttnReduce;
    static constexpr bool publishes_barrier = false;

    static constexpr int kMaxSplits = 20;
    struct alignas(128) scratchpad {
        float w_norm[kMaxSplits][128];  // normalized split weight per row
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using qimeng_megakernel::hopper::bf16;

        // Slot 1: Parse
        const int is_ae      = ins[1];
        const int q_row0     = ins[2];
        const int head_idx   = ins[3];
        const int col_start  = ins[4];
        const int col_width  = ins[5];
        const int n_splits   = ins[6];
        const int n_rows     = ins[7];  // 128 for Gemma, 64 for AE
        const int dep_id     = ins[13];
        const int dep_exp    = ins[14];
        const int pub_id     = ins[15];

        if (n_splits <= 0 || n_splits > kMaxSplits || n_rows > 128) {
            asm volatile("trap;");
        }

        // Slot 2: Wait
        if (dep_exp > 0) {
            megakernel::await_count(g.counter(dep_id), unsigned(dep_exp));
        }

        auto &sp = *reinterpret_cast<scratchpad *>(scratch);
        const int tid = threadIdx.x;
        const int stats_row_stride = is_ae ? 64 : g.gemma_seq_pad;
        const float *stats_base = is_ae ? g.ae_attn_stats : g.gemma_attn_stats;

        // Slot 3: Compute normalized split weights per row in SMEM (1 thread per row)
        if (tid < n_rows) {
            const int r = q_row0 + tid;
            float max_m = -CUDART_INF_F;
            for (int s = 0; s < n_splits; ++s) {
                const size_t off = (size_t(s) * 16 + size_t(head_idx * 2)) * stats_row_stride + r;
                max_m = fmaxf(max_m, stats_base[off]);
            }
            float wsum = 0.0f;
            for (int s = 0; s < n_splits; ++s) {
                const size_t off = (size_t(s) * 16 + size_t(head_idx * 2)) * stats_row_stride + r;
                const float m_i = stats_base[off];
                const float l_i = stats_base[off + stats_row_stride];
                const float w = (m_i == -CUDART_INF_F || max_m == -CUDART_INF_F)
                    ? 0.0f : (l_i * exp2f(m_i - max_m));
                sp.w_norm[s][tid] = w;
                wsum += w;
            }
            const float inv = (wsum > 0.0f) ? (1.0f / wsum) : 0.0f;
            for (int s = 0; s < n_splits; ++s) {
                sp.w_norm[s][tid] *= inv;
            }
        }
        __syncthreads();

        // Slot 4 & 5: Vectorized 128-bit (8x BF16) weighted reduction over `[n_rows, col_width]`
        const bf16 *partial_base = is_ae ? g.ae_attn_partial : g.gemma_attn_partial;
        const size_t split_elem_stride = size_t(stats_row_stride) * Config::ENC_WIDTH;
        const int vecs = col_width >> 3;
        const int total_vecs = n_rows * vecs;

        for (int idx = tid; idx < total_vecs; idx += Config::NUM_THREADS) {
            const int lr = idx / vecs;
            const int c8 = (idx % vecs) * 8;
            const int col_in_head = col_start + c8;
            const int global_col = head_idx * 256 + col_in_head;
            const int r = q_row0 + lr;

            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int s = 0; s < n_splits; ++s) {
                const float w = sp.w_norm[s][lr];
                const bf16 *p = partial_base + size_t(s) * split_elem_stride
                              + size_t(r) * Config::ENC_WIDTH + global_col;
                const uint4 raw = *reinterpret_cast<const uint4 *>(p);
                const __nv_bfloat162 *bp = reinterpret_cast<const __nv_bfloat162 *>(&raw);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float2 v = __bfloat1622float2(bp[k]);
                    acc[2 * k + 0] = fmaf(v.x, w, acc[2 * k + 0]);
                    acc[2 * k + 1] = fmaf(v.y, w, acc[2 * k + 1]);
                }
            }

            uint4 out_v;
            __nv_bfloat162 *op = reinterpret_cast<__nv_bfloat162 *>(&out_v);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                op[k] = __floats2bfloat162_rn(acc[2 * k + 0], acc[2 * k + 1]);
            }
            if (is_ae) {
                bf16 *dst = g.ae_attn_out + size_t(head_idx * 64 + lr) * 256 + col_in_head;
                *reinterpret_cast<uint4 *>(dst) = out_v;
            } else {
                bf16 *dst = g.gemma_attn_out + size_t(r) * Config::ENC_WIDTH + global_col;
                *reinterpret_cast<uint4 *>(dst) = out_v;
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
