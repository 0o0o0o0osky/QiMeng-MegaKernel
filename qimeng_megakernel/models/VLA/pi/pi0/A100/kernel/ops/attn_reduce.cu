#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include "../globals.cuh"
#include "../include/barrier.cuh"

namespace pi0_a100 {

// Opcode 4: Split-KV attention reduction for Gemma and Action Expert.
template <class Config, class Step>
struct AttnReduceOp {
    static constexpr int opcode = Opcode::AttnReduce;
    static constexpr bool publishes_barrier = false;

    static constexpr int kMaxSplits = 20;
    struct alignas(128) scratchpad {
        float w_norm[kMaxSplits][128];  // normalized split weight per row
    };

    template <int kCount>
    static __device__ __forceinline__ void reduce_splits(
            const Step &g, const scratchpad &sp, const bf16 *partial_base,
            size_t split_elem_stride, int n_splits, int q_row0, int head_idx,
            int col_start, int vecs, int total_vecs, int is_ae, int tid) {
        using qimeng_megakernel::ampere::bf16;
        for (int idx = tid; idx < total_vecs; idx += Config::NUM_THREADS) {
            const int lr = idx / vecs;
            const int c8 = (idx % vecs) * 8;
            const int col_in_head = col_start + c8;
            const int global_col = head_idx * 256 + col_in_head;
            const int r = q_row0 + lr;
            const bf16 *row_base = partial_base + size_t(r) * Config::ENC_WIDTH + global_col;

            float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if constexpr (kCount > 0) {
                uint4 raw[kCount];
#pragma unroll
                for (int s = 0; s < kCount; ++s) {
                    raw[s] = *reinterpret_cast<const uint4 *>(row_base + size_t(s) * split_elem_stride);
                }
#pragma unroll
                for (int s = 0; s < kCount; ++s) {
                    const float w = sp.w_norm[s][lr];
                    const __nv_bfloat162 *bp = reinterpret_cast<const __nv_bfloat162 *>(&raw[s]);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float2 v = __bfloat1622float2(bp[k]);
                        acc[2 * k + 0] = fmaf(v.x, w, acc[2 * k + 0]);
                        acc[2 * k + 1] = fmaf(v.y, w, acc[2 * k + 1]);
                    }
                }
            } else {
                for (int s = 0; s < n_splits; ++s) {
                    const float w = sp.w_norm[s][lr];
                    const uint4 raw = *reinterpret_cast<const uint4 *>(row_base + size_t(s) * split_elem_stride);
                    const __nv_bfloat162 *bp = reinterpret_cast<const __nv_bfloat162 *>(&raw);
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float2 v = __bfloat1622float2(bp[k]);
                        acc[2 * k + 0] = fmaf(v.x, w, acc[2 * k + 0]);
                        acc[2 * k + 1] = fmaf(v.y, w, acc[2 * k + 1]);
                    }
                }
            }

            uint4 out_v;
            __nv_bfloat162 *op = reinterpret_cast<__nv_bfloat162 *>(&out_v);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                op[k] = __floats2bfloat162_rn(acc[2 * k + 0], acc[2 * k + 1]);
            }
            bf16 *dst = is_ae
                ? (g.ae_attn_out + size_t(head_idx * 64 + lr) * 256 + col_in_head)
                : (g.gemma_attn_out + size_t(r) * Config::ENC_WIDTH + global_col);
            *reinterpret_cast<uint4 *>(dst) = out_v;
        }
    }

    static __device__ __noinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using qimeng_megakernel::ampere::bf16;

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

        // Four lane groups reduce independent KV splits for each eight-row block.
        constexpr int kRowsPerWarp = 8;
        constexpr int kSplitGroups = 32 / kRowsPerWarp;
        auto normalize = [&]<int MaxSplits>() {
            constexpr int kPieces = (MaxSplits + kSplitGroups - 1) / kSplitGroups;
            const int group = (tid % 32) / kRowsPerWarp;
            for (int row0 = 0; row0 < n_rows; row0 += Config::NUM_WARPS * kRowsPerWarp) {
                const int row = row0 + (tid / 32) * kRowsPerWarp + tid % kRowsPerWarp;
                float maxima[kPieces];
                float weights[kPieces];
                float maximum = -CUDART_INF_F;
#pragma unroll
                for (int i = 0; i < kPieces; ++i) {
                    const int split = i * kSplitGroups + group;
                    float m = -CUDART_INF_F;
                    float l = 0.f;
                    if (row < n_rows && split < n_splits) {
                        const int off = (split * 16 + head_idx * 2) * stats_row_stride + q_row0 + row;
                        m = stats_base[off];
                        l = stats_base[off + stats_row_stride];
                    }
                    maxima[i] = m;
                    weights[i] = l;
                    maximum = fmaxf(maximum, m);
                }
#pragma unroll
                for (int delta = kRowsPerWarp; delta < 32; delta *= 2) {
                    maximum = fmaxf(maximum, __shfl_xor_sync(0xffffffff, maximum, delta));
                }
                float sum = 0.f;
#pragma unroll
                for (int i = 0; i < kPieces; ++i) {
                    weights[i] = maxima[i] == -CUDART_INF_F ? 0.f : weights[i] * exp2f(maxima[i] - maximum);
                    sum += weights[i];
                }
#pragma unroll
                for (int delta = kRowsPerWarp; delta < 32; delta *= 2) {
                    sum += __shfl_xor_sync(0xffffffff, sum, delta);
                }
                const float inv = sum > 0.f ? 1.f / sum : 0.f;
#pragma unroll
                for (int i = 0; i < kPieces; ++i) {
                    const int split = i * kSplitGroups + group;
                    if (row < n_rows && split < n_splits) {
                        sp.w_norm[split][row] = weights[i] * inv;
                    }
                }
            }
        };
        if (n_splits <= 8) {
            normalize.template operator()<8>();
        } else {
            normalize.template operator()<kMaxSplits>();
        }
        __syncthreads();

        // Slot 4 & 5: Vectorized 128-bit (8x BF16) weighted reduction over `[n_rows, col_width]`
        const bf16 *partial_base = is_ae ? g.ae_attn_partial : g.gemma_attn_partial;
        const size_t split_elem_stride = size_t(stats_row_stride) * Config::ENC_WIDTH;
        const int vecs = col_width >> 3;
        const int total_vecs = n_rows * vecs;

        if (n_splits == 4)       reduce_splits<4>(g, sp, partial_base, split_elem_stride, n_splits, q_row0, head_idx, col_start, vecs, total_vecs, is_ae, tid);
        else if (n_splits == 6)  reduce_splits<6>(g, sp, partial_base, split_elem_stride, n_splits, q_row0, head_idx, col_start, vecs, total_vecs, is_ae, tid);
        else if (n_splits == 8)  reduce_splits<8>(g, sp, partial_base, split_elem_stride, n_splits, q_row0, head_idx, col_start, vecs, total_vecs, is_ae, tid);
        else if (n_splits == 10) reduce_splits<10>(g, sp, partial_base, split_elem_stride, n_splits, q_row0, head_idx, col_start, vecs, total_vecs, is_ae, tid);
        else                     reduce_splits<0>(g, sp, partial_base, split_elem_stride, n_splits, q_row0, head_idx, col_start, vecs, total_vecs, is_ae, tid);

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
