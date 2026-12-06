#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include "../barrier.cuh"
#include "../gemm/mma_cpasync.cuh"
#include "../tensor_view.cuh"

// ============================================================================
// flash_mqa.cuh: SM80 MMA FlashAttention core.
//
// Two warpgroups (8 warps = 256 threads) share K/V tiles (`Bc = 64`) in 128 KiB
// SMEM (`smem_q[2]` 64 KiB + `smem_k` 32 KiB + `smem_v` 32 KiB <= 160 KiB)
// with full cp.async compute/memory overlap (V[b] loads during QK^T[b],
// K[b+1] loads during Softmax[b] + PV[b]):
//   - QK^T: `ldmatrix.x4` + `mma.sync.aligned.m16n8k16` (128B swizzle)
//   - Online Softmax: register-resident warp shuffles (0 SMEM, 0 syncthreads!)
//   - PV:   `ldmatrix.x4.trans` + `mma.sync.aligned.m16n8k16` (0 SMEM P!)
//
// Supports all 3 Pi0 attention regimes in one core:
//   - SigLIP MHA (`D_chunks = 2`, 72 valid / 80 stride, direct output)
//   - Gemma MQA  (`D_chunks = 4`, D = 256, 2 q-tiles of 64 per CTA, split-KV)
//   - AE MQA     (`D_chunks = 4`, D = 256, 2 Q-heads packed per CTA, state mask)
// ============================================================================

namespace qimeng_megakernel::ampere::attention {

using qimeng_megakernel::ampere::bf16;
using qimeng_megakernel::ampere::cp_async_cg_16;
using qimeng_megakernel::ampere::gemm::ldmatrix_x4;
using qimeng_megakernel::ampere::gemm::ldmatrix_x4_trans;
using qimeng_megakernel::ampere::gemm::load_a_frag_k16;
using qimeng_megakernel::ampere::gemm::load_b_frag_n16_k16;
using qimeng_megakernel::ampere::gemm::mma_m16n8k16_bf16;

constexpr float kLog2E = 1.44269504088896340736f;

struct alignas(1024) FlashAttnScratch {
    static constexpr int kMaxDChunks = 4;  // up to D = 256

    alignas(1024) bf16 smem_q[2][kMaxDChunks][64 * 64];  // 64 KiB
    alignas(1024) bf16 smem_k[kMaxDChunks][64 * 64];     // 32 KiB
    alignas(1024) bf16 smem_v[kMaxDChunks][64 * 64];     // 32 KiB
};

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float lo_f, float hi_f) {
    const uint16_t lo = __bfloat16_as_ushort(__float2bfloat16_rn(lo_f));
    const uint16_t hi = __bfloat16_as_ushort(__float2bfloat16_rn(hi_f));
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

// Cooperative cp.async.cg load of `[64, 72]` bf16 (stride `row_stride`)
// into two SWIZZLE_128B `[64, 64]` SMEM chunks, zeroing cols `[72, 128)`.
template <int Stride = 256>
__device__ __forceinline__ void load_siglip_tile_swizzle128(
        bf16 *chunk0, bf16 *chunk1,
        const bf16 *gmem_base, int row_stride, int col_offset,
        int tid_local = threadIdx.x) {
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 *c0 = reinterpret_cast<uint4 *>(chunk0);
    uint4 *c1 = reinterpret_cast<uint4 *>(chunk1);
#pragma unroll
    for (int idx = tid_local; idx < 64 * 8; idx += Stride) {
        const int r = idx >> 3;
        const int ch = idx & 7;
        const int phys = (r << 3) | (ch ^ (r & 7));
        const bf16 *src_row = gmem_base + size_t(r) * row_stride + col_offset;
        cp_async_cg_16(c0 + phys, src_row + (ch << 3));
        if (ch == 0) {
            cp_async_cg_16(c1 + phys, src_row + 64);
        } else {
            c1[phys] = zero4;
        }
    }
}

// Compute `s_acc[32] = Q[wg] * K^T` over `DChunks` chunks of 64 BF16.
template <int DChunks, int HeadDim = 64 * DChunks>
__device__ __forceinline__ void flash_mma_qk(
        float (&s_acc)[32],
        const bf16 smem_q[][64 * 64],
        const bf16 smem_k[][64 * 64]) {
    const int tid_wg = threadIdx.x & 127;
    const int warp = tid_wg >> 5;
    const int lane = tid_wg & 31;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        s_acc[i] = 0.0f;
    }
#pragma unroll 1
    for (int dc = 0; dc < DChunks; ++dc) {
#pragma unroll 1
        for (int ks = 0; ks < 4 && dc * 64 + ks * 16 < HeadDim; ++ks) {
            uint32_t q[4];
            load_a_frag_k16(q, smem_q[dc], warp, lane, ks);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                uint32_t k[4];
                load_b_frag_n16_k16(k, smem_k[dc], lane, p * 16, ks);
                mma_m16n8k16_bf16(
                    s_acc[8 * p + 0], s_acc[8 * p + 1], s_acc[8 * p + 2], s_acc[8 * p + 3],
                    q, k[0], k[1]);
                mma_m16n8k16_bf16(
                    s_acc[8 * p + 4], s_acc[8 * p + 5], s_acc[8 * p + 6], s_acc[8 * p + 7],
                    q, k[2], k[3]);
            }
        }
    }
}

// Compute `o_acc[dc][32] += P_reg[4][4] * V[dc]` using `ldmatrix.m8n8.x4.trans`.
template <int DChunks, int HeadDim = 64 * DChunks>
__device__ __forceinline__ void flash_mma_pv(
        float (&o_acc)[4][32],
        const uint32_t (&p_reg)[4][4],
        const bf16 smem_v[][64 * 64]) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int dc = 0; dc < DChunks; ++dc) {
        const uint4 *v4 = reinterpret_cast<const uint4 *>(smem_v[dc]);
#pragma unroll 1
        for (int ks = 0; ks < 4; ++ks) {
            const int r_v = ks * 16 + (lane & 15);
#pragma unroll
            for (int dp = 0; dp < 4 && dc * 64 + dp * 16 < HeadDim; ++dp) {
                const int ch_v = dp * 2 + (lane >> 4);
                const int phys_v = (r_v << 3) | (ch_v ^ (r_v & 7));
                uint32_t v[4];
                ldmatrix_x4_trans(v, v4 + phys_v);
                mma_m16n8k16_bf16(
                    o_acc[dc][8 * dp + 0], o_acc[dc][8 * dp + 1],
                    o_acc[dc][8 * dp + 2], o_acc[dc][8 * dp + 3],
                    p_reg[ks], v[0], v[1]);
                if (dc * 64 + dp * 16 + 8 < HeadDim) {
                    mma_m16n8k16_bf16(
                        o_acc[dc][8 * dp + 4], o_acc[dc][8 * dp + 5],
                        o_acc[dc][8 * dp + 6], o_acc[dc][8 * dp + 7],
                        p_reg[ks], v[2], v[3]);
                }
            }
        }
    }
}

// Register-resident online softmax + O rescaling + P BF16 packing.
template <int DChunks>
__device__ __forceinline__ void flash_online_softmax_pack(
        float (&s_acc)[32],
        float (&o_acc)[4][32],
        float &m0, float &l0, float &m1, float &l1,
        uint32_t (&p_reg)[4][4]) {
    float mx0 = -CUDART_INF_F;
    float mx1 = -CUDART_INF_F;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        mx0 = fmaxf(mx0, fmaxf(s_acc[4 * g + 0], s_acc[4 * g + 1]));
        mx1 = fmaxf(mx1, fmaxf(s_acc[4 * g + 2], s_acc[4 * g + 3]));
    }
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 1));
    mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, 2));

    const float new_m0 = fmaxf(m0, mx0);
    const float new_m1 = fmaxf(m1, mx1);
    const float alpha0 = (m0 == -CUDART_INF_F || new_m0 == -CUDART_INF_F) ? 0.0f : exp2f(m0 - new_m0);
    const float alpha1 = (m1 == -CUDART_INF_F || new_m1 == -CUDART_INF_F) ? 0.0f : exp2f(m1 - new_m1);

    float sum0 = 0.0f;
    float sum1 = 0.0f;
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int g0 = 2 * ks;
        const int g1 = g0 + 1;
        const float p00 = (s_acc[4 * g0 + 0] == -CUDART_INF_F) ? 0.0f : exp2f(s_acc[4 * g0 + 0] - new_m0);
        const float p01 = (s_acc[4 * g0 + 1] == -CUDART_INF_F) ? 0.0f : exp2f(s_acc[4 * g0 + 1] - new_m0);
        const float p10 = (s_acc[4 * g0 + 2] == -CUDART_INF_F) ? 0.0f : exp2f(s_acc[4 * g0 + 2] - new_m1);
        const float p11 = (s_acc[4 * g0 + 3] == -CUDART_INF_F) ? 0.0f : exp2f(s_acc[4 * g0 + 3] - new_m1);
        const float p20 = (s_acc[4 * g1 + 0] == -CUDART_INF_F) ? 0.0f : exp2f(s_acc[4 * g1 + 0] - new_m0);
        const float p21 = (s_acc[4 * g1 + 1] == -CUDART_INF_F) ? 0.0f : exp2f(s_acc[4 * g1 + 1] - new_m0);
        const float p30 = (s_acc[4 * g1 + 2] == -CUDART_INF_F) ? 0.0f : exp2f(s_acc[4 * g1 + 2] - new_m1);
        const float p31 = (s_acc[4 * g1 + 3] == -CUDART_INF_F) ? 0.0f : exp2f(s_acc[4 * g1 + 3] - new_m1);

        sum0 += (p00 + p01) + (p20 + p21);
        sum1 += (p10 + p11) + (p30 + p31);

        p_reg[ks][0] = pack_bf16x2_rn(p00, p01);
        p_reg[ks][1] = pack_bf16x2_rn(p10, p11);
        p_reg[ks][2] = pack_bf16x2_rn(p20, p21);
        p_reg[ks][3] = pack_bf16x2_rn(p30, p31);
    }

    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
    sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
    sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);

#pragma unroll
    for (int dc = 0; dc < DChunks; ++dc) {
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            o_acc[dc][4 * g + 0] *= alpha0;
            o_acc[dc][4 * g + 1] *= alpha0;
            o_acc[dc][4 * g + 2] *= alpha1;
            o_acc[dc][4 * g + 3] *= alpha1;
        }
    }

    m0 = new_m0;
    l0 = l0 * alpha0 + sum0;
    m1 = new_m1;
    l1 = l1 * alpha1 + sum1;
}

}  // namespace qimeng_megakernel::ampere::attention
