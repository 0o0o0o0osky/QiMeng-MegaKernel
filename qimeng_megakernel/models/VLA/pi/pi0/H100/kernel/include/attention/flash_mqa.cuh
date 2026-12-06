#pragma once

#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include "../barrier.cuh"
#include "../gemm/wgmma_tma.cuh"
#include "../tensor_view.cuh"

// ============================================================================
// flash_mqa.cuh: WGMMA FlashAttention core.
//
// Two warpgroups (256 threads) share double-buffered K/V tiles (`Bc = 64`):
//   - QK^T: `wgmma.mma_async.m64n64k16` SS mode (128B swizzle)
//   - Online Softmax: register-resident warp shuffles (0 SMEM, 0 syncthreads!)
//   - PV:   `wgmma.mma_async.m64n64k16` RS mode with `TransB = 1` (0 SMEM P!)
//
// Supports all 3 Pi0 attention regimes in one core:
//   - SigLIP MHA (`D_chunks = 2`, 72 valid / 80 stride, direct output)
//   - Gemma MQA  (`D_chunks = 4`, D = 256, 2 q-tiles of 64 per CTA, split-KV)
//   - AE MQA     (`D_chunks = 4`, D = 256, 2 Q-heads packed per CTA, state mask)
// ============================================================================

namespace qimeng_megakernel::hopper::attention {

using qimeng_megakernel::hopper::bf16;
using qimeng_megakernel::hopper::tma_load_2d;
using qimeng_megakernel::hopper::gemm::make_gmma_desc;
using qimeng_megakernel::hopper::gemm::wgmma_commit_group;
using qimeng_megakernel::hopper::gemm::wgmma_fence;
using qimeng_megakernel::hopper::gemm::wgmma_m64n64k16_bf16_rs;
using qimeng_megakernel::hopper::gemm::wgmma_m64n64k16_bf16_ss;
using qimeng_megakernel::hopper::gemm::wgmma_wait_group;

constexpr float kLog2E = 1.44269504088896340736f;

struct alignas(1024) FlashAttnScratch {
    static constexpr int kMaxDChunks = 4;  // up to D = 256
    static constexpr uint32_t kChunkBytes = 64 * 64 * sizeof(bf16);  // 8192 B

    alignas(1024) bf16 smem_q[2][kMaxDChunks][64 * 64];  // 64 KiB
    alignas(1024) bf16 smem_k[2][kMaxDChunks][64 * 64];  // 64 KiB
    alignas(1024) bf16 smem_v[2][kMaxDChunks][64 * 64];  // 64 KiB
    megakernel::MbarrierArray<3> bar;  // [0..1]: KV stages, [2]: Q
};

__device__ __forceinline__ uint32_t pack_bf16x2_rn(float lo_f, float hi_f) {
    const uint16_t lo = __bfloat16_as_ushort(__float2bfloat16_rn(lo_f));
    const uint16_t hi = __bfloat16_as_ushort(__float2bfloat16_rn(hi_f));
    return uint32_t(lo) | (uint32_t(hi) << 16);
}

// Manual 256-thread load of `[64, 72]` bf16 (stride `row_stride`) into two
// SWIZZLE_128B `[64, 64]` SMEM chunks, zeroing cols `[72, 128)`.
__device__ __forceinline__ void load_siglip_tile_swizzle128(
        bf16 *chunk0, bf16 *chunk1,
        const bf16 *gmem_base, int row_stride, int col_offset) {
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    uint4 *c0 = reinterpret_cast<uint4 *>(chunk0);
    uint4 *c1 = reinterpret_cast<uint4 *>(chunk1);
    // 64 rows * 8 uint4 chunks = 512 uint4 per tile (2 per thread for 256 threads).
#pragma unroll
    for (int idx = threadIdx.x; idx < 64 * 8; idx += 256) {
        const int r = idx >> 3;
        const int ch = idx & 7;
        const int phys = (r << 3) | (ch ^ (r & 7));
        const bf16 *src_row = gmem_base + size_t(r) * row_stride + col_offset;
        c0[phys] = *reinterpret_cast<const uint4 *>(src_row + (ch << 3));
        if (ch == 0) {
            c1[phys] = *reinterpret_cast<const uint4 *>(src_row + 64);
        } else {
            c1[phys] = zero4;
        }
    }
}

// Compute `s_acc[32] = Q[wg] * K[stage]^T` over `DChunks` chunks of 64 BF16.
// Precomputes all descriptors BEFORE `wgmma_fence()` for 0 C7519/C7520 warnings.
template <int DChunks>
__device__ __forceinline__ void flash_wgmma_qk(
        float (&s_acc)[32],
        const bf16 (&smem_q)[4][64 * 64],
        const bf16 (&smem_k)[4][64 * 64]) {
    constexpr uint32_t kLbo = 16;
    constexpr uint32_t kSbo = 8 * 64 * sizeof(bf16);
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        s_acc[i] = 0.0f;
    }

    uint64_t da[DChunks][4];
    uint64_t db[DChunks][4];
#pragma unroll
    for (int dc = 0; dc < DChunks; ++dc) {
        da[dc][0] = make_gmma_desc(smem_q[dc] + 0,  kLbo, kSbo, 1ULL);
        db[dc][0] = make_gmma_desc(smem_k[dc] + 0,  kLbo, kSbo, 1ULL);
        da[dc][1] = make_gmma_desc(smem_q[dc] + 16, kLbo, kSbo, 1ULL);
        db[dc][1] = make_gmma_desc(smem_k[dc] + 16, kLbo, kSbo, 1ULL);
        da[dc][2] = make_gmma_desc(smem_q[dc] + 32, kLbo, kSbo, 1ULL);
        db[dc][2] = make_gmma_desc(smem_k[dc] + 32, kLbo, kSbo, 1ULL);
        da[dc][3] = make_gmma_desc(smem_q[dc] + 48, kLbo, kSbo, 1ULL);
        db[dc][3] = make_gmma_desc(smem_k[dc] + 48, kLbo, kSbo, 1ULL);
    }
    wgmma_fence();
#pragma unroll
    for (int dc = 0; dc < DChunks; ++dc) {
        wgmma_m64n64k16_bf16_ss<1, 0, 0>(s_acc, da[dc][0], db[dc][0]);
        wgmma_m64n64k16_bf16_ss<1, 0, 0>(s_acc, da[dc][1], db[dc][1]);
        wgmma_m64n64k16_bf16_ss<1, 0, 0>(s_acc, da[dc][2], db[dc][2]);
        wgmma_m64n64k16_bf16_ss<1, 0, 0>(s_acc, da[dc][3], db[dc][3]);
    }
    wgmma_commit_group();
    wgmma_wait_group<0>();
}

__device__ __forceinline__ void wgmma_fence_acc32(float (&d)[32]) {
    asm volatile(""
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]));
}

// Compute `o_acc[dc][32] += P_reg[4][4] * V[stage][dc]` (RS mode, TransB = 1).
// Precomputes all V descriptors and fences all `o_acc` operands BEFORE
// `wgmma_fence()` so nvcc cannot sink `o_acc *= alpha` across the fence (0 C7519/C7520).
template <int DChunks>
__device__ __forceinline__ void flash_wgmma_pv(
        float (&o_acc)[4][32],
        const uint32_t (&p_reg)[4][4],
        const bf16 (&smem_v)[4][64 * 64]) {
    constexpr uint32_t kLbo = 16;
    constexpr uint32_t kSbo = 8 * 64 * sizeof(bf16);
    uint64_t dv[DChunks][4];
#pragma unroll
    for (int dc = 0; dc < DChunks; ++dc) {
        dv[dc][0] = make_gmma_desc(smem_v[dc] + 0 * 16 * 64, kLbo, kSbo, 1ULL);
        dv[dc][1] = make_gmma_desc(smem_v[dc] + 1 * 16 * 64, kLbo, kSbo, 1ULL);
        dv[dc][2] = make_gmma_desc(smem_v[dc] + 2 * 16 * 64, kLbo, kSbo, 1ULL);
        dv[dc][3] = make_gmma_desc(smem_v[dc] + 3 * 16 * 64, kLbo, kSbo, 1ULL);
        wgmma_fence_acc32(o_acc[dc]);
    }
    wgmma_fence();
#pragma unroll
    for (int dc = 0; dc < DChunks; ++dc) {
        wgmma_m64n64k16_bf16_rs<1, 1>(o_acc[dc], p_reg[0], dv[dc][0]);
        wgmma_m64n64k16_bf16_rs<1, 1>(o_acc[dc], p_reg[1], dv[dc][1]);
        wgmma_m64n64k16_bf16_rs<1, 1>(o_acc[dc], p_reg[2], dv[dc][2]);
        wgmma_m64n64k16_bf16_rs<1, 1>(o_acc[dc], p_reg[3], dv[dc][3]);
    }
    wgmma_commit_group();
    wgmma_wait_group<0>();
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

}  // namespace qimeng_megakernel::hopper::attention
