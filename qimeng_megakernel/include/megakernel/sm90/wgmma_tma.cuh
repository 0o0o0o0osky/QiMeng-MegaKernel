#pragma once

#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../barrier.cuh"
#include "../tensor_view.cuh"

// ============================================================================
// wgmma_tma.cuh: Hopper WGMMA + 2D TMA GEMM core
// (1024B-aligned SWIZZLE_128B SMEM).
// ============================================================================

namespace qimeng_megakernel::hopper::gemm {

using qimeng_megakernel::hopper::bf16;
using qimeng_megakernel::hopper::tma_load_2d;
using qimeng_megakernel::hopper::TmaDescTable;

constexpr int WGMMA_M = 64;
constexpr int WGMMA_N64 = 64;
constexpr int WGMMA_N32 = 32;
constexpr int WGMMA_K = 16;
constexpr int WARPGROUP_THREADS = 128;

__device__ __forceinline__ uint64_t make_gmma_desc(
        const void *smem_ptr, uint32_t lbo_bytes, uint32_t sbo_bytes,
        uint64_t swizzle_mode = 1ULL) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    uint64_t desc = 0;
    desc |= static_cast<uint64_t>((addr & 0x3FFFFu) >> 4);
    desc |= static_cast<uint64_t>((lbo_bytes & 0x3FFFFu) >> 4) << 16;
    desc |= static_cast<uint64_t>((sbo_bytes & 0x3FFFFu) >> 4) << 32;
    desc |= (swizzle_mode & 0x3ULL) << 62;
    return desc;
}

__device__ __forceinline__ void wgmma_fence() {
    asm volatile("wgmma.fence.sync.aligned;" ::: "memory");
}

__device__ __forceinline__ void wgmma_commit_group() {
    asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void wgmma_wait_group() {
    asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory");
}

template <int ScaleD = 1, int TransA = 0, int TransB = 0>
__device__ __forceinline__ void wgmma_m64n128k16_bf16_ss(
        float (&d0)[32], float (&d1)[32], uint64_t desc_a, uint64_t desc_b) {
    static_assert(ScaleD == 0 || ScaleD == 1, "ScaleD must be literal 0 or 1");
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
        "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
        "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, "
        "%64, %65, %66, 1, 1, %67, %68;\n"
        : "+f"(d0[0]), "+f"(d0[1]), "+f"(d0[2]), "+f"(d0[3]),
          "+f"(d0[4]), "+f"(d0[5]), "+f"(d0[6]), "+f"(d0[7]),
          "+f"(d0[8]), "+f"(d0[9]), "+f"(d0[10]), "+f"(d0[11]),
          "+f"(d0[12]), "+f"(d0[13]), "+f"(d0[14]), "+f"(d0[15]),
          "+f"(d0[16]), "+f"(d0[17]), "+f"(d0[18]), "+f"(d0[19]),
          "+f"(d0[20]), "+f"(d0[21]), "+f"(d0[22]), "+f"(d0[23]),
          "+f"(d0[24]), "+f"(d0[25]), "+f"(d0[26]), "+f"(d0[27]),
          "+f"(d0[28]), "+f"(d0[29]), "+f"(d0[30]), "+f"(d0[31]),
          "+f"(d1[0]), "+f"(d1[1]), "+f"(d1[2]), "+f"(d1[3]),
          "+f"(d1[4]), "+f"(d1[5]), "+f"(d1[6]), "+f"(d1[7]),
          "+f"(d1[8]), "+f"(d1[9]), "+f"(d1[10]), "+f"(d1[11]),
          "+f"(d1[12]), "+f"(d1[13]), "+f"(d1[14]), "+f"(d1[15]),
          "+f"(d1[16]), "+f"(d1[17]), "+f"(d1[18]), "+f"(d1[19]),
          "+f"(d1[20]), "+f"(d1[21]), "+f"(d1[22]), "+f"(d1[23]),
          "+f"(d1[24]), "+f"(d1[25]), "+f"(d1[26]), "+f"(d1[27]),
          "+f"(d1[28]), "+f"(d1[29]), "+f"(d1[30]), "+f"(d1[31])
        : "l"(desc_a), "l"(desc_b),
          "n"(ScaleD), "n"(TransA), "n"(TransB));
}

template <int ScaleD = 1, int TransA = 0, int TransB = 0>
__device__ __forceinline__ void wgmma_m64n64k16_bf16_ss(
        float (&d)[32], uint64_t desc_a, uint64_t desc_b) {
    static_assert(ScaleD == 0 || ScaleD == 1, "ScaleD must be literal 0 or 1");
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "%32, %33, %34, 1, 1, %35, %36;\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "l"(desc_a), "l"(desc_b),
          "n"(ScaleD), "n"(TransA), "n"(TransB));
}

template <int ScaleD = 1, int TransA = 0, int TransB = 0>
__device__ __forceinline__ void wgmma_m64n32k16_bf16_ss(
        float (&d)[32], uint64_t desc_a, uint64_t desc_b) {
    static_assert(ScaleD == 0 || ScaleD == 1, "ScaleD must be literal 0 or 1");
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, "
        "%16, %17, %18, 1, 1, %19, %20;\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
        : "l"(desc_a), "l"(desc_b),
          "n"(ScaleD), "n"(TransA), "n"(TransB));
}

template <int ScaleD = 1, int TransB = 1>
__device__ __forceinline__ void wgmma_m64n64k16_bf16_rs(
        float (&d)[32], const uint32_t (&a)[4], uint64_t desc_b) {
    static_assert(ScaleD == 0 || ScaleD == 1, "ScaleD must be literal 0 or 1");
    asm volatile(
        "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 "
        "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
        "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, "
        "{%32,%33,%34,%35}, %36, %37, 1, 1, %38;\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
          "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]),
          "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]),
          "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]),
          "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]),
          "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]),
          "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "l"(desc_b), "n"(ScaleD), "n"(TransB));
}

__device__ __forceinline__ void issue_wgmma_m64n128_k64(
        float (&acc0)[32], float (&acc1)[32],
        const bf16 *smem_a, const bf16 *smem_b) {
    constexpr uint32_t kLbo = 16;
    constexpr uint32_t kSbo = 8 * 64 * sizeof(bf16);
    const uint64_t da0 = make_gmma_desc(smem_a + 0,  kLbo, kSbo, 1ULL);
    const uint64_t db0 = make_gmma_desc(smem_b + 0,  kLbo, kSbo, 1ULL);
    const uint64_t da1 = make_gmma_desc(smem_a + 16, kLbo, kSbo, 1ULL);
    const uint64_t db1 = make_gmma_desc(smem_b + 16, kLbo, kSbo, 1ULL);
    const uint64_t da2 = make_gmma_desc(smem_a + 32, kLbo, kSbo, 1ULL);
    const uint64_t db2 = make_gmma_desc(smem_b + 32, kLbo, kSbo, 1ULL);
    const uint64_t da3 = make_gmma_desc(smem_a + 48, kLbo, kSbo, 1ULL);
    const uint64_t db3 = make_gmma_desc(smem_b + 48, kLbo, kSbo, 1ULL);
    wgmma_fence();
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(acc0, acc1, da0, db0);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(acc0, acc1, da1, db1);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(acc0, acc1, da2, db2);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(acc0, acc1, da3, db3);
    wgmma_commit_group();
    wgmma_wait_group<0>();
}

__device__ __forceinline__ void issue_wgmma_m64n64_k64(
        float (&acc)[32], const bf16 *smem_a, const bf16 *smem_b) {
    constexpr uint32_t kLbo = 16;
    constexpr uint32_t kSbo = 8 * 64 * sizeof(bf16);
    const uint64_t da0 = make_gmma_desc(smem_a + 0,  kLbo, kSbo, 1ULL);
    const uint64_t db0 = make_gmma_desc(smem_b + 0,  kLbo, kSbo, 1ULL);
    const uint64_t da1 = make_gmma_desc(smem_a + 16, kLbo, kSbo, 1ULL);
    const uint64_t db1 = make_gmma_desc(smem_b + 16, kLbo, kSbo, 1ULL);
    const uint64_t da2 = make_gmma_desc(smem_a + 32, kLbo, kSbo, 1ULL);
    const uint64_t db2 = make_gmma_desc(smem_b + 32, kLbo, kSbo, 1ULL);
    const uint64_t da3 = make_gmma_desc(smem_a + 48, kLbo, kSbo, 1ULL);
    const uint64_t db3 = make_gmma_desc(smem_b + 48, kLbo, kSbo, 1ULL);
    wgmma_fence();
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc, da0, db0);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc, da1, db1);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc, da2, db2);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc, da3, db3);
    wgmma_commit_group();
    wgmma_wait_group<0>();
}

__device__ __forceinline__ void issue_wgmma_m64n128_dual_k64(
        float (&g0)[32], float (&g1)[32],
        float (&u0)[32], float (&u1)[32],
        const bf16 *smem_a, const bf16 *smem_b0, const bf16 *smem_b1) {
    constexpr uint32_t kLbo = 16;
    constexpr uint32_t kSbo = 8 * 64 * sizeof(bf16);
    const uint64_t da0  = make_gmma_desc(smem_a  + 0,  kLbo, kSbo, 1ULL);
    const uint64_t db00 = make_gmma_desc(smem_b0 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t db10 = make_gmma_desc(smem_b1 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t da1  = make_gmma_desc(smem_a  + 16, kLbo, kSbo, 1ULL);
    const uint64_t db01 = make_gmma_desc(smem_b0 + 16, kLbo, kSbo, 1ULL);
    const uint64_t db11 = make_gmma_desc(smem_b1 + 16, kLbo, kSbo, 1ULL);
    const uint64_t da2  = make_gmma_desc(smem_a  + 32, kLbo, kSbo, 1ULL);
    const uint64_t db02 = make_gmma_desc(smem_b0 + 32, kLbo, kSbo, 1ULL);
    const uint64_t db12 = make_gmma_desc(smem_b1 + 32, kLbo, kSbo, 1ULL);
    const uint64_t da3  = make_gmma_desc(smem_a  + 48, kLbo, kSbo, 1ULL);
    const uint64_t db03 = make_gmma_desc(smem_b0 + 48, kLbo, kSbo, 1ULL);
    const uint64_t db13 = make_gmma_desc(smem_b1 + 48, kLbo, kSbo, 1ULL);
    wgmma_fence();
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(g0, g1, da0, db00);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(u0, u1, da0, db10);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(g0, g1, da1, db01);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(u0, u1, da1, db11);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(g0, g1, da2, db02);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(u0, u1, da2, db12);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(g0, g1, da3, db03);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(u0, u1, da3, db13);
    wgmma_commit_group();
    wgmma_wait_group<0>();
}

__device__ __forceinline__ void issue_wgmma_m64n64_dual_k64(
        float (&acc0)[32], float (&acc1)[32],
        const bf16 *smem_a, const bf16 *smem_b0, const bf16 *smem_b1) {
    constexpr uint32_t kLbo = 16;
    constexpr uint32_t kSbo = 8 * 64 * sizeof(bf16);
    const uint64_t da0  = make_gmma_desc(smem_a  + 0,  kLbo, kSbo, 1ULL);
    const uint64_t db00 = make_gmma_desc(smem_b0 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t db10 = make_gmma_desc(smem_b1 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t da1  = make_gmma_desc(smem_a  + 16, kLbo, kSbo, 1ULL);
    const uint64_t db01 = make_gmma_desc(smem_b0 + 16, kLbo, kSbo, 1ULL);
    const uint64_t db11 = make_gmma_desc(smem_b1 + 16, kLbo, kSbo, 1ULL);
    const uint64_t da2  = make_gmma_desc(smem_a  + 32, kLbo, kSbo, 1ULL);
    const uint64_t db02 = make_gmma_desc(smem_b0 + 32, kLbo, kSbo, 1ULL);
    const uint64_t db12 = make_gmma_desc(smem_b1 + 32, kLbo, kSbo, 1ULL);
    const uint64_t da3  = make_gmma_desc(smem_a  + 48, kLbo, kSbo, 1ULL);
    const uint64_t db03 = make_gmma_desc(smem_b0 + 48, kLbo, kSbo, 1ULL);
    const uint64_t db13 = make_gmma_desc(smem_b1 + 48, kLbo, kSbo, 1ULL);
    wgmma_fence();
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc0, da0, db00);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc1, da0, db10);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc0, da1, db01);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc1, da1, db11);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc0, da2, db02);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc1, da2, db12);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc0, da3, db03);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc1, da3, db13);
    wgmma_commit_group();
    wgmma_wait_group<0>();
}

__device__ __forceinline__ void issue_wgmma_m64n32_k64(
        float (&acc)[32], const bf16 *smem_a, const bf16 *smem_b) {
    constexpr uint32_t kLbo = 16;
    constexpr uint32_t kSbo = 8 * 64 * sizeof(bf16);
    const uint64_t da0 = make_gmma_desc(smem_a + 0,  kLbo, kSbo, 1ULL);
    const uint64_t db0 = make_gmma_desc(smem_b + 0,  kLbo, kSbo, 1ULL);
    const uint64_t da1 = make_gmma_desc(smem_a + 16, kLbo, kSbo, 1ULL);
    const uint64_t db1 = make_gmma_desc(smem_b + 16, kLbo, kSbo, 1ULL);
    const uint64_t da2 = make_gmma_desc(smem_a + 32, kLbo, kSbo, 1ULL);
    const uint64_t db2 = make_gmma_desc(smem_b + 32, kLbo, kSbo, 1ULL);
    const uint64_t da3 = make_gmma_desc(smem_a + 48, kLbo, kSbo, 1ULL);
    const uint64_t db3 = make_gmma_desc(smem_b + 48, kLbo, kSbo, 1ULL);
    wgmma_fence();
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc, da0, db0);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc, da1, db1);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc, da2, db2);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc, da3, db3);
    wgmma_commit_group();
    wgmma_wait_group<0>();
}

__device__ __forceinline__ void issue_wgmma_m64n32_dual_k64(
        float (&acc0)[32], float (&acc1)[32],
        const bf16 *smem_a, const bf16 *smem_b0, const bf16 *smem_b1) {
    constexpr uint32_t kLbo = 16;
    constexpr uint32_t kSbo = 8 * 64 * sizeof(bf16);
    const uint64_t da0  = make_gmma_desc(smem_a  + 0,  kLbo, kSbo, 1ULL);
    const uint64_t db00 = make_gmma_desc(smem_b0 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t db10 = make_gmma_desc(smem_b1 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t da1  = make_gmma_desc(smem_a  + 16, kLbo, kSbo, 1ULL);
    const uint64_t db01 = make_gmma_desc(smem_b0 + 16, kLbo, kSbo, 1ULL);
    const uint64_t db11 = make_gmma_desc(smem_b1 + 16, kLbo, kSbo, 1ULL);
    const uint64_t da2  = make_gmma_desc(smem_a  + 32, kLbo, kSbo, 1ULL);
    const uint64_t db02 = make_gmma_desc(smem_b0 + 32, kLbo, kSbo, 1ULL);
    const uint64_t db12 = make_gmma_desc(smem_b1 + 32, kLbo, kSbo, 1ULL);
    const uint64_t da3  = make_gmma_desc(smem_a  + 48, kLbo, kSbo, 1ULL);
    const uint64_t db03 = make_gmma_desc(smem_b0 + 48, kLbo, kSbo, 1ULL);
    const uint64_t db13 = make_gmma_desc(smem_b1 + 48, kLbo, kSbo, 1ULL);
    wgmma_fence();
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc0, da0, db00);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc1, da0, db10);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc0, da1, db01);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc1, da1, db11);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc0, da2, db02);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc1, da2, db12);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc0, da3, db03);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc1, da3, db13);
    wgmma_commit_group();
    wgmma_wait_group<0>();
}

__device__ __forceinline__ void issue_wgmma_m64n128_k128(
        float (&acc0)[32], float (&acc1)[32],
        const bf16 *smem_a0, const bf16 *smem_b0,
        const bf16 *smem_a1, const bf16 *smem_b1) {
    constexpr uint32_t kLbo = 16;
    constexpr uint32_t kSbo = 8 * 64 * sizeof(bf16);
    const uint64_t da0 = make_gmma_desc(smem_a0 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t db0 = make_gmma_desc(smem_b0 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t da1 = make_gmma_desc(smem_a0 + 16, kLbo, kSbo, 1ULL);
    const uint64_t db1 = make_gmma_desc(smem_b0 + 16, kLbo, kSbo, 1ULL);
    const uint64_t da2 = make_gmma_desc(smem_a0 + 32, kLbo, kSbo, 1ULL);
    const uint64_t db2 = make_gmma_desc(smem_b0 + 32, kLbo, kSbo, 1ULL);
    const uint64_t da3 = make_gmma_desc(smem_a0 + 48, kLbo, kSbo, 1ULL);
    const uint64_t db3 = make_gmma_desc(smem_b0 + 48, kLbo, kSbo, 1ULL);
    const uint64_t da4 = make_gmma_desc(smem_a1 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t db4 = make_gmma_desc(smem_b1 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t da5 = make_gmma_desc(smem_a1 + 16, kLbo, kSbo, 1ULL);
    const uint64_t db5 = make_gmma_desc(smem_b1 + 16, kLbo, kSbo, 1ULL);
    const uint64_t da6 = make_gmma_desc(smem_a1 + 32, kLbo, kSbo, 1ULL);
    const uint64_t db6 = make_gmma_desc(smem_b1 + 32, kLbo, kSbo, 1ULL);
    const uint64_t da7 = make_gmma_desc(smem_a1 + 48, kLbo, kSbo, 1ULL);
    const uint64_t db7 = make_gmma_desc(smem_b1 + 48, kLbo, kSbo, 1ULL);
    wgmma_fence();
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(acc0, acc1, da0, db0);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(acc0, acc1, da1, db1);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(acc0, acc1, da2, db2);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(acc0, acc1, da3, db3);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(acc0, acc1, da4, db4);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(acc0, acc1, da5, db5);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(acc0, acc1, da6, db6);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(acc0, acc1, da7, db7);
    wgmma_commit_group();
    wgmma_wait_group<0>();
}

__device__ __forceinline__ void issue_wgmma_m64n64_k128(
        float (&acc)[32],
        const bf16 *smem_a0, const bf16 *smem_b0,
        const bf16 *smem_a1, const bf16 *smem_b1) {
    constexpr uint32_t kLbo = 16;
    constexpr uint32_t kSbo = 8 * 64 * sizeof(bf16);
    const uint64_t da0 = make_gmma_desc(smem_a0 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t db0 = make_gmma_desc(smem_b0 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t da1 = make_gmma_desc(smem_a0 + 16, kLbo, kSbo, 1ULL);
    const uint64_t db1 = make_gmma_desc(smem_b0 + 16, kLbo, kSbo, 1ULL);
    const uint64_t da2 = make_gmma_desc(smem_a0 + 32, kLbo, kSbo, 1ULL);
    const uint64_t db2 = make_gmma_desc(smem_b0 + 32, kLbo, kSbo, 1ULL);
    const uint64_t da3 = make_gmma_desc(smem_a0 + 48, kLbo, kSbo, 1ULL);
    const uint64_t db3 = make_gmma_desc(smem_b0 + 48, kLbo, kSbo, 1ULL);
    const uint64_t da4 = make_gmma_desc(smem_a1 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t db4 = make_gmma_desc(smem_b1 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t da5 = make_gmma_desc(smem_a1 + 16, kLbo, kSbo, 1ULL);
    const uint64_t db5 = make_gmma_desc(smem_b1 + 16, kLbo, kSbo, 1ULL);
    const uint64_t da6 = make_gmma_desc(smem_a1 + 32, kLbo, kSbo, 1ULL);
    const uint64_t db6 = make_gmma_desc(smem_b1 + 32, kLbo, kSbo, 1ULL);
    const uint64_t da7 = make_gmma_desc(smem_a1 + 48, kLbo, kSbo, 1ULL);
    const uint64_t db7 = make_gmma_desc(smem_b1 + 48, kLbo, kSbo, 1ULL);
    wgmma_fence();
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc, da0, db0);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc, da1, db1);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc, da2, db2);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc, da3, db3);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc, da4, db4);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc, da5, db5);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc, da6, db6);
    wgmma_m64n64k16_bf16_ss<1, 0, 0>(acc, da7, db7);
    wgmma_commit_group();
    wgmma_wait_group<0>();
}

__device__ __forceinline__ void issue_wgmma_m64n32_k128(
        float (&acc)[32],
        const bf16 *smem_a0, const bf16 *smem_b0,
        const bf16 *smem_a1, const bf16 *smem_b1) {
    constexpr uint32_t kLbo = 16;
    constexpr uint32_t kSbo = 8 * 64 * sizeof(bf16);
    const uint64_t da0 = make_gmma_desc(smem_a0 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t db0 = make_gmma_desc(smem_b0 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t da1 = make_gmma_desc(smem_a0 + 16, kLbo, kSbo, 1ULL);
    const uint64_t db1 = make_gmma_desc(smem_b0 + 16, kLbo, kSbo, 1ULL);
    const uint64_t da2 = make_gmma_desc(smem_a0 + 32, kLbo, kSbo, 1ULL);
    const uint64_t db2 = make_gmma_desc(smem_b0 + 32, kLbo, kSbo, 1ULL);
    const uint64_t da3 = make_gmma_desc(smem_a0 + 48, kLbo, kSbo, 1ULL);
    const uint64_t db3 = make_gmma_desc(smem_b0 + 48, kLbo, kSbo, 1ULL);
    const uint64_t da4 = make_gmma_desc(smem_a1 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t db4 = make_gmma_desc(smem_b1 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t da5 = make_gmma_desc(smem_a1 + 16, kLbo, kSbo, 1ULL);
    const uint64_t db5 = make_gmma_desc(smem_b1 + 16, kLbo, kSbo, 1ULL);
    const uint64_t da6 = make_gmma_desc(smem_a1 + 32, kLbo, kSbo, 1ULL);
    const uint64_t db6 = make_gmma_desc(smem_b1 + 32, kLbo, kSbo, 1ULL);
    const uint64_t da7 = make_gmma_desc(smem_a1 + 48, kLbo, kSbo, 1ULL);
    const uint64_t db7 = make_gmma_desc(smem_b1 + 48, kLbo, kSbo, 1ULL);
    wgmma_fence();
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc, da0, db0);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc, da1, db1);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc, da2, db2);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc, da3, db3);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc, da4, db4);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc, da5, db5);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc, da6, db6);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc, da7, db7);
    wgmma_commit_group();
    wgmma_wait_group<0>();
}

__device__ __forceinline__ void issue_wgmma_m64n128_dual_k128(
        float (&g0)[32], float (&g1)[32],
        float (&u0)[32], float (&u1)[32],
        const bf16 *smem_a0, const bf16 *smem_b00, const bf16 *smem_b10,
        const bf16 *smem_a1, const bf16 *smem_b01, const bf16 *smem_b11) {
    constexpr uint32_t kLbo = 16;
    constexpr uint32_t kSbo = 8 * 64 * sizeof(bf16);
    const uint64_t da0  = make_gmma_desc(smem_a0  + 0,  kLbo, kSbo, 1ULL);
    const uint64_t db00 = make_gmma_desc(smem_b00 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t db10 = make_gmma_desc(smem_b10 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t da1  = make_gmma_desc(smem_a0  + 16, kLbo, kSbo, 1ULL);
    const uint64_t db01 = make_gmma_desc(smem_b00 + 16, kLbo, kSbo, 1ULL);
    const uint64_t db11 = make_gmma_desc(smem_b10 + 16, kLbo, kSbo, 1ULL);
    const uint64_t da2  = make_gmma_desc(smem_a0  + 32, kLbo, kSbo, 1ULL);
    const uint64_t db02 = make_gmma_desc(smem_b00 + 32, kLbo, kSbo, 1ULL);
    const uint64_t db12 = make_gmma_desc(smem_b10 + 32, kLbo, kSbo, 1ULL);
    const uint64_t da3  = make_gmma_desc(smem_a0  + 48, kLbo, kSbo, 1ULL);
    const uint64_t db03 = make_gmma_desc(smem_b00 + 48, kLbo, kSbo, 1ULL);
    const uint64_t db13 = make_gmma_desc(smem_b10 + 48, kLbo, kSbo, 1ULL);
    const uint64_t da4  = make_gmma_desc(smem_a1  + 0,  kLbo, kSbo, 1ULL);
    const uint64_t db04 = make_gmma_desc(smem_b01 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t db14 = make_gmma_desc(smem_b11 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t da5  = make_gmma_desc(smem_a1  + 16, kLbo, kSbo, 1ULL);
    const uint64_t db05 = make_gmma_desc(smem_b01 + 16, kLbo, kSbo, 1ULL);
    const uint64_t db15 = make_gmma_desc(smem_b11 + 16, kLbo, kSbo, 1ULL);
    const uint64_t da6  = make_gmma_desc(smem_a1  + 32, kLbo, kSbo, 1ULL);
    const uint64_t db06 = make_gmma_desc(smem_b01 + 32, kLbo, kSbo, 1ULL);
    const uint64_t db16 = make_gmma_desc(smem_b11 + 32, kLbo, kSbo, 1ULL);
    const uint64_t da7  = make_gmma_desc(smem_a1  + 48, kLbo, kSbo, 1ULL);
    const uint64_t db07 = make_gmma_desc(smem_b01 + 48, kLbo, kSbo, 1ULL);
    const uint64_t db17 = make_gmma_desc(smem_b11 + 48, kLbo, kSbo, 1ULL);
    wgmma_fence();
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(g0, g1, da0, db00);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(u0, u1, da0, db10);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(g0, g1, da1, db01);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(u0, u1, da1, db11);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(g0, g1, da2, db02);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(u0, u1, da2, db12);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(g0, g1, da3, db03);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(u0, u1, da3, db13);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(g0, g1, da4, db04);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(u0, u1, da4, db14);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(g0, g1, da5, db05);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(u0, u1, da5, db15);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(g0, g1, da6, db06);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(u0, u1, da6, db16);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(g0, g1, da7, db07);
    wgmma_m64n128k16_bf16_ss<1, 0, 0>(u0, u1, da7, db17);
    wgmma_commit_group();
    wgmma_wait_group<0>();
}

__device__ __forceinline__ void issue_wgmma_m64n32_dual_k128(
        float (&acc0)[32], float (&acc1)[32],
        const bf16 *smem_a0, const bf16 *smem_b00, const bf16 *smem_b10,
        const bf16 *smem_a1, const bf16 *smem_b01, const bf16 *smem_b11) {
    constexpr uint32_t kLbo = 16;
    constexpr uint32_t kSbo = 8 * 64 * sizeof(bf16);
    const uint64_t da0  = make_gmma_desc(smem_a0  + 0,  kLbo, kSbo, 1ULL);
    const uint64_t db00 = make_gmma_desc(smem_b00 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t db10 = make_gmma_desc(smem_b10 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t da1  = make_gmma_desc(smem_a0  + 16, kLbo, kSbo, 1ULL);
    const uint64_t db01 = make_gmma_desc(smem_b00 + 16, kLbo, kSbo, 1ULL);
    const uint64_t db11 = make_gmma_desc(smem_b10 + 16, kLbo, kSbo, 1ULL);
    const uint64_t da2  = make_gmma_desc(smem_a0  + 32, kLbo, kSbo, 1ULL);
    const uint64_t db02 = make_gmma_desc(smem_b00 + 32, kLbo, kSbo, 1ULL);
    const uint64_t db12 = make_gmma_desc(smem_b10 + 32, kLbo, kSbo, 1ULL);
    const uint64_t da3  = make_gmma_desc(smem_a0  + 48, kLbo, kSbo, 1ULL);
    const uint64_t db03 = make_gmma_desc(smem_b00 + 48, kLbo, kSbo, 1ULL);
    const uint64_t db13 = make_gmma_desc(smem_b10 + 48, kLbo, kSbo, 1ULL);
    const uint64_t da4  = make_gmma_desc(smem_a1  + 0,  kLbo, kSbo, 1ULL);
    const uint64_t db04 = make_gmma_desc(smem_b01 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t db14 = make_gmma_desc(smem_b11 + 0,  kLbo, kSbo, 1ULL);
    const uint64_t da5  = make_gmma_desc(smem_a1  + 16, kLbo, kSbo, 1ULL);
    const uint64_t db05 = make_gmma_desc(smem_b01 + 16, kLbo, kSbo, 1ULL);
    const uint64_t db15 = make_gmma_desc(smem_b11 + 16, kLbo, kSbo, 1ULL);
    const uint64_t da6  = make_gmma_desc(smem_a1  + 32, kLbo, kSbo, 1ULL);
    const uint64_t db06 = make_gmma_desc(smem_b01 + 32, kLbo, kSbo, 1ULL);
    const uint64_t db16 = make_gmma_desc(smem_b11 + 32, kLbo, kSbo, 1ULL);
    const uint64_t da7  = make_gmma_desc(smem_a1  + 48, kLbo, kSbo, 1ULL);
    const uint64_t db07 = make_gmma_desc(smem_b01 + 48, kLbo, kSbo, 1ULL);
    const uint64_t db17 = make_gmma_desc(smem_b11 + 48, kLbo, kSbo, 1ULL);
    wgmma_fence();
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc0, da0, db00);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc1, da0, db10);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc0, da1, db01);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc1, da1, db11);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc0, da2, db02);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc1, da2, db12);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc0, da3, db03);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc1, da3, db13);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc0, da4, db04);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc1, da4, db14);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc0, da5, db05);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc1, da5, db15);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc0, da6, db06);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc1, da6, db16);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc0, da7, db07);
    wgmma_m64n32k16_bf16_ss<1, 0, 0>(acc1, da7, db17);
    wgmma_commit_group();
    wgmma_wait_group<0>();
}

template <int Stages = 4, int TileK = 64>
struct alignas(1024) WgmmaUnifiedScratch {
    static_assert(Stages >= 2 && Stages <= 4, "Stages must be in [2, 4]");
    static_assert(TileK == 64, "128B swizzle WGMMA core expects TileK == 64 bf16");

    static constexpr int kTileK = TileK;
    static constexpr uint32_t kTile64Bytes = 64 * TileK * sizeof(bf16);
    static constexpr uint32_t kTile32Bytes = 32 * TileK * sizeof(bf16);

    alignas(1024) bf16 smem_a[Stages][2][64 * TileK];
    alignas(1024) bf16 smem_b[Stages][2][64 * TileK];
    alignas(128) float s_scale[128];
    alignas(128) float s_mu[128];
    alignas(128) float s_vec0[128];
    alignas(128) float s_vec1[128];
    megakernel::MbarrierArray<Stages> full_bar;
};

template <int Stages = 4>
__device__ __forceinline__ void wgmma_tma_gemm_unified(
        WgmmaUnifiedScratch<Stages, 64> &s,
        const CUtensorMap *desc_a,
        const CUtensorMap *desc_b,
        int a_row, int b_row, int k_begin, int k_end,
        int tile_mode,
        float (&acc0)[32], float (&acc1)[32]) {
    using Scratch = WgmmaUnifiedScratch<Stages, 64>;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }

    const int k_iters = (k_end - k_begin + 63) / 64;
    if (k_iters <= 0) return;

    const bool two_m = (tile_mode == 0 || tile_mode == 1);
    const bool two_n = (tile_mode == 0 || tile_mode == 2);
    const bool is_n32 = (tile_mode == 4);
    const bool is_pair = (tile_mode == 5);
    const bool split_k_2wg = (!two_m && !two_n && !is_pair && k_iters >= 2 && (k_iters & 1) == 0);
    const bool reduce_wg1 = split_k_2wg || is_pair;
    const uint32_t tx_bytes = is_pair
        ? (4u * Scratch::kTile64Bytes)
        : (split_k_2wg
               ? (2u * Scratch::kTile64Bytes +
                  2u * (is_n32 ? Scratch::kTile32Bytes : Scratch::kTile64Bytes))
               : ((two_m ? 2u : 1u) * Scratch::kTile64Bytes +
                  (is_n32 ? Scratch::kTile32Bytes : (two_n ? 2u : 1u) * Scratch::kTile64Bytes)));

    s.full_bar.init(1);

    auto load_stage_raw = [&](int st, int k_coord, uint64_t *mbar) {
        tma_load_2d(s.smem_a[st][0], desc_a, mbar, k_coord, a_row);
        if (is_pair) {
            tma_load_2d(s.smem_a[st][1], desc_a, mbar, k_coord, a_row + 64);
            tma_load_2d(s.smem_b[st][0], desc_b, mbar, k_coord, b_row);
            tma_load_2d(s.smem_b[st][1], desc_b, mbar, k_coord, b_row + 1024);
        } else if (split_k_2wg) {
            tma_load_2d(s.smem_a[st][1], desc_a, mbar, k_coord + 64, a_row);
            tma_load_2d(s.smem_b[st][0], desc_b, mbar, k_coord, b_row);
            tma_load_2d(s.smem_b[st][1], desc_b, mbar, k_coord + 64, b_row);
        } else {
            if (two_m) {
                tma_load_2d(s.smem_a[st][1], desc_a, mbar, k_coord, a_row + 64);
            }
            tma_load_2d(s.smem_b[st][0], desc_b, mbar, k_coord, b_row);
            if (two_n) {
                tma_load_2d(s.smem_b[st][1], desc_b, mbar, k_coord, b_row + 64);
            }
        }
    };

    const int loop_iters = split_k_2wg ? (k_iters >> 1) : k_iters;
    const int k_step = split_k_2wg ? 128 : 64;
    const int wg_id = threadIdx.x >> 7;

    if (Stages == 4 && loop_iters >= 2 && (loop_iters & 1) == 0) {
        const int super_iters = loop_iters >> 1;
        auto load_super = [&](int sb, int k_coord) {
            uint64_t *mbar = s.full_bar.ptr(sb);
            s.full_bar.expect_tx(sb, 2u * tx_bytes);
            load_stage_raw(2 * sb, k_coord, mbar);
            load_stage_raw(2 * sb + 1, k_coord + k_step, mbar);
        };
        if (threadIdx.x == 0) {
            load_super(0, k_begin);
        }
        for (int iter = 0; iter < super_iters; ++iter) {
            const int sb = iter & 1;
            const int phase = (iter >> 1) & 1;
            if (iter + 1 < super_iters && threadIdx.x == 0) {
                load_super(sb ^ 1, k_begin + (iter + 1) * (2 * k_step));
            }
            s.full_bar.wait(sb, phase);
            const int st0 = 2 * sb;
            const int st1 = st0 + 1;
            if (tile_mode == 0) {
                issue_wgmma_m64n128_k128(
                    acc0, acc1,
                    s.smem_a[st0][wg_id], s.smem_b[st0][0],
                    s.smem_a[st1][wg_id], s.smem_b[st1][0]);
            } else if (tile_mode == 1) {
                issue_wgmma_m64n64_k128(
                    acc0,
                    s.smem_a[st0][wg_id], s.smem_b[st0][0],
                    s.smem_a[st1][wg_id], s.smem_b[st1][0]);
            } else if (tile_mode == 2) {
                issue_wgmma_m64n64_k128(
                    acc0,
                    s.smem_a[st0][0], s.smem_b[st0][wg_id],
                    s.smem_a[st1][0], s.smem_b[st1][wg_id]);
            } else if (tile_mode == 3 || tile_mode == 5) {
                issue_wgmma_m64n64_k128(
                    acc0,
                    s.smem_a[st0][wg_id], s.smem_b[st0][wg_id],
                    s.smem_a[st1][wg_id], s.smem_b[st1][wg_id]);
            } else {
                issue_wgmma_m64n32_k128(
                    acc0,
                    s.smem_a[st0][wg_id], s.smem_b[st0][wg_id],
                    s.smem_a[st1][wg_id], s.smem_b[st1][wg_id]);
            }
            __syncthreads();
        }
    } else {
        auto load_stage = [&](int st, int k_coord) {
            s.full_bar.expect_tx(st, tx_bytes);
            load_stage_raw(st, k_coord, s.full_bar.ptr(st));
        };
        const int preload = loop_iters < (Stages - 1) ? loop_iters : (Stages - 1);
        if (threadIdx.x == 0) {
            for (int p = 0; p < preload; ++p) {
                load_stage(p, k_begin + p * k_step);
            }
        }
        for (int iter = 0; iter < loop_iters; ++iter) {
            const int st = iter % Stages;
            const int phase = (iter / Stages) & 1;

            const int next_iter = iter + preload;
            if (next_iter < loop_iters && threadIdx.x == 0) {
                load_stage(next_iter % Stages, k_begin + next_iter * k_step);
            }

            s.full_bar.wait(st, phase);

            if (tile_mode == 0) {
                issue_wgmma_m64n128_k64(acc0, acc1, s.smem_a[st][wg_id], s.smem_b[st][0]);
            } else if (tile_mode == 1) {
                issue_wgmma_m64n64_k64(acc0, s.smem_a[st][wg_id], s.smem_b[st][0]);
            } else if (tile_mode == 2) {
                issue_wgmma_m64n64_k64(acc0, s.smem_a[st][0], s.smem_b[st][wg_id]);
            } else if (tile_mode == 3 || tile_mode == 5) {
                if (reduce_wg1) {
                    issue_wgmma_m64n64_k64(acc0, s.smem_a[st][wg_id], s.smem_b[st][wg_id]);
                } else if (wg_id == 0) {
                    issue_wgmma_m64n64_k64(acc0, s.smem_a[st][0], s.smem_b[st][0]);
                }
            } else {
                if (split_k_2wg) {
                    issue_wgmma_m64n32_k64(acc0, s.smem_a[st][wg_id], s.smem_b[st][wg_id]);
                } else if (wg_id == 0) {
                    issue_wgmma_m64n32_k64(acc0, s.smem_a[st][0], s.smem_b[st][0]);
                }
            }
            __syncthreads();
        }
    }

    if (reduce_wg1) {
        float *red = reinterpret_cast<float *>(s.smem_a[0][0]);
        const int tid_wg = threadIdx.x & 127;
        if (wg_id == 1) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                red[i * 128 + tid_wg] = acc0[i];
            }
            if (!is_n32) {
#pragma unroll
                for (int i = 16; i < 32; ++i) {
                    red[i * 128 + tid_wg] = acc0[i];
                }
            }
        }
        __syncthreads();
        if (wg_id == 0) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                acc0[i] += red[i * 128 + tid_wg];
            }
            if (!is_n32) {
#pragma unroll
                for (int i = 16; i < 32; ++i) {
                    acc0[i] += red[i * 128 + tid_wg];
                }
            }
        }
    }

    s.full_bar.inval_after_sync();
}

template <int Stages = 4, int TileK = 64>
struct alignas(1024) WgmmaDual128Scratch {
    static_assert(Stages >= 2 && Stages <= 4, "Stages must be in [2, 4]");
    static_assert(TileK == 64, "128B swizzle WGMMA core expects TileK == 64 bf16");

    static constexpr int kTileK = TileK;
    static constexpr uint32_t kTile64Bytes = 64 * TileK * sizeof(bf16);
    static constexpr uint32_t kTile32Bytes = 32 * TileK * sizeof(bf16);

    alignas(1024) bf16 smem_a[Stages][2][64 * TileK];
    alignas(1024) bf16 smem_b0[Stages][2][64 * TileK];
    alignas(1024) bf16 smem_b1[Stages][2][64 * TileK];
    alignas(128) float s_scale[128];
    megakernel::MbarrierArray<Stages> full_bar;
};

template <int Stages = 4>
__device__ __forceinline__ void wgmma_tma_dual_b_unified(
        WgmmaDual128Scratch<Stages, 64> &s,
        const CUtensorMap *desc_a,
        const CUtensorMap *desc_b0,
        const CUtensorMap *desc_b1,
        int a_row, int b_row, int k_begin, int k_end,
        int dual_mode,
        float (&g0)[32], float (&g1)[32],
        float (&u0)[32], float (&u1)[32]) {
    using Scratch = WgmmaDual128Scratch<Stages, 64>;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        g0[i] = 0.0f;
        g1[i] = 0.0f;
        u0[i] = 0.0f;
        u1[i] = 0.0f;
    }

    const int k_iters = (k_end - k_begin + 63) / 64;
    if (k_iters <= 0) return;

    const bool is_2wg_n128 = (dual_mode == 0);
    const bool split_k_2wg = (!is_2wg_n128 && k_iters >= 2 && (k_iters & 1) == 0);
    const uint32_t tx_bytes = is_2wg_n128
        ? (6u * Scratch::kTile64Bytes)
        : (split_k_2wg
               ? (2u * Scratch::kTile64Bytes + 4u * Scratch::kTile32Bytes)
               : (Scratch::kTile64Bytes + 2u * Scratch::kTile32Bytes));

    s.full_bar.init(1);

    auto load_stage_raw = [&](int st, int k_coord, uint64_t *mbar) {
        tma_load_2d(s.smem_a[st][0], desc_a, mbar, k_coord, a_row);
        tma_load_2d(s.smem_b0[st][0], desc_b0, mbar, k_coord, b_row);
        tma_load_2d(s.smem_b1[st][0], desc_b1, mbar, k_coord, b_row);
        if (is_2wg_n128) {
            tma_load_2d(s.smem_a[st][1], desc_a, mbar, k_coord, a_row + 64);
            tma_load_2d(s.smem_b0[st][1], desc_b0, mbar, k_coord, b_row + 64);
            tma_load_2d(s.smem_b1[st][1], desc_b1, mbar, k_coord, b_row + 64);
        } else if (split_k_2wg) {
            tma_load_2d(s.smem_a[st][1], desc_a, mbar, k_coord + 64, a_row);
            tma_load_2d(s.smem_b0[st][1], desc_b0, mbar, k_coord + 64, b_row);
            tma_load_2d(s.smem_b1[st][1], desc_b1, mbar, k_coord + 64, b_row);
        }
    };

    const int loop_iters = split_k_2wg ? (k_iters >> 1) : k_iters;
    const int k_step = split_k_2wg ? 128 : 64;
    const int wg_id = threadIdx.x >> 7;

    if (Stages == 4 && loop_iters >= 2 && (loop_iters & 1) == 0) {
        const int super_iters = loop_iters >> 1;
        auto load_super = [&](int sb, int k_coord) {
            uint64_t *mbar = s.full_bar.ptr(sb);
            s.full_bar.expect_tx(sb, 2u * tx_bytes);
            load_stage_raw(2 * sb, k_coord, mbar);
            load_stage_raw(2 * sb + 1, k_coord + k_step, mbar);
        };
        if (threadIdx.x == 0) {
            load_super(0, k_begin);
        }
        for (int iter = 0; iter < super_iters; ++iter) {
            const int sb = iter & 1;
            const int phase = (iter >> 1) & 1;
            if (iter + 1 < super_iters && threadIdx.x == 0) {
                load_super(sb ^ 1, k_begin + (iter + 1) * (2 * k_step));
            }
            s.full_bar.wait(sb, phase);
            const int st0 = 2 * sb;
            const int st1 = st0 + 1;
            if (is_2wg_n128) {
                issue_wgmma_m64n128_dual_k128(
                    g0, g1, u0, u1,
                    s.smem_a[st0][wg_id], s.smem_b0[st0][0], s.smem_b1[st0][0],
                    s.smem_a[st1][wg_id], s.smem_b0[st1][0], s.smem_b1[st1][0]);
            } else {
                issue_wgmma_m64n32_dual_k128(
                    g0, u0,
                    s.smem_a[st0][wg_id], s.smem_b0[st0][wg_id], s.smem_b1[st0][wg_id],
                    s.smem_a[st1][wg_id], s.smem_b0[st1][wg_id], s.smem_b1[st1][wg_id]);
            }
            __syncthreads();
        }
    } else {
        auto load_stage = [&](int st, int k_coord) {
            s.full_bar.expect_tx(st, tx_bytes);
            load_stage_raw(st, k_coord, s.full_bar.ptr(st));
        };
        const int preload = loop_iters < (Stages - 1) ? loop_iters : (Stages - 1);
        if (threadIdx.x == 0) {
            for (int p = 0; p < preload; ++p) {
                load_stage(p, k_begin + p * k_step);
            }
        }
        for (int iter = 0; iter < loop_iters; ++iter) {
            const int st = iter % Stages;
            const int phase = (iter / Stages) & 1;

            const int next_iter = iter + preload;
            if (next_iter < loop_iters && threadIdx.x == 0) {
                load_stage(next_iter % Stages, k_begin + next_iter * k_step);
            }

            s.full_bar.wait(st, phase);

            if (is_2wg_n128) {
                issue_wgmma_m64n128_dual_k64(g0, g1, u0, u1, s.smem_a[st][wg_id],
                                             s.smem_b0[st][0], s.smem_b1[st][0]);
            } else if (split_k_2wg) {
                issue_wgmma_m64n32_dual_k64(g0, u0, s.smem_a[st][wg_id],
                                            s.smem_b0[st][wg_id], s.smem_b1[st][wg_id]);
            } else if (wg_id == 0) {
                issue_wgmma_m64n32_dual_k64(g0, u0, s.smem_a[st][0],
                                            s.smem_b0[st][0], s.smem_b1[st][0]);
            }
            __syncthreads();
        }
    }

    if (split_k_2wg) {
        float *red = reinterpret_cast<float *>(s.smem_a[0][0]);
        const int tid_wg = threadIdx.x & 127;
        if (wg_id == 1) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                red[i * 128 + tid_wg] = g0[i];
                red[(16 + i) * 128 + tid_wg] = u0[i];
            }
        }
        __syncthreads();
        if (wg_id == 0) {
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                g0[i] += red[i * 128 + tid_wg];
                u0[i] += red[(16 + i) * 128 + tid_wg];
            }
        }
    }

    s.full_bar.inval_after_sync();
}

}  // namespace qimeng_megakernel::hopper::gemm
