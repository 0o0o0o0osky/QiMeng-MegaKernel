#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

// Native SM80 Ampere TensorView, device-memory 2D descriptor table, and
// 128B-swizzled cp.async.cg tile loaders.
namespace qimeng_megakernel::ampere {

using bf16 = __nv_bfloat16;

template <typename T, int B = 1, int D = 1, int R = 1, int C = 1>
struct TensorView {
    T *raw_ptr = nullptr;
    int shape[4] = {B > 0 ? B : 0, D > 0 ? D : 0, R > 0 ? R : 0, C > 0 ? C : 0};
    size_t strides[4] = {0, 0, 0, 1};

    __host__ __device__ __forceinline__ int batch() const { return B > 0 ? B : shape[0]; }
    __host__ __device__ __forceinline__ int depth() const { return D > 0 ? D : shape[1]; }
    __host__ __device__ __forceinline__ int rows() const { return R > 0 ? R : shape[2]; }
    __host__ __device__ __forceinline__ int cols() const { return C > 0 ? C : shape[3]; }

    __host__ __device__ __forceinline__ size_t offset(int b, int d, int r, int c) const {
        return size_t(b) * strides[0] + size_t(d) * strides[1] +
               size_t(r) * strides[2] + size_t(c);
    }

    __host__ __device__ __forceinline__ T *ptr(int b, int d, int r, int c) const {
        return raw_ptr + offset(b, d, r, c);
    }

    __host__ static inline TensorView make(T *data, int b, int d, int r, int c) {
        TensorView v;
        v.raw_ptr = data;
        v.shape[0] = b;
        v.shape[1] = d;
        v.shape[2] = r;
        v.shape[3] = c;
        v.strides[3] = 1;
        v.strides[2] = size_t(c);
        v.strides[1] = size_t(r) * size_t(c);
        v.strides[0] = size_t(d) * size_t(r) * size_t(c);
        return v;
    }
};

struct alignas(16) TensorDesc2D {
    const bf16 *ptr = nullptr;
    int rows = 0;
    int cols = 0;
    int box_rows = 64;
    int register_packed = 0;
    int tile_packed = 0;
};

struct TensorDescTable {
    const TensorDesc2D *descs = nullptr;
    int num_descs = 0;

    __device__ __forceinline__ const TensorDesc2D *get(int idx) const {
        if (unsigned(idx) >= unsigned(num_descs)) {
            asm volatile("trap;");
        }
        return descs + idx;
    }
};

__device__ __forceinline__ void cp_async_cg_16(void *smem_dst, const void *gmem_src) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                 :: "r"(smem_addr), "l"(gmem_src) : "memory");
}

__device__ __forceinline__ void cp_async_commit_group() {
    asm volatile("cp.async.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait_group() {
    asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}

// Cooperative 256-thread cp.async.cg load of [Rows, 64] bf16 into 128B-swizzled SMEM.
// Out-of-bounds rows/cols are zero-filled (matching TMA OOB_FILL_NONE semantics).
template <int Rows>
__device__ __forceinline__ void cp_async_load_2d_swizzle128(
        bf16 *smem_dst, const TensorDesc2D *desc, int col_offset, int row_offset) {
    static_assert(Rows == 64 || Rows == 32 || Rows == 16);
    uint4 *dst4 = reinterpret_cast<uint4 *>(smem_dst);
    const bf16 *base = desc->ptr;
    const int g_rows = desc->rows;
    const int g_cols = desc->cols;
    // Each lane owns one aligned eight-bf16 segment per 32-row stripe.
    const int lane_row = threadIdx.x >> 3;
    const int segment = threadIdx.x & 7;
    const int col = col_offset + segment * 8;
    const int row = row_offset + lane_row;
    const int swizzled = segment ^ (lane_row & 7);
    if constexpr (Rows == 16) {
        if (lane_row >= 16) return;
    }
#pragma unroll
    for (int delta = 0; delta < Rows; delta += 32) {
        const bool valid = unsigned(row + delta) < unsigned(g_rows) &&
                           unsigned(col) < unsigned(g_cols);
        const bf16 *src = valid ? base + size_t(row + delta) * g_cols + col : base;
        const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(
            dst4 + (lane_row + delta) * 8 + swizzled));
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
                     :: "r"(dst), "l"(src), "r"(valid ? 16 : 0) : "memory");
    }
}

// Copy padded D=256 attention rows into four K64 MMA panels. Each warp
// streams one contiguous global row and swizzles its segments in shared memory.
template <int Rows, int RowStride, int Warps>
__device__ __forceinline__ void copy_head_256(
        bf16 (&dst)[4][64 * 64], const bf16 *src) {
    static_assert(Rows <= 64 && Rows % Warps == 0 && RowStride >= 256);
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
#pragma unroll
    for (int stripe = 0; stripe < Rows; stripe += Warps) {
        const int row = stripe + warp;
        const int segment = (lane % 8) ^ (row % 8);
        cp_async_cg_16(reinterpret_cast<uint4 *>(dst[lane / 8]) + row * 8 + segment,
                       src + row * RowStride + lane * 8);
    }
}

}  // namespace qimeng_megakernel::ampere
