#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

// Native Hopper TensorView + device-memory CUtensorMap table.
namespace qimeng_megakernel::hopper {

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

struct TmaDescTable {
    const CUtensorMap *descs = nullptr;
    int num_descs = 0;

    __device__ __forceinline__ const CUtensorMap *get(int idx) const {
        if (unsigned(idx) >= unsigned(num_descs)) {
            asm volatile("trap;");
        }
        return descs + idx;
    }
};

__device__ __forceinline__ void tma_load_2d(
        void *smem_dst, const CUtensorMap *desc, uint64_t *mbar,
        int32_t c0, int32_t c1) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    const uint32_t mbar_addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cluster.global.tile.mbarrier::complete_tx::bytes"
        " [%0], [%1, {%2, %3}], [%4];"
        :: "r"(smem_addr), "l"(desc), "r"(c0), "r"(c1), "r"(mbar_addr)
        : "memory");
}

__device__ __forceinline__ void tma_store_2d(
        const CUtensorMap *desc, const void *smem_src,
        int32_t c0, int32_t c1) {
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_src));
    asm volatile(
        "cp.async.bulk.tensor.2d.global.shared::cta.tile.bulk_group"
        " [%0, {%1, %2}], [%3];"
        :: "l"(desc), "r"(c0), "r"(c1), "r"(smem_addr)
        : "memory");
}

__device__ __forceinline__ void tma_store_commit_group() {
    asm volatile("cp.async.bulk.commit_group;" ::: "memory");
}

template <int N>
__device__ __forceinline__ void tma_store_wait_group() {
    asm volatile("cp.async.bulk.wait_group %0;" :: "n"(N) : "memory");
}

}  // namespace qimeng_megakernel::hopper
