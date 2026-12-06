#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

// ============================================================================
// megakernel/common/tensor_view.cuh: Compact 4D raw-pointer tensor view shared
// across A100 (SM80) and H100 (SM90) persistent MegaKernels.
// ============================================================================

namespace megakernel {

using bf16 = __nv_bfloat16;

// Lightweight 4D row-major tensor view (dims <= 0 are dynamic runtime sizes).
// Keeping only `raw_ptr` and `shape[4]` keeps `Globals` compact in CONSTANT[0]
// and enables compile-time constant folding of static extents and strides.
template <typename T, int B = 1, int D = 1, int R = 1, int C = 1>
struct TensorView {
    T *raw_ptr = nullptr;
    int shape[4] = {B > 0 ? B : 0, D > 0 ? D : 0, R > 0 ? R : 0, C > 0 ? C : 0};

    __host__ __device__ __forceinline__ int batch() const { return B > 0 ? B : shape[0]; }
    __host__ __device__ __forceinline__ int depth() const { return D > 0 ? D : shape[1]; }
    __host__ __device__ __forceinline__ int rows() const { return R > 0 ? R : shape[2]; }
    __host__ __device__ __forceinline__ int cols() const { return C > 0 ? C : shape[3]; }

    template <int Axis>
    __host__ __device__ __forceinline__ size_t stride() const {
        static_assert(Axis >= 0 && Axis < 4, "TensorView axis out of range");
        if constexpr (Axis == 0) {
            return size_t(depth()) * size_t(rows()) * size_t(cols());
        } else if constexpr (Axis == 1) {
            return size_t(rows()) * size_t(cols());
        } else if constexpr (Axis == 2) {
            return size_t(cols());
        } else {
            return 1;
        }
    }

    __host__ __device__ __forceinline__ size_t stride(int axis) const {
        if (axis == 0) return stride<0>();
        if (axis == 1) return stride<1>();
        if (axis == 2) return stride<2>();
        return 1;
    }

    __host__ __device__ __forceinline__ size_t offset(int b, int d, int r, int c) const {
        return ((size_t(b) * size_t(depth()) + size_t(d)) * size_t(rows()) +
                size_t(r)) * size_t(cols()) + size_t(c);
    }

    __host__ __device__ __forceinline__ T *ptr(int b, int d, int r, int c) const {
        return raw_ptr + offset(b, d, r, c);
    }

    __host__ __device__ __forceinline__ T &operator()(int b, int d, int r, int c) const {
        return raw_ptr[offset(b, d, r, c)];
    }

    __host__ static inline TensorView make(T *data, int b, int d, int r, int c) {
        TensorView v;
        v.raw_ptr = data;
        v.shape[0] = b;
        v.shape[1] = d;
        v.shape[2] = r;
        v.shape[3] = c;
        return v;
    }
};

template <typename T, int C = -1>
using Tensor1D = TensorView<T, 1, 1, 1, C>;
template <typename T, int R = -1, int C = -1>
using Tensor2D = TensorView<T, 1, 1, R, C>;
template <typename T, int D = -1, int R = -1, int C = -1>
using Tensor3D = TensorView<T, 1, D, R, C>;
template <typename T, int B = -1, int D = -1, int R = -1, int C = -1>
using Tensor4D = TensorView<T, B, D, R, C>;

}  // namespace megakernel

namespace qimeng_megakernel::ampere {
using megakernel::bf16;
using megakernel::TensorView;
using megakernel::Tensor1D;
using megakernel::Tensor2D;
using megakernel::Tensor3D;
using megakernel::Tensor4D;
}  // namespace qimeng_megakernel::ampere

namespace qimeng_megakernel::hopper {
using megakernel::bf16;
using megakernel::TensorView;
using megakernel::Tensor1D;
using megakernel::Tensor2D;
using megakernel::Tensor3D;
using megakernel::Tensor4D;
}  // namespace qimeng_megakernel::hopper
