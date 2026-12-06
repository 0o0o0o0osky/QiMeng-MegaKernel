#pragma once

#include <array>
#include <cstdint>
#include <mutex>
#include <type_traits>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/extension.h>

#include <megakernel/common/tensor_view.cuh>

// ============================================================================
// megakernel/common/torch_helpers.cuh: Shared host PyTorch TensorView ABI
// validation, CUDA stream resolution, and dynamic shared memory setup.
// ============================================================================

namespace megakernel {

template <typename T, int B, int D, int R, int C, bool Align16 = false>
static inline TensorView<T, B, D, R, C> make_view(
        const torch::Tensor &t, const char *name, int expected_dev) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous(),
                name, " must be a contiguous CUDA tensor");
    TORCH_CHECK(t.get_device() == expected_dev,
                name, " must be on the active CUDA device");
    if constexpr (Align16) {
        TORCH_CHECK((reinterpret_cast<uintptr_t>(t.data_ptr()) & 15u) == 0u,
                    name, " must start at a 16-byte-aligned address");
    }
    if constexpr (std::is_same_v<T, bf16>) {
        TORCH_CHECK(t.scalar_type() == at::kBFloat16, name, " must be bfloat16");
    } else if constexpr (std::is_same_v<T, float>) {
        TORCH_CHECK(t.scalar_type() == at::kFloat, name, " must be float32");
    } else if constexpr (std::is_same_v<T, int>) {
        TORCH_CHECK(t.scalar_type() == at::kInt, name, " must be int32");
    } else if constexpr (std::is_same_v<T, unsigned>) {
        TORCH_CHECK(t.scalar_type() == at::kInt || t.scalar_type() == at::kUInt32,
                    name, " must be int32/uint32");
    } else if constexpr (std::is_same_v<T, int64_t> || std::is_same_v<T, long>) {
        TORCH_CHECK(t.scalar_type() == at::kLong, name, " must be int64");
    } else if constexpr (std::is_same_v<T, uint8_t>) {
        TORCH_CHECK(t.scalar_type() == at::kByte || t.scalar_type() == at::kBool,
                    name, " must be uint8 or bool");
    }

    int dims[4] = {1, 1, 1, 1};
    const int ndim = static_cast<int>(t.dim());
    TORCH_CHECK(ndim >= 1 && ndim <= 4, name, " rank must be in [1, 4]");
    for (int i = 0; i < ndim; ++i) {
        dims[4 - ndim + i] = static_cast<int>(t.size(i));
    }
    if constexpr (B > 0) TORCH_CHECK(dims[0] == B, name, " dim 0 mismatch");
    if constexpr (D > 0) TORCH_CHECK(dims[1] == D, name, " dim 1 mismatch");
    if constexpr (R > 0) TORCH_CHECK(dims[2] == R, name, " dim 2 mismatch");
    if constexpr (C > 0) TORCH_CHECK(dims[3] == C, name, " dim 3 mismatch");
    return TensorView<T, B, D, R, C>::make(
        reinterpret_cast<T *>(t.data_ptr()), dims[0], dims[1], dims[2], dims[3]);
}

static inline cudaStream_t resolve_cuda_stream(const py::object &stream_obj, int dev) {
    if (stream_obj.is_none()) {
        return at::cuda::getCurrentCUDAStream(dev).stream();
    }
    if (py::hasattr(stream_obj, "cuda_stream")) {
        return reinterpret_cast<cudaStream_t>(
            stream_obj.attr("cuda_stream").cast<uintptr_t>());
    }
    return reinterpret_cast<cudaStream_t>(stream_obj.cast<uintptr_t>());
}

template <typename... KernelFns>
static inline void configure_max_smem(int dev, int smem_bytes, KernelFns... fns) {
    static constexpr int kMaxDevices = 16;
    static std::array<std::once_flag, kMaxDevices> configured;
    TORCH_CHECK(dev >= 0 && dev < kMaxDevices, "CUDA device index out of range");
    if (smem_bytes > 48 * 1024) {
        std::call_once(configured[dev], [&] {
            auto set_one = [&](auto fn) {
                C10_CUDA_CHECK(cudaFuncSetAttribute(
                    fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes));
            };
            (set_one(fns), ...);
        });
    }
}

}  // namespace megakernel
