#pragma once

#include <megakernel/sm80/gemv.cuh>
#include "../../instruction_list.cuh"

// ============================================================================
// sm80_gemv.cuh: Model adapter over shared <megakernel/sm80/gemv.cuh>.
// ============================================================================

namespace qwen_moe::gemv {

namespace sm80_gemv = qimeng_megakernel::ampere::gemv;

using sm80_gemv::Vector4;
using sm80_gemv::Vector8;

template <int StageBytes, int Stages = 2, int NumThreads = kThreads>
using CpAsyncTiles = sm80_gemv::CpAsyncTiles<StageBytes, Stages, NumThreads>;

template <int K>
__device__ __forceinline__ void load_x_to_smem(bf16 *x_smem, const bf16 *gmem_src) {
    sm80_gemv::load_x_to_smem<K, kThreads>(x_smem, gmem_src);
}

template <int K>
__device__ __forceinline__ void normalize_x_to_smem(
        bf16 *x_smem, float *warp_partials,
        const bf16 *gmem_src, const bf16 *norm_weights, float eps) {
    sm80_gemv::normalize_x_to_smem<K, kThreads>(
        x_smem, warp_partials, gmem_src, norm_weights, eps);
}

template <int K>
__device__ __forceinline__ float dot_smem(const bf16 *weight_row, const bf16 *x_smem) {
    return sm80_gemv::dot_bf16_smem_compact<K>(x_smem, weight_row);
}

}  // namespace qwen_moe::gemv
