#pragma once
#include <megakernel/sm80/mma_cpasync.cuh>

namespace pi0_a100 {
using DenseGemmWarpTile = qimeng_megakernel::ampere::gemm::DenseWarpTile<64, 32>;
}  // namespace pi0_a100
