#pragma once
#include <megakernel/sm90/bulk_gemv.cuh>

#include "../../instruction_list.cuh"

namespace qwen_moe::gemv {

using qimeng_megakernel::hopper::gemv::BulkCache;
using qimeng_megakernel::hopper::gemv::Vector4;
using qimeng_megakernel::hopper::gemv::Vector8;
using qimeng_megakernel::hopper::gemv::dot_smem;
using qimeng_megakernel::hopper::gemv::load_x_to_smem;
using qimeng_megakernel::hopper::gemv::normalize_x_to_smem;
template <int StageBytes>
using BulkTiles = qimeng_megakernel::hopper::gemv::BulkTilesWithCache<StageBytes, BulkCache::CreateEvictFirst>;

}  // namespace qwen_moe::gemv
