#pragma once
#include <megakernel/sm90/bulk_gemv.cuh>

#include "../../instruction_list.cuh"

namespace qwen {

using qimeng_megakernel::hopper::gemv::GemvInput;
using qimeng_megakernel::hopper::gemv::NormWeights;
using qimeng_megakernel::hopper::gemv::Vector8;
using BulkTiles = qimeng_megakernel::hopper::gemv::FixedBulkTiles<kDynamicSharedBytes>;

static_assert(2 * kTile * kHidden <= BulkTiles::kStageElems &&
              kOTile * kQuery <= BulkTiles::kStageElems &&
              kDownTile * kIntermediate <= BulkTiles::kStageElems &&
              32 * kHidden <= BulkTiles::kStageElems);

}  // namespace qwen
