#pragma once
#include "attention_prepare.cuh"

namespace qwen::attention {

__device__ __forceinline__ void attend_partition(const DecodeStep &g, int head, size_t offset,
                                                 int begin, int end, int part, bool terminal,
                                                 PartialScratch &scratch) {
    const int rows = end - begin;
    if (rows <= 32) {
        qimeng_megakernel::hopper::attention::cached_register_gqa<32, kCacheRows>(g, head, rows, part, terminal, scratch);
    } else if (rows <= 64) {
        qimeng_megakernel::hopper::attention::cached_register_gqa<64, kCacheRows>(g, head, rows, part, terminal, scratch);
    } else if (rows <= 128) {
        qimeng_megakernel::hopper::attention::cached_register_gqa<128, kCacheRows>(g, head, rows, part, terminal, scratch);
    } else if (rows <= kCacheRows) {
        qimeng_megakernel::hopper::attention::cached_register_gqa<kCacheRows, kCacheRows>(g, head, rows, part, terminal, scratch);
    } else {
        qimeng_megakernel::hopper::attention::streaming_register_gqa<kKVHeads, kCacheRows>(g, head, offset, begin, end, part, terminal,
                             min(kCacheRows, int(g.pos_id) - begin), scratch);
    }
}

} // namespace qwen::attention
