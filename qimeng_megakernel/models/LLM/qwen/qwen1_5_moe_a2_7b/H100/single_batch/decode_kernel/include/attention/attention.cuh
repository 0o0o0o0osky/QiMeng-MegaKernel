#pragma once

#include "attention_state.cuh"

namespace qwen_moe::attention {

__device__ __forceinline__ void preload_history(
        const DecodeStep &g, size_t offset, int begin, int end, SplitKvScratch &s) {
    qimeng_megakernel::hopper::attention::preload_register_mha_history<kKVHeads>(g, offset, begin, end, s);
}

__device__ __forceinline__ void attend_partition(
        const DecodeStep &g, int head, size_t cache_offset, int begin, int end,
        int part, bool terminal, SplitKvScratch &s) {
    const int rows = end - begin;
    if (rows <= 32) {
        qimeng_megakernel::hopper::attention::cached_register_mha<32>(g, head, rows, part, terminal, s);
    } else if (rows <= 64) {
        qimeng_megakernel::hopper::attention::cached_register_mha<64>(g, head, rows, part, terminal, s);
    } else if (rows <= kCacheRows) {
        qimeng_megakernel::hopper::attention::cached_register_mha<kCacheRows>(g, head, rows, part, terminal, s);
    } else {
        const int prefetched = min(kCacheRows, end - begin);
        qimeng_megakernel::hopper::attention::streaming_register_mha<kKVHeads>(g, head, cache_offset, begin, end, part, terminal,
                             prefetched, s);
    }
}

}  // namespace qwen_moe::attention
