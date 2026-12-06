#include "include/attention/attention.cuh"
#include "include/attention/attention_reduction.cuh"

namespace qwen {

__device__ __forceinline__ void decode_attention_splitkv(const DecodeStep &g, const int *ins) {
    using namespace attention;
    const int layer = ins[1], head = ins[2], capacity = ins[3], part = ins[4];
    if (unsigned(layer) >= kLayers || capacity <= 0 || capacity > kMaxPartials ||
        unsigned(part) >= capacity || unsigned(head) >= kQueryHeads ||
        head % kQueriesPerKV != 0)
        asm volatile("trap;");
    const int length = g.pos_id + 1;
    const int parts = min(capacity, select_num_partials(length));
    if (part >= parts)
        return;
    const int blocks = (length + kContextBlock - 1) / kContextBlock;
    const int rows_per_part = ((blocks + parts - 1) / parts) * kContextBlock;
    const int begin = part * rows_per_part;
    const int end = min(begin + rows_per_part, length);
    __shared__ PartialScratch scratch;
    if (begin < end) {
        const size_t offset =
            (size_t(layer) * g.k_cache.depth() * kKVHeads + head / kQueriesPerKV) * kHeadDim;
        preload_history(g, offset, begin, end);
        prepare_heads(g, layer, head, offset, begin, end, part, scratch);
        attend_partition(g, head, offset, begin, end, part, parts == 1, scratch);
    } else {
        write_empty_partial(g, head, part);
    }

    if (parts == 1) {
        publish_count(counter(g, layer, Reduction, 0), kQueriesPerKV);
    } else {
        // Release both heads after the CTA has written all values and LSEs.
        __syncthreads();
        if (threadIdx.x < kQueriesPerKV)
            asm volatile("red.release.gpu.global.add.u32 [%0], 1;"
                         : : "l"(counter(g, layer, Attention, head + threadIdx.x)) : "memory");
    }
}

} // namespace qwen
