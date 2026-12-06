#include "include/gemv/bulk_gemv.cuh"

namespace qwen {
__device__ __forceinline__ void oproj_gemv_residual(const DecodeStep &g, const int *ins) {
    int layer = ins[1], begin = ins[3], end = ins[4];
    if (unsigned(layer) >= kLayers || ins[2] != 0 || begin < 0 || end < begin ||
        end > kHidden / kOTile || ins[5] != 0)
        asm volatile("trap;");
    __shared__ BulkTiles buf;
    buf.init();
    const bf16 *source =
        g.o_weights.raw_ptr + (size_t(layer) * kHidden + size_t(begin) * kOTile) * kQuery;
    if (begin < end)
        buf.load(0, source, kOTile * kQuery);
    await_count(counter(g, layer, Reduction, 0), kQueryHeads);
    constexpr int width = kQuery / 2;
    const int warp = threadIdx.x / 32, row = warp % kOTile, offset = warp / kOTile * width;
    __shared__ float partials[kWarps];
    GemvInput<width> x;
    x.load(g.attn_out.raw_ptr + offset);
    for (int i = 0; i < end - begin; ++i) {
        if (i + 1 < end - begin)
            buf.load((i + 1) % 2, source + size_t(i + 1) * kOTile * kQuery, kOTile * kQuery);
        buf.wait(i % 2, i / 2 % 2);
        float part = x.dot(buf.tile(i % 2) + row * kQuery + offset);
        if (threadIdx.x % 32 == 0)
            partials[warp] = part;
        __syncthreads();
        if (threadIdx.x < kOTile) {
            int j = threadIdx.x;
            g.hidden_states.raw_ptr[(begin + i) * kOTile + j] +=
                bf16(partials[j] + partials[kOTile + j]);
        }
        if (i + 1 < end - begin)
            __syncthreads();
    }
    publish_count(counter(g, layer, OProj, 0), end - begin);
    buf.inval();
}
} // namespace qwen
