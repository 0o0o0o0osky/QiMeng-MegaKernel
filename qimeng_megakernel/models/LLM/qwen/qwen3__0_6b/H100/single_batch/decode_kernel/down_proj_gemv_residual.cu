#include "include/gemv/bulk_gemv.cuh"

namespace qwen {
__device__ __forceinline__ void down_proj_gemv_residual(const DecodeStep &g, const int *ins) {
    const int layer = ins[1], begin = ins[3], end = ins[4];
    if (unsigned(layer) >= kLayers || ins[2] != 0 || begin < 0 || end < begin ||
        end > kHidden / kDownTile || ins[5] != 0)
        asm volatile("trap;");
    __shared__ BulkTiles buf;
    buf.init();
    const bf16 *weights = g.down_weights.raw_ptr +
                          (size_t(layer) * kHidden + size_t(begin) * kDownTile) * kIntermediate;
    if (begin < end)
        buf.load(0, weights, kDownTile * kIntermediate);
    await_count(counter(g, layer, UpGate, 0), kIntermediate / kTile);
    constexpr int slices = kWarps / kDownTile;
    constexpr int slice_width = kIntermediate / slices;
    static_assert(slices == 2);
    const int warp = threadIdx.x / 32;
    const int row = warp % kDownTile;
    const int offset = (warp / kDownTile) * slice_width;
    __shared__ float partials[kWarps];
    GemvInput<slice_width> x;
    x.load(g.silu_out.raw_ptr + offset);
    for (int i = 0; i < end - begin; ++i) {
        if (i + 1 < end - begin)
            buf.load((i + 1) % 2, weights + size_t(i + 1) * kDownTile * kIntermediate,
                     kDownTile * kIntermediate);
        buf.wait(i % 2, i / 2 % 2);
        const float part = x.dot(buf.tile(i % 2) + row * kIntermediate + offset);
        if (threadIdx.x % 32 == 0)
            partials[warp] = part;
        __syncthreads();
        if (threadIdx.x < kDownTile) {
            const int j = threadIdx.x;
            const bf16 value(partials[j] + partials[kDownTile + j]);
            g.hidden_states.raw_ptr[(begin + i) * kDownTile + j] += value;
        }
        if (i + 1 < end - begin)
            __syncthreads();
    }
    publish_count(counter(g, layer, DownProj, 0), end - begin);
    buf.inval();
}
} // namespace qwen
