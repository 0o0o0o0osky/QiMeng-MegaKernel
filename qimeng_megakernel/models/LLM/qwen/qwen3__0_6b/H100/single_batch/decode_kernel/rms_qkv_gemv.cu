#include "include/gemv/bulk_gemv.cuh"

namespace qwen {
template <bool FusedGreedy>
__device__ __forceinline__ void rms_qkv_gemv(const DecodeStep &g, const int *ins) {
    int layer = ins[1], begin = ins[3], end = ins[4];
    if (unsigned(layer) >= kLayers || ins[2] != 0 || begin < 0 || end < begin ||
        end > kQkv / kTile)
        asm volatile("trap;");
    const NormWeights<kHidden> norm(g.attn_norm_weights.raw_ptr + size_t(layer) * kHidden);
    __shared__ BulkTiles buf;
    buf.init();
    const bf16 *source =
        g.qkv_weights.raw_ptr + (size_t(layer) * kQkv + size_t(begin) * kTile) * kHidden;
    if (begin < end)
        buf.load(0, source, min(2, end - begin) * kTile * kHidden);
    if (layer)
        await_count(counter(g, layer - 1, DownProj, 0), kDownTotal);
    else if constexpr (FusedGreedy)
        megakernel::await_count(counter(g, 0, LmHead, BAR_EMBED), 1);
    else
        __syncthreads();
    GemvInput<kHidden> x;
    x.normalize(g.hidden_states.raw_ptr, norm, g.rms_norm_eps);
    for (int i = 0; i < end - begin; i += 2) {
        int stage = (i / 2) % 2, rows = min(2, end - begin - i) * kTile;
        if (i + 2 < end - begin)
            buf.load(!stage, source + size_t(i + 2) * kTile * kHidden,
                     min(2, end - begin - i - 2) * kTile * kHidden);
        buf.wait(stage, (i / 4) % 2);
        for (int row = threadIdx.x / 32; row < rows; row += kWarps) {
            float value = x.dot(buf.tile(stage) + row * kHidden);
            if (threadIdx.x % 32 == 0)
                g.qkv_raw.raw_ptr[(begin + i) * kTile + row] = bf16(value);
        }
        if (i + 2 < end - begin)
            __syncthreads();
    }
    // A range can straddle a Q/K/V head boundary.
    for (int block = begin; block < end;) {
        int head = block / (kHeadDim / kTile);
        int stop = min(end, (head + 1) * (kHeadDim / kTile));
        publish_count(counter(g, layer, Qkv, head), stop - block);
        block = stop;
    }
    // Empty ranges also reached the CTA barrier before the compute loop.
    buf.inval();
}
} // namespace qwen
