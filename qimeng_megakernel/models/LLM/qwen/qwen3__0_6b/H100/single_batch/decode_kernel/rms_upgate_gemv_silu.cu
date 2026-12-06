#include "include/gemv/bulk_gemv.cuh"

namespace qwen {
__device__ __forceinline__ void rms_upgate_gemv_silu(const DecodeStep &g, const int *ins) {
    int layer = ins[1], count = ins[3];
    if (unsigned(layer) >= kLayers || ins[2] != 0 || count < 0 || count > kInstructionWidth - 4)
        asm volatile("trap;");
    const NormWeights<kHidden> norm(g.mlp_norm_weights.raw_ptr + size_t(layer) * kHidden);
    __shared__ BulkTiles buf;
    buf.init();
    auto load_pair = [&](int i) {
        if (unsigned(ins[4 + i]) >= kIntermediate / kTile)
            asm volatile("trap;");
        const size_t offset =
            (size_t(layer) * kIntermediate + size_t(ins[4 + i]) * kTile) * kHidden;
        if (threadIdx.x == 0) {
            buf.copy(i % 2, 0, g.up_weights.raw_ptr + offset, kTile * kHidden);
            buf.copy(i % 2, kTile * kHidden, g.gate_weights.raw_ptr + offset, kTile * kHidden);
            buf.expect(i % 2, 2 * kTile * kHidden);
        }
    };
    if (count > 0)
        load_pair(0);
    await_count(counter(g, layer, OProj, 0), kHidden / kOTile);
    GemvInput<kHidden> x;
    x.normalize(g.hidden_states.raw_ptr, norm, g.rms_norm_eps);
    for (int i = 0; i < count; ++i) {
        if (i + 1 < count)
            load_pair(i + 1);
        buf.wait(i % 2, i / 2 % 2);
        int block = ins[4 + i];
        for (int j = threadIdx.x / 32; j < kTile; j += kWarps) {
            int row = block * kTile + j;
            bf16 up(x.dot(buf.tile(i % 2) + j * kHidden));
            bf16 gate(x.dot(buf.tile(i % 2) + (kTile + j) * kHidden));
            if (threadIdx.x % 32 == 0) {
                bf16 silu(float(gate) / (1.0f + expf(-float(gate))));
                g.silu_out.raw_ptr[row] = silu * up;
            }
        }
        if (i + 2 < count)
            __syncthreads();
    }
    publish_count(counter(g, layer, UpGate, 0), count);
    buf.inval();
}
} // namespace qwen
