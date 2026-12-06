#pragma once
#include "attention_state.cuh"

namespace qwen::attention {

struct NormParams {
    uint2 weights;
    float4 cosine;
    float4 sine;
};

__device__ __forceinline__ NormParams load_norm_params(const DecodeStep &g, int layer,
                                                       const bf16 *norm) {
    const int d = 4 * (threadIdx.x & 31);
    const size_t pos = size_t(g.pos_id) * kHeadDim + d;
    NormParams params;
    params.cosine = *reinterpret_cast<const float4 *>(g.rope_cos.raw_ptr + pos);
    params.sine = *reinterpret_cast<const float4 *>(g.rope_sin.raw_ptr + pos);
    params.weights = *reinterpret_cast<const uint2 *>(norm + size_t(layer) * kHeadDim + d);
    return params;
}

__device__ __forceinline__ uint2 normalize_rotate_head(const DecodeStep &g, const bf16 *input,
                                                       NormParams params) {
    const int lane = threadIdx.x & 31;
    const uint2 raw = reinterpret_cast<const uint2 *>(input)[lane];
    const auto *x = reinterpret_cast<const bf16 *>(&raw);
    const auto *w = reinterpret_cast<const bf16 *>(&params.weights);
    float weighted[4], squares = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float value = __bfloat162float(x[i]);
        squares = fmaf(value, value, squares);
        weighted[i] = value * __bfloat162float(w[i]);
    }
    const float inv = rsqrtf(sum32(squares) / kHeadDim + g.rms_norm_eps);
    uint2 result;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float other = (i & 1) ? weighted[i ^ 1] : -weighted[i ^ 1];
        const float c = reinterpret_cast<const float *>(&params.cosine)[i];
        const float s = reinterpret_cast<const float *>(&params.sine)[i];
        const float rotated = fmaf(other, s, weighted[i] * c);
        reinterpret_cast<bf16 *>(&result)[i] = __float2bfloat16_rn(rotated * inv);
    }
    return result;
}

// The current token is produced by the QK prologue. Only immutable prior KV
// rows may enter these asynchronous copies before the attention barrier.
__device__ __forceinline__ void preload_history(
        const DecodeStep &g, size_t cache_offset, int begin, int end,
        CacheTile &cache) {
    sm80_attn::preload_kv_history<kHeadDim, kCacheRows, kGroup, kThreads>(
        cache.keys_values[0], cache.keys_values[1],
        g.k_cache.raw_ptr + cache_offset + size_t(begin) * (kKVHeads * kHeadDim),
        g.v_cache.raw_ptr + cache_offset + size_t(begin) * (kKVHeads * kHeadDim),
        size_t(kKVHeads) * size_t(kHeadDim), begin, end, int(g.pos_id));
}

// One warp prepares one head; partial zero owns the global Q/K/V writes.
__device__ __forceinline__ void prepare_heads(
        const DecodeStep &g, int layer, int head, size_t offset,
        int begin, int end, int part, AttentionScratch &all) {
    auto &cache = all.cache;
    auto &shared = all.partial;
    const int kv_head = head / kQueriesPerKV;
    constexpr int blocks_per_head = kHeadDim / kTile;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const bool needs_new_kv = part == 0 || (begin <= g.pos_id && g.pos_id < end);
    const size_t current = offset + size_t(g.pos_id) * kKVHeads * kHeadDim;
    if (warp < kQueriesPerKV || (needs_new_kv && warp < kQueriesPerKV + 2)) {
        const int slot = warp < kQueriesPerKV
                             ? head + warp
                             : kQueryHeads + kv_head + (warp - kQueriesPerKV) * kKVHeads;
        NormParams params;
        if (warp <= kQueriesPerKV) {
            const auto *norm =
                warp < kQueriesPerKV ? g.q_norm_weights.raw_ptr : g.k_norm_weights.raw_ptr;
            params = load_norm_params(g, layer, norm);
        }
        if (lane == 0)
            acquire_count(counter(g, layer, Qkv, slot), blocks_per_head);
        __syncwarp();
        const bf16 *raw = g.qkv_raw.raw_ptr + slot * kHeadDim;
        if (warp < kQueriesPerKV) {
            uint2 val = normalize_rotate_head(g, raw, params);
            shared.query[warp][lane] = val;
            if (part == 0)
                reinterpret_cast<uint2 *>(g.q_post_rope.raw_ptr + slot * kHeadDim)[lane] = val;
        } else if (warp == kQueriesPerKV) {
            uint2 val = normalize_rotate_head(g, raw, params);
            shared.current_k[lane] = val;
            if (int(g.pos_id) >= begin && int(g.pos_id) < min(end, begin + kCacheRows))
                reinterpret_cast<uint2 *>(cache.keys_values[0][g.pos_id - begin])[lane] = val;
            if (part == 0)
                reinterpret_cast<uint2 *>(g.k_cache.raw_ptr + current)[lane] = val;
        } else {
            uint2 val = reinterpret_cast<const uint2 *>(raw)[lane];
            shared.current_v[lane] = val;
            if (int(g.pos_id) >= begin && int(g.pos_id) < min(end, begin + kCacheRows))
                reinterpret_cast<uint2 *>(cache.keys_values[1][g.pos_id - begin])[lane] = val;
            if (part == 0)
                reinterpret_cast<uint2 *>(g.v_cache.raw_ptr + current)[lane] = val;
        }
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (part == 0 && threadIdx.x < kQueriesPerKV) {
        asm volatile(
            "st.release.gpu.global.u32 [%0], %1;" ::"l"(counter(g, layer, Qkv, head + threadIdx.x)),
            "r"(blocks_per_head + 1)
            : "memory");
    }
}

}  // namespace qwen::attention
