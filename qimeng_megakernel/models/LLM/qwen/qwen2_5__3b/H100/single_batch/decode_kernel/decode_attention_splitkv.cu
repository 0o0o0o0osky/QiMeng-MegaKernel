#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include "include/attention/attention_state.cuh"

// ============================================================================
// decode_attention_splitkv.cu: 16-warp Tensor Core (mma.sync.m16n8k16)
// Dynamic SplitKV decode attention partial op for Qwen2.5-3B (GQA ratio = 8,
// 1/4/8/16/24 cutovers, P=1 direct BF16 store, zero PV SMEM reduction).
// ============================================================================

namespace qwen25 {

template <class Config, class Step>
struct DecodeAttentionSplitKvOp {
    static constexpr int opcode = Attention;
    static constexpr bool publishes_barrier = false;

    static constexpr int kTileTokens = attention::kScoreTile;
    static constexpr int kCacheRows = attention::kCacheRows;
    static constexpr int kGroup = attention::kGroup;
    static constexpr int kFeatures = attention::kFeatures;
    static constexpr int kCacheStride = kGroup + 1;       // 272B/row -> zero SMEM bank conflicts.
    static constexpr int kScoreStride = kTileTokens + 4;  // Avoid SMEM bank conflicts.

    static_assert(kHeadDim == 128 && kQueriesPerKV == 8);
    static_assert(kCacheRows == kTileTokens && kTileTokens == Config::NUM_WARPS * 16);
    static_assert(Config::NUM_WARPS * 8 == kHeadDim);

    struct alignas(128) scratchpad {
        alignas(128) uint4 kv_cache[2][kCacheRows][kCacheStride];
        alignas(16) uint4 q_smem[kQueriesPerKV][kGroup];
        alignas(16) float score[kQueriesPerKV][kScoreStride];
        alignas(16) bf16 p_bf16[kQueriesPerKV][kTileTokens];
        alignas(16) float running_max[kQueriesPerKV];
        alignas(16) float running_sum[kQueriesPerKV];
        alignas(16) float rescale[kQueriesPerKV];
    };

    static_assert(sizeof(scratchpad) <= size_t(Config::DYNAMIC_SHARED_MEMORY) - 1024,
                  "DecodeAttentionSplitKvOp scratchpad exceeds DYNAMIC_SHARED_MEMORY budget");

    static __device__ __forceinline__ void mma_m16n8k16_bf16(
            float4 &d, const uint4 &a, const uint2 &b) {
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
            : "+f"(d.x), "+f"(d.y), "+f"(d.z), "+f"(d.w)
            : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
    }

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        using namespace attention;

        // Slot 1: Parse + in-GPU dynamic SplitKV fanout selection
        const int layer = ins[1];
        const int kv_head = ins[2];
        const int capacity = ins[3];
        const int part = ins[4];
        if (unsigned(layer) >= unsigned(kLayers) ||
            unsigned(kv_head) >= unsigned(kKVHeads) ||
            capacity <= 0 || capacity > kMaxPartials ||
            unsigned(part) >= unsigned(capacity)) {
            asm volatile("trap;");
        }

        const int kv_len = g.pos_id + 1;
        const int parts = min(capacity, select_num_partials(kv_len));
        if (part >= parts) {
            return 0;
        }

        const int q_head_base = kv_head * kQueriesPerKV;
        const int total_blocks = (kv_len + kContextBlock - 1) / kContextBlock;
        const int blocks_per_part = (total_blocks + parts - 1) / parts;
        const int begin = part * blocks_per_part * kContextBlock;
        const int end = min(begin + blocks_per_part * kContextBlock, kv_len);

        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int lse_cols = g.attn_lse_intermediates.cols();

        // Handle empty tail partitions (write additive identities: O=0, LSE=-inf).
        if (begin >= end) {
            for (int i = tid; i < kQueriesPerKV * kHeadDim; i += Config::NUM_THREADS) {
                const int h = i / kHeadDim;
                const int d = i % kHeadDim;
                const int slot = (q_head_base + h) * lse_cols + part;
                g.attn_out_intermediates.raw_ptr[size_t(slot) * kHeadDim + d] = 0.0f;
                if (d == 0) {
                    g.attn_lse_intermediates.raw_ptr[slot] = -CUDART_INF_F;
                }
            }
            __syncthreads();
            if (tid < kQueriesPerKV) {
                megakernel::publish_count_lane(
                    g.counter(layer, BARRIER_ROW(opcode), q_head_base + tid), 1);
            }
            return 0;
        }

        auto &sp = *reinterpret_cast<scratchpad *>(scratch);

        // Slot 2: Preload immutable historical KV rows via cp.async.cg while
        // awaiting current-token Q, K, V barriers in parallel across 10 lanes.
        const size_t kv_base_offset = g.k_cache.offset(layer, 0, kv_head, 0);
        const size_t kv_tok_stride = g.k_cache.stride(1);
        const int preload_rows = max(0, min(kCacheRows, min(g.pos_id, end) - begin));
        for (int i = tid; i < preload_rows * kGroup; i += Config::NUM_THREADS) {
            const int t = i / kGroup;
            const int g_lane = i % kGroup;
            const size_t src_off = kv_base_offset + size_t(begin + t) * kv_tok_stride +
                                   g_lane * kFeatures;
            const uint32_t k_dst = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sp.kv_cache[0][t][g_lane]));
            const uint32_t v_dst = static_cast<uint32_t>(
                __cvta_generic_to_shared(&sp.kv_cache[1][t][g_lane]));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(k_dst), "l"(g.k_cache.raw_ptr + src_off) : "memory");
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(v_dst), "l"(g.v_cache.raw_ptr + src_off) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");

        if (tid < kQueriesPerKV) {
            megakernel::acquire_count(
                g.counter(layer, BARRIER_ROW(Qkv), q_head_base + tid), kQkvBlocksPerHead);
        } else if (tid == kQueriesPerKV) {
            megakernel::acquire_count(
                g.counter(layer, BARRIER_ROW(Qkv), kQueryHeads + kv_head), kQkvBlocksPerHead);
        } else if (tid == kQueriesPerKV + 1) {
            megakernel::acquire_count(
                g.counter(layer, BARRIER_ROW(Qkv), kQueryHeads + kKVHeads + kv_head),
                kQkvBlocksPerHead);
        }
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        // Slot 3: Materialize current token K/V into SMEM cache if in tile 0,
        // and load all 8 GQA query heads into SMEM.
        if (g.pos_id >= begin && g.pos_id < min(end, begin + kCacheRows) && tid < kGroup) {
            const int local_t = g.pos_id - begin;
            const size_t cur_off = kv_base_offset + size_t(g.pos_id) * kv_tok_stride +
                                   tid * kFeatures;
            sp.kv_cache[0][local_t][tid] =
                *reinterpret_cast<const uint4 *>(g.k_cache.raw_ptr + cur_off);
            sp.kv_cache[1][local_t][tid] =
                *reinterpret_cast<const uint4 *>(g.v_cache.raw_ptr + cur_off);
        }
        if (tid < kQueriesPerKV * kGroup) {
            const int h = tid / kGroup;
            const int gl = tid % kGroup;
            sp.q_smem[h][gl] = *reinterpret_cast<const uint4 *>(
                g.q_post_rope.raw_ptr + (q_head_base + h) * kHeadDim + gl * kFeatures);
        }
        if (tid < kQueriesPerKV) {
            sp.running_max[tid] = -CUDART_INF_F;
            sp.running_sum[tid] = 0.0f;
        }
        __syncthreads();

        // Slot 4: 16-warp Tensor Core HMMA online-softmax streaming over [begin, end).
        const float scale_log2 = g.attn_scale * kLog2E;
        const int grp = lane >> 2;       // 0..7
        const int col_pair = lane & 3;   // 0..3
        const int qk_rbase = warp * 16;  // 16 KV tokens/warp -> 256 tokens in 1 pass
        const int pv_cbase = warp * 8;   // 8 head_dim cols/warp -> 128 cols in 1 pass
        const bf16 *q_row_ptr = reinterpret_cast<const bf16 *>(sp.q_smem[grp]);

        float2 running_o = {0.0f, 0.0f};

        for (int tile_start = begin; tile_start < end; tile_start += kTileTokens) {
            const int tile_len = min(kTileTokens, end - tile_start);
            const bool use_cache = (tile_start == begin);

            // 4a. QK^T via mma.sync.m16n8k16 (16 warps x 16 tokens = 256 tokens in 8 MMAs).
            if (qk_rbase < tile_len) {
                const int r0 = min(qk_rbase + grp, tile_len - 1);
                const int r1 = min(qk_rbase + grp + 8, tile_len - 1);
                const bf16 *k_row0 = use_cache
                    ? reinterpret_cast<const bf16 *>(sp.kv_cache[0][r0])
                    : (g.k_cache.raw_ptr + kv_base_offset + size_t(tile_start + r0) * kv_tok_stride);
                const bf16 *k_row1 = use_cache
                    ? reinterpret_cast<const bf16 *>(sp.kv_cache[0][r1])
                    : (g.k_cache.raw_ptr + kv_base_offset + size_t(tile_start + r1) * kv_tok_stride);

                float4 acc = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 4
                for (int k = 0; k < kHeadDim; k += 16) {
                    const int k0 = k + col_pair * 2;
                    const int k1 = k0 + 8;
                    uint4 a;
                    a.x = *reinterpret_cast<const uint32_t *>(k_row0 + k0);
                    a.y = *reinterpret_cast<const uint32_t *>(k_row1 + k0);
                    a.z = *reinterpret_cast<const uint32_t *>(k_row0 + k1);
                    a.w = *reinterpret_cast<const uint32_t *>(k_row1 + k1);
                    uint2 b;
                    b.x = *reinterpret_cast<const uint32_t *>(q_row_ptr + k0);
                    b.y = *reinterpret_cast<const uint32_t *>(q_row_ptr + k1);
                    mma_m16n8k16_bf16(acc, a, b);
                }

                const int h0 = col_pair * 2;
                if (qk_rbase + grp < tile_len) {
                    sp.score[h0][qk_rbase + grp] = acc.x * scale_log2;
                    sp.score[h0 + 1][qk_rbase + grp] = acc.y * scale_log2;
                }
                if (qk_rbase + grp + 8 < tile_len) {
                    sp.score[h0][qk_rbase + grp + 8] = acc.z * scale_log2;
                    sp.score[h0 + 1][qk_rbase + grp + 8] = acc.w * scale_log2;
                }
            }
            __syncthreads();

            // 4b. Online softmax (1 warp per Q head across 8 heads) -> BF16 P matrix.
            const int padded_len = (tile_len + 15) & ~15;
            if (warp < kQueriesPerKV) {
                float local_max = -CUDART_INF_F;
                for (int r = lane; r < tile_len; r += 32) {
                    local_max = fmaxf(local_max, sp.score[warp][r]);
                }
                const float tile_max = warp_max(local_max);
                const float prev_max = sp.running_max[warp];
                const float new_max = fmaxf(prev_max, tile_max);
                const float alpha = (tile_start == begin) ? 0.0f : exp2f(prev_max - new_max);

                float tile_sum = 0.0f;
                for (int r = lane; r < padded_len; r += 32) {
                    if (r < tile_len) {
                        const float p = exp2f(sp.score[warp][r] - new_max);
                        sp.p_bf16[warp][r] = __float2bfloat16_rn(p);
                        tile_sum += p;
                    } else {
                        sp.p_bf16[warp][r] = __float2bfloat16_rn(0.0f);
                    }
                }
                tile_sum = warp_sum(tile_sum);
                if (lane == 0) {
                    sp.running_max[warp] = new_max;
                    sp.running_sum[warp] = fmaf(sp.running_sum[warp], alpha, tile_sum);
                    sp.rescale[warp] = alpha;
                }
            }
            __syncthreads();

            // 4c. PV via mma.sync.m16n8k16 (16 warps x 8 cols = 128 cols, zero SMEM reduce!).
            float4 pv_acc = {0.0f, 0.0f, 0.0f, 0.0f};
            const int v_col = pv_cbase + grp;
            for (int t_base = 0; t_base < padded_len; t_base += 16) {
                const int t0 = t_base + col_pair * 2;
                const int t1 = t0 + 8;
                uint4 a;
                a.x = *reinterpret_cast<const uint32_t *>(&sp.p_bf16[grp][t0]);
                a.y = 0u;
                a.z = *reinterpret_cast<const uint32_t *>(&sp.p_bf16[grp][t1]);
                a.w = 0u;

                const int r0 = min(t0, tile_len - 1);
                const int r1 = min(t0 + 1, tile_len - 1);
                const int r2 = min(t1, tile_len - 1);
                const int r3 = min(t1 + 1, tile_len - 1);
                bf16 v0, v1, v2, v3;
                if (use_cache) {
                    v0 = reinterpret_cast<const bf16 *>(sp.kv_cache[1][r0])[v_col];
                    v1 = reinterpret_cast<const bf16 *>(sp.kv_cache[1][r1])[v_col];
                    v2 = reinterpret_cast<const bf16 *>(sp.kv_cache[1][r2])[v_col];
                    v3 = reinterpret_cast<const bf16 *>(sp.kv_cache[1][r3])[v_col];
                } else {
                    const bf16 *v_base = g.v_cache.raw_ptr + kv_base_offset + v_col;
                    v0 = v_base[size_t(tile_start + r0) * kv_tok_stride];
                    v1 = v_base[size_t(tile_start + r1) * kv_tok_stride];
                    v2 = v_base[size_t(tile_start + r2) * kv_tok_stride];
                    v3 = v_base[size_t(tile_start + r3) * kv_tok_stride];
                }
                const __nv_bfloat162 b0 = __halves2bfloat162(v0, v1);
                const __nv_bfloat162 b1 = __halves2bfloat162(v2, v3);
                uint2 b;
                b.x = *reinterpret_cast<const uint32_t *>(&b0);
                b.y = *reinterpret_cast<const uint32_t *>(&b1);
                mma_m16n8k16_bf16(pv_acc, a, b);
            }

            if (tile_start == begin) {
                running_o.x = pv_acc.x;
                running_o.y = pv_acc.y;
            } else {
                const float rsc = sp.rescale[grp];
                running_o.x = fmaf(running_o.x, rsc, pv_acc.x);
                running_o.y = fmaf(running_o.y, rsc, pv_acc.y);
            }
            if (tile_start + kTileTokens < end) {
                __syncthreads();
            }
        }

        // Slot 5: Direct register-to-GMEM store (every lane owns 2 contiguous output cols).
        const bool direct_terminal = (parts == 1);
        const float denom = sp.running_sum[grp];
        const float inv_denom = denom > 0.0f ? (1.0f / denom) : 0.0f;
        const float o0 = running_o.x * inv_denom;
        const float o1 = running_o.y * inv_denom;
        const int d0 = pv_cbase + col_pair * 2;
        if (direct_terminal) {
            *reinterpret_cast<__nv_bfloat162 *>(
                g.attn_out.raw_ptr + (q_head_base + grp) * kHeadDim + d0) =
                __floats2bfloat162_rn(o0, o1);
        } else {
            const int slot = (q_head_base + grp) * lse_cols + part;
            g.attn_out_intermediates.raw_ptr[size_t(slot) * kHeadDim + d0] = o0;
            g.attn_out_intermediates.raw_ptr[size_t(slot) * kHeadDim + d0 + 1] = o1;
            if (warp == 0 && col_pair == 0) {
                g.attn_lse_intermediates.raw_ptr[slot] =
                    denom > 0.0f ? (sp.running_max[grp] + log2f(denom)) : -CUDART_INF_F;
            }
        }

        // Slot 6: Count-conserving cross-SM release publish
        if (direct_terminal) {
            megakernel::publish_count(
                g.counter(layer, BARRIER_ROW(Reduction), 0), kQueriesPerKV);
        } else {
            __syncthreads();
            if (tid < kQueriesPerKV) {
                megakernel::publish_count_lane(
                    g.counter(layer, BARRIER_ROW(opcode), q_head_base + tid), 1);
            }
        }
        return 0;
    }
};

}  // namespace qwen25
