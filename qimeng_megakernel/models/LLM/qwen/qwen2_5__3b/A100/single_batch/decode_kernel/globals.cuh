#pragma once

#include "include/tensor_view.cuh"
#include "kernel_config.cuh"

// ============================================================================
// globals.cuh: Qwen2.5-3B A100 single-batch Globals ABI and
// DecodeStep per-CTA device-state snapshot.
// ============================================================================

namespace qwen25 {

using qimeng_megakernel::ampere::bf16;
using qimeng_megakernel::ampere::TensorView;

// Model geometry (Qwen2.5-3B)
constexpr int kLayers = 36;
constexpr int kHidden = 2048;
constexpr int kIntermediate = 11008;
constexpr int kQueryHeads = 16;
constexpr int kKVHeads = 2;
constexpr int kQueriesPerKV = kQueryHeads / kKVHeads;
constexpr int kHeadDim = 128;
constexpr int kVocab = 151936;
constexpr int kQueryDim = kQueryHeads * kHeadDim;
constexpr int kKvDim = kKVHeads * kHeadDim;
constexpr int kQkvDim = kQueryDim + 2 * kKvDim;

// Tile & synchronization geometry
constexpr int kTile = 16;
constexpr int kContextBlock = 16;
constexpr int kAttnReductionSize = 4;
constexpr int kQkvBlocksPerHead = kHeadDim / kTile;
constexpr int kQkvTotalBlocks = kQkvDim / kTile;
constexpr int kKBlockStart = kQueryDim / kTile;
constexpr int kVBlockStart = (kQueryDim + kKvDim) / kTile;
constexpr int kDownTotal = kHidden / kTile;

// UpGate signal buckets: 5 full 2048-wide buckets (128 blocks) + 1 tail (48 blocks).
constexpr int kUpGateBucketWidth = 2048;
constexpr int kUpGateOutputBlocks = kIntermediate / kTile;
constexpr int kUpGateBlocksPerBucket = kUpGateBucketWidth / kTile;
constexpr int kUpGateSignalBuckets =
    (kUpGateOutputBlocks + kUpGateBlocksPerBucket - 1) / kUpGateBlocksPerBucket;
constexpr int kUpGateTailWidth = kIntermediate - (kUpGateSignalBuckets - 1) * kUpGateBucketWidth;
constexpr int kUpGateLastBucketBlocks =
    kUpGateOutputBlocks - (kUpGateSignalBuckets - 1) * kUpGateBlocksPerBucket;

static_assert(kQueriesPerKV == 8, "Qwen2.5-3B has GQA ratio 8");
static_assert(kQkvDim == 2560 && kQkvTotalBlocks == 160);
static_assert(kDownTotal == 128);
static_assert(kUpGateSignalBuckets == 6 && kUpGateLastBucketBlocks == 48 && kUpGateTailWidth == 768);
static_assert((kUpGateSignalBuckets - 1) * kUpGateBlocksPerBucket + kUpGateLastBucketBlocks ==
              kUpGateOutputBlocks);

__device__ __forceinline__ int upgate_bucket_expected(int bucket) {
    return (bucket + 1 < kUpGateSignalBuckets) ? kUpGateBlocksPerBucket
                                               : kUpGateLastBucketBlocks;
}

struct Globals {
    const bf16 *embed_tokens;
    int64_t *output_tokens;
    float *argmax_vals;
    int *argmax_idxs;
    unsigned *step_sync;  // Embedding publications, CTA arrivals, completed steps.
    int prompt_len, num_steps;
    TensorView<int, 1, KernelConfig::SM_COUNT, -1, KernelConfig::INSTRUCTION_WIDTH> instructions;
    TensorView<bf16, 1, 1, 1, kHidden> hidden_states;
    TensorView<bf16, 1, 1, 1, kQueryDim> q_post_rope;
    TensorView<bf16, -1, -1, kKVHeads, kHeadDim> k_cache;
    TensorView<bf16, -1, -1, kKVHeads, kHeadDim> v_cache;
    TensorView<bf16, 1, 1, 1, kQueryDim> attn_out;
    TensorView<float, 1, 1, kQueryHeads, -1> attn_lse_intermediates;
    TensorView<float, 1, kQueryHeads, -1, kHeadDim> attn_out_intermediates;
    TensorView<bf16, 1, 1, 1, kIntermediate> silu_out;
    TensorView<bf16, 1, 1, 1, kVocab> logits;
    TensorView<bf16, 1, 1, -1, kHidden> attn_norm_weights;
    TensorView<bf16, 1, -1, kQkvDim, kHidden> qkv_weights;
    TensorView<float, 1, 1, -1, kHeadDim> rope_cos;
    TensorView<float, 1, 1, -1, kHeadDim> rope_sin;
    TensorView<bf16, 1, -1, kQkvTotalBlocks, kTile> qkv_bias;
    TensorView<bf16, 1, -1, kHidden, kQueryDim> o_weights;
    TensorView<bf16, 1, 1, -1, kHidden> mlp_norm_weights;
    TensorView<bf16, 1, -1, kIntermediate, kHidden> up_weights;
    TensorView<bf16, 1, -1, kIntermediate, kHidden> gate_weights;
    TensorView<bf16, 1, -1, kHidden, kIntermediate> down_weights;
    TensorView<bf16, 1, 1, 1, kHidden> lm_head_norm_weights;
    TensorView<bf16, 1, 1, kVocab, kHidden> lm_head_weights;
    TensorView<unsigned, -1, -1, -1, -1> Bar;
    TensorView<int, 1, 1, 1, 3> decode_state;
    int host_position;
    float attn_scale;
    float rms_norm_eps;

    __host__ dim3 grid() const { return dim3(KernelConfig::SM_COUNT); }
    __host__ dim3 block() const { return dim3(KernelConfig::NUM_THREADS); }
    __host__ int dynamic_shared_memory() const { return KernelConfig::DYNAMIC_SHARED_MEMORY; }
};

struct DecodeStep : Globals {
    int pos_id;
    int parity;
    int auto_advance;
    unsigned *active_barriers;

    __device__ __forceinline__ explicit DecodeStep(const Globals &args) : Globals(args) {
        const volatile int *state = decode_state.raw_ptr;
        pos_id = host_position;
        parity = 0;
        auto_advance = 0;
        if (host_position == -1) {
            pos_id = state[0];
            parity = state[1];
            auto_advance = state[2];
        }
        // Runtime ABI and bounds validation.
        // Supports 3D barriers [36, 6, 20] and double-banked 4D
        // barriers [2, 36, 7, 32].
        if (pos_id < 0 || pos_id >= k_cache.depth() ||
            pos_id >= rope_cos.rows() || pos_id >= rope_sin.rows() ||
            attn_lse_intermediates.cols() < QWEN_MAX_PARTIALS ||
            attn_out_intermediates.rows() < QWEN_MAX_PARTIALS ||
            (Bar.batch() != 1 && Bar.batch() != 2) ||
            Bar.depth() < kLayers || Bar.rows() < 6 ||
            Bar.cols() < kQueryHeads + 2 * kKVHeads ||
            unsigned(parity) >= unsigned(Bar.batch()) ||
            unsigned(auto_advance) > 1 ||
            (auto_advance && Bar.batch() != 2)) {
            asm volatile("trap;");
        }
        active_barriers = Bar.raw_ptr + size_t(parity) * Bar.stride<0>();
    }

    __device__ __forceinline__ unsigned *counter(int layer, int row, int slot = 0) const {
        return active_barriers +
               (size_t(layer) * size_t(Bar.rows()) + size_t(row)) * size_t(Bar.cols()) +
               size_t(slot);
    }
};

}  // namespace qwen25
