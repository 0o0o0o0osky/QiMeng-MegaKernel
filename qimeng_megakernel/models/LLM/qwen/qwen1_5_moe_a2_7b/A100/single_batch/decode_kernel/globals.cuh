#pragma once

#include "include/tensor_view.cuh"
#include "kernel_config.cuh"

// ============================================================================
// globals.cuh: SM80 Globals ABI and DecodeStep device-state snapshot for
// Qwen1.5-MoE-A2.7B A100 single-batch persistent decode.
//
// Member order matches `mk.cu::launch_mk` and `decode_schedule/mk_kernel.py`.
// ============================================================================

namespace qwen_moe {

using qimeng_megakernel::ampere::bf16;
using qimeng_megakernel::ampere::TensorView;

constexpr int kLayers = 24;
constexpr int kHidden = 2048;
constexpr int kHeadDim = 128;
constexpr int kQueryHeads = 16;
constexpr int kKVHeads = 16;  // MHA: GQA group == 1
constexpr int kQueriesPerKV = kQueryHeads / kKVHeads;
constexpr int kQkvDim = (kQueryHeads + 2 * kKVHeads) * kHeadDim;  // 6144
constexpr int kVocab = 151936;
constexpr int kNumExperts = 60;
constexpr int kExpertsPerTok = 4;
constexpr int kMoeIntermediate = 1408;
constexpr int kSharedIntermediate = 5632;
constexpr int kSplitKShared = 1408;
constexpr int kSharedSplitK = kSharedIntermediate / kSplitKShared;  // 4
constexpr int kExpertFlatRows = kLayers * kNumExperts;              // 1440
constexpr int kTile = 16;
constexpr int kHiddenBlocks = kHidden / kTile;                      // 128
constexpr int kQkvBlocks = kQkvDim / kTile;                         // 384
constexpr int kBlocksPerHead = kHeadDim / kTile;                    // 8
constexpr int kSharedUpGateBlocks = kSharedIntermediate / kTile;    // 352
constexpr int kMoeIntermediateBlocks = kMoeIntermediate / kTile;    // 88
constexpr int kRoutedUpGateBlocks = kExpertsPerTok * kMoeIntermediateBlocks;  // 352
constexpr int kVocabBlocks = (kVocab + kTile - 1) / kTile;          // 9496
constexpr int kBarrierRows = 15;
constexpr int kBarrierSlots = 128;
constexpr int kNumPartials = 6;

static_assert(kQueryHeads == kKVHeads, "Qwen1.5-MoE is MHA (GQA ratio == 1)");
static_assert(kSharedIntermediate == 4 * kSplitKShared,
              "Shared expert down-proj uses 4 split-K segments of 1408");
static_assert(QWEN_MOE_MAX_PARTIALS == kNumPartials,
              "SplitKV policy max partials must match kernel kNumPartials");

template <typename T, int B, int D, int R, int C>
using Tensor = TensorView<T, B, D, R, C>;

struct Globals {
    const bf16 *embed_tokens;
    int64_t *output_tokens;
    float *argmax_vals;
    int *argmax_idxs;
    unsigned *step_sync;  // Embedding publications, CTA arrivals, completed steps.
    int prompt_len, num_steps;
    // #1 instruction table: [108, slots, 32] int32
    Tensor<int, 1, kSMs, -1, kInstructionWidth> instructions;

    // #2..#17 activation buffers
    Tensor<bf16, 1, 1, 1, kHidden> hidden_states;
    Tensor<bf16, 1, 1, 1, kHidden> normed_hidden_states;
    Tensor<bf16, 1, 1, 1, kHidden> q_post_rope;
    Tensor<bf16, -1, -1, kKVHeads, kHeadDim> k_cache;
    Tensor<bf16, -1, -1, kKVHeads, kHeadDim> v_cache;
    Tensor<bf16, 1, 1, 1, kHidden> attn_out;
    Tensor<float, 1, 1, kQueryHeads, -1> attn_lse_intermediates;
    Tensor<float, 1, kQueryHeads, -1, kHeadDim> attn_out_intermediates;
    Tensor<bf16, 1, 1, 1, kSharedIntermediate> shared_expert_silu_out;
    Tensor<float, 1, 1, kSharedSplitK, kHidden> shared_out_partials;
    Tensor<bf16, 1, 1, kExpertsPerTok, kMoeIntermediate> routed_silu_buffer;
    Tensor<float, 1, 1, kExpertsPerTok, kHidden> routed_out_partials;
    Tensor<float, 1, 1, 1, kNumExperts> router_logits_buf;
    Tensor<int64_t, 1, 1, 1, kExpertsPerTok> expert_indices;
    Tensor<float, 1, 1, 1, kExpertsPerTok> expert_weights;
    Tensor<bf16, 1, 1, 1, kVocab> logits;

    // #18..#33 weights
    Tensor<bf16, 1, 1, -1, kHidden> attn_norm_weights;
    Tensor<bf16, 1, -1, kQkvDim, kHidden> qkv_weights;
    Tensor<bf16, 1, 1, -1, kQkvDim> qkv_bias;
    Tensor<float, 1, 1, -1, kHeadDim> rope_cos;
    Tensor<float, 1, 1, -1, kHeadDim> rope_sin;
    Tensor<bf16, 1, -1, kHidden, kHidden> o_proj_weights;
    Tensor<bf16, 1, 1, -1, kHidden> mlp_norm_weights;
    Tensor<bf16, 1, -1, kSharedIntermediate, kHidden> shared_expert_gate_proj_weights;
    Tensor<bf16, 1, -1, kSharedIntermediate, kHidden> shared_expert_up_proj_weights;
    Tensor<bf16, 1, -1, kHidden, kSharedIntermediate> shared_expert_down_proj_weights;
    Tensor<bf16, 1, 1, -1, kHidden> shared_expert_gate_weights;
    Tensor<bf16, 1, -1, kNumExperts, kHidden> router_weights;
    Tensor<bf16, 1, -1, 2 * kMoeIntermediate, kHidden> expert_gate_up_proj_weights_flat;
    Tensor<bf16, 1, -1, kHidden, kMoeIntermediate> expert_down_proj_weights_flat;
    Tensor<bf16, 1, 1, 1, kHidden> lm_head_norm_weights;
    Tensor<bf16, 1, 1, kVocab, kHidden> lm_head_weights;

    // #34..#38 sync + scalars
    Tensor<unsigned, -1, -1, -1, -1> Bar;
    Tensor<int, 1, 1, 1, 3> decode_state;
    int host_position;
    float attn_scale;
    float rms_norm_eps;

    __host__ dim3 grid() const { return dim3(kSMs); }
    __host__ dim3 block() const { return dim3(kThreads); }
    __host__ int dynamic_shared_memory() const { return kDynamicSharedBytes; }
};

// Per-CTA immutable snapshot of device decode state at kernel entry.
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
        if (pos_id < 0 || pos_id >= k_cache.depth() ||
            pos_id >= rope_cos.rows() || pos_id >= rope_sin.rows() ||
            attn_lse_intermediates.cols() < kNumPartials ||
            attn_out_intermediates.rows() != attn_lse_intermediates.cols() ||
            (Bar.batch() != 1 && Bar.batch() != 2) ||
            Bar.depth() < kLayers || Bar.rows() < kBarrierRows ||
            Bar.cols() < kBarrierSlots ||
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

}  // namespace qwen_moe
