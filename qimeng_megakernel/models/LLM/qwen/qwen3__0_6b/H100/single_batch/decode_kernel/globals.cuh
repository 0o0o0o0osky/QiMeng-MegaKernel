#pragma once

#include "include/tensor_view.cuh"
#include "kernel_config.cuh"

namespace qwen {

using qimeng_megakernel::hopper::bf16;
using qimeng_megakernel::hopper::TensorView;

constexpr int kKVHeads = 8;
constexpr int kQueriesPerKV = 2;
constexpr int kQueryHeads = kKVHeads * kQueriesPerKV;
constexpr int kHeadDim = 128;
constexpr int kAttnIntermediateCols = 144;
constexpr int kVocab = 151936;
constexpr int kHidden = 1024;
constexpr int kIntermediate = 3072;
constexpr int kQuery = kQueryHeads * kHeadDim;
constexpr int kQkv = kQuery + 2 * kKVHeads * kHeadDim;
constexpr int kLayers = 28;
constexpr int kTile = 16;
constexpr int kOTile = 8;
constexpr int kDownTile = 8;
constexpr int kDownTotal = kHidden / kDownTile;

template <typename T, int B, int D, int R, int C>
using Tensor = TensorView<T, B, D, R, C>;

// Tensor layouts are validated by the C++ pybind launcher when constructing views.
struct Globals {
    Tensor<int, 1, kSMs, -1, kInstructionWidth> instructions;
    Tensor<bf16, 1, 1, 1, kHidden> hidden_states;
    Tensor<bf16, 1, 1, 1, kQkv> qkv_raw;
    Tensor<bf16, 1, 1, 1, kQuery> q_post_rope;
    Tensor<bf16, -1, -1, kKVHeads, kHeadDim> k_cache, v_cache;
    Tensor<bf16, 1, 1, 1, kQuery> attn_out;
    Tensor<float, 1, 1, kQueryHeads, kAttnIntermediateCols> attn_lse_intermediates;
    Tensor<float, 1, kQueryHeads, kAttnIntermediateCols, kHeadDim> attn_out_intermediates;
    Tensor<bf16, 1, 1, 1, kIntermediate> silu_out;
    Tensor<bf16, 1, 1, 1, kVocab> logits;
    Tensor<bf16, 1, 1, -1, kHidden> attn_norm_weights;
    Tensor<bf16, 1, 1, -1, kHeadDim> q_norm_weights, k_norm_weights;
    Tensor<bf16, 1, -1, kQkv, kHidden> qkv_weights;
    Tensor<float, 1, 1, -1, kHeadDim> rope_cos, rope_sin;
    Tensor<bf16, 1, -1, kHidden, kQuery> o_weights;
    Tensor<bf16, 1, 1, -1, kHidden> mlp_norm_weights;
    Tensor<bf16, 1, -1, kIntermediate, kHidden> up_weights, gate_weights;
    Tensor<bf16, 1, -1, kHidden, kIntermediate> down_weights;
    Tensor<bf16, 1, 1, 1, kHidden> lm_head_norm_weights;
    Tensor<bf16, 1, 1, kVocab, kHidden> lm_head_weights;
    Tensor<unsigned, -1, -1, -1, -1> Bar;
    Tensor<int, 1, 1, 1, 3> decode_state;
    const bf16 *embed_tokens;
    int64_t *output_tokens;
    float *argmax_vals;
    int *argmax_idxs;
    unsigned *step_sync;
    int prompt_len, num_steps;
    int host_position;
    float attn_scale, rms_norm_eps;

    __host__ int dynamic_shared_memory() const { return kDynamicSharedBytes; }
    __host__ dim3 grid() const { return dim3(kSMs); }
    __host__ dim3 block() const { return dim3(kThreads); }
};

// Each CTA snapshots the launch's sequence position and bank exactly once. In
// the autonomous full schedule every CTA contributes layer-0 QKV before the
// final LM head can complete, so CTA 0 cannot advance ahead of a snapshot.
struct DecodeStep : Globals {
    int pos_id, parity, auto_advance;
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
        if (pos_id < 0 || pos_id >= k_cache.depth() || pos_id >= rope_cos.rows() ||
            pos_id >= rope_sin.rows() || (Bar.batch() != 1 && Bar.batch() != 2) ||
            Bar.depth() < kLayers || Bar.rows() < 7 || Bar.cols() < kQueryHeads + 2 * kKVHeads ||
            unsigned(parity) >= unsigned(Bar.batch()) || unsigned(auto_advance) > 1 ||
            (auto_advance && Bar.batch() != 2))
            asm volatile("trap;");
        active_barriers = Bar.raw_ptr + size_t(parity) * Bar.stride<0>();
    }
};

} // namespace qwen
