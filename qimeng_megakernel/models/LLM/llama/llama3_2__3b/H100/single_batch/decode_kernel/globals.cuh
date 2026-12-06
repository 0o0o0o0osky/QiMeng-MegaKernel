#pragma once

#include "include/tensor_view.cuh"
#include "kernel_config.cuh"

// ============================================================================
// globals.cuh: Llama-3.2-3B H100 single-batch Globals ABI and
// DecodeStep device-state snapshot.
// ============================================================================

namespace llama3b {

using qimeng_megakernel::hopper::bf16;
using qimeng_megakernel::hopper::TensorView;

// Llama-3.2-3B architecture geometry.
constexpr int kLayers = 28;
constexpr int kHidden = 3072;
constexpr int kIntermediate = 8192;
constexpr int kQueryHeads = 24;
constexpr int kKVHeads = 8;
constexpr int kQueriesPerKV = kQueryHeads / kKVHeads;  // 3
constexpr int kHeadDim = 128;
constexpr int kVocab = 128256;
constexpr int kQueryDim = kQueryHeads * kHeadDim;                 // 3072
constexpr int kQkvDim = kQueryDim + 2 * kKVHeads * kHeadDim;      // 5120
constexpr int kTile = 16;
constexpr int kTilesPerHead = kHeadDim / kTile;                   // 8
constexpr int kKVBlockSize = 16;
constexpr int kAttnIntermediateCols = 144;
constexpr int kAttnReductionHeads = 4;

// Deterministic 4-way FP32 Split-K DownProj constants (match instruction_defs.py).
constexpr int kDownSplitK = 2048;
constexpr int kDownSplits = kIntermediate / kDownSplitK;          // 4
constexpr int kUpGateBucketTiles = kDownSplitK / kTile;           // 128
constexpr int kDownProjBarrierCount = kHidden / kTile;            // 192
constexpr int kBarrierRows = 7;
constexpr int kBarrierSlots = kQueryHeads + 2 * kKVHeads;         // 40

static_assert(kQueriesPerKV == 3, "Llama-3.2-3B GQA ratio must be 3");
static_assert(kDownSplits == 4 && kUpGateBucketTiles == 128,
              "DownProj split-K constants must match instruction_defs.py");
static_assert(kSMs / kDownSplits + 1 <= kBarrierSlots,
              "DownProj reduction group slots must fit inside kBarrierSlots");

struct Globals {
    // Member order matches mk_kernel.py positional arguments.
    TensorView<int, 1, kSMs, -1, kInstructionWidth> instructions;

    // Activations & scratch workspaces
    TensorView<bf16, 1, 1, 1, kHidden> hidden_states;
    TensorView<bf16, 1, 1, 1, kQueryDim> q_post_rope;
    TensorView<bf16, -1, -1, kKVHeads, kHeadDim> k_cache;
    TensorView<bf16, -1, -1, kKVHeads, kHeadDim> v_cache;
    TensorView<bf16, 1, 1, 1, kQueryDim> attn_out;
    TensorView<float, 1, 1, kQueryHeads, kAttnIntermediateCols> attn_lse_intermediates;
    TensorView<float, 1, kQueryHeads, kAttnIntermediateCols, kHeadDim> attn_out_intermediates;
    TensorView<bf16, 1, 1, 1, kIntermediate> silu_out;
    TensorView<bf16, 1, 1, 1, kVocab> logits;
    TensorView<float, 1, 1, kDownSplits, kHidden> down_partials;

    // Weights & RoPE tables
    TensorView<bf16, 1, 1, -1, kHidden> attn_norm_weights;
    TensorView<bf16, 1, -1, kQkvDim, kHidden> qkv_weights;
    TensorView<float, 1, 1, -1, kHeadDim> rope_cos;
    TensorView<float, 1, 1, -1, kHeadDim> rope_sin;
    TensorView<bf16, 1, -1, kHidden, kQueryDim> o_weights;
    TensorView<bf16, 1, 1, -1, kHidden> mlp_norm_weights;
    TensorView<bf16, 1, -1, kIntermediate, kHidden> up_weights;
    TensorView<bf16, 1, -1, kIntermediate, kHidden> gate_weights;
    TensorView<bf16, 1, -1, kHidden, kIntermediate> down_weights;
    TensorView<bf16, 1, 1, 1, kHidden> lm_head_norm_weights;
    TensorView<bf16, 1, 1, kVocab, kHidden> lm_head_weights;

    // Cross-SM barriers: [1|2, layers, rows >= 7, 40].
    TensorView<unsigned, -1, -1, -1, -1> Bar;

    // GPU-resident decode state: [pos_id, parity, auto_advance].
    TensorView<int, 1, 1, 1, 3> decode_state;
    const bf16 *embed_tokens;
    int64_t *output_tokens;
    float *argmax_vals;
    int *argmax_idxs;
    unsigned *step_sync;
    int prompt_len, num_steps;
    int host_position;
    float attn_scale;
    float rms_norm_eps;

    __host__ dim3 grid() const { return dim3(kSMs); }
    __host__ dim3 block() const { return dim3(kThreads); }
    __host__ int dynamic_shared_memory() const { return kDynamicSharedBytes; }
};

static_assert(sizeof(Globals) < 1800,
              "Globals parameter block must stay well under 2 KiB CONSTANT[0]");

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

}  // namespace llama3b
