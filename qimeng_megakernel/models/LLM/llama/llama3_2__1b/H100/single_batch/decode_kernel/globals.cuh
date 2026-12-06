#pragma once

#include "include/tensor_view.cuh"
#include "kernel_config.cuh"

// ============================================================================
// globals.cuh: Llama-3.2-1B H100 single-batch Globals ABI and
// DecodeStep device-state snapshot.
// ============================================================================

namespace llama1b {

using qimeng_megakernel::hopper::bf16;
using qimeng_megakernel::hopper::TensorView;

// Llama-3.2-1B architecture geometry.
constexpr int kLayers = 16;
constexpr int kHidden = 2048;
constexpr int kIntermediate = 8192;
constexpr int kQueryHeads = 32;
constexpr int kKVHeads = 8;
constexpr int kQueriesPerKV = kQueryHeads / kKVHeads;             // 4
constexpr int kHeadDim = 64;
constexpr int kVocab = 128256;
constexpr int kQueryDim = kQueryHeads * kHeadDim;                 // 2048
constexpr int kQkvDim = kQueryDim + 2 * kKVHeads * kHeadDim;      // 3072
constexpr int kTile = 16;
constexpr int kTilesPerHead = kHeadDim / kTile;                   // 4
constexpr int kKVBlockSize = 16;
constexpr int kAttnReductionHeads = 4;

// UpGate bucketed signaling & Full-K DownProj constants (match instruction_defs.py).
constexpr int kUpGateBucketSize = 2048;
constexpr int kUpGateBuckets = kIntermediate / kUpGateBucketSize; // 4
constexpr int kUpGateBucketTiles = kUpGateBucketSize / kTile;     // 128
constexpr int kDownProjBarrierCount = kHidden / kTile;            // 128
constexpr int kBarrierRows = 7;
constexpr int kBarrierSlots = kQueryHeads + 2 * kKVHeads;         // 48

static_assert(kQueriesPerKV == 4, "Llama-3.2-1B GQA ratio must be 4");
static_assert(kIntermediate % kUpGateBucketSize == 0 &&
                  kUpGateBuckets == 4 && kUpGateBucketTiles == 128,
              "UpGate bucket constants must match instruction_defs.py");
static_assert(kHidden % kTile == 0 && kUpGateBuckets <= kBarrierSlots,
              "Barrier geometry mismatch");

struct GreedyDecode {
    const bf16 *embed_tokens;
    int64_t *output_tokens;
    float *argmax_vals;
    int *argmax_idxs;
    unsigned *step_sync;
    int prompt_len;
    int num_steps;
};

struct Globals {
    // Member order matches mk_kernel.py positional arguments.
    TensorView<int, 1, kSMs, -1, kInstructionWidth> instructions;

    // Activations & scratch workspaces
    TensorView<bf16, 1, 1, 1, kHidden> hidden_states;
    TensorView<bf16, 1, 1, 1, kQueryDim> q_post_rope;
    TensorView<bf16, -1, -1, kKVHeads, kHeadDim> k_cache;
    TensorView<bf16, -1, -1, kKVHeads, kHeadDim> v_cache;
    TensorView<bf16, 1, 1, 1, kQueryDim> attn_out;
    TensorView<float, 1, 1, kQueryHeads, -1> attn_lse_intermediates;
    TensorView<float, 1, kQueryHeads, -1, kHeadDim> attn_out_intermediates;
    TensorView<bf16, 1, 1, 1, kIntermediate> silu_out;
    TensorView<bf16, 1, 1, 1, kVocab> logits;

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

    // Cross-SM barriers: [1|2, layers, rows >= 7, 48].
    TensorView<unsigned, -1, -1, -1, -1> Bar;

    // GPU-resident decode state: [pos_id, parity, auto_advance].
    TensorView<int, 1, 1, 1, 3> decode_state;
    int host_position;
    float attn_scale;
    float rms_norm_eps;
    GreedyDecode greedy;
    bool request_attention;

    __host__ dim3 grid() const { return dim3(kSMs); }
    __host__ dim3 block() const { return dim3(kThreads); }
    __host__ int dynamic_shared_memory() const { return kDynamicSharedBytes; }
};

static_assert(sizeof(Globals) < 1800,
              "Globals parameter block must stay well under 2 KiB CONSTANT[0]");

// Per-CTA decode state. The launch arguments stay in parameter memory.
struct DecodeStep {
    const Globals &args;
    int pos_id;
    int parity;
    int auto_advance;
    unsigned *active_barriers;
    const bf16 *embedding = nullptr;

    __device__ __forceinline__ explicit DecodeStep(const Globals &launch_args) : args(launch_args) {
        const volatile int *state = args.decode_state.raw_ptr;
        pos_id = args.host_position;
        parity = 0;
        auto_advance = 0;
        if (args.host_position == -1) {
            pos_id = state[0];
            parity = state[1];
            auto_advance = state[2];
        }
        if (pos_id < 0 || pos_id >= args.k_cache.depth() ||
            pos_id >= args.rope_cos.rows() || pos_id >= args.rope_sin.rows() ||
            args.attn_lse_intermediates.cols() < kMaxPartials ||
            args.attn_out_intermediates.rows() != args.attn_lse_intermediates.cols() ||
            (args.Bar.batch() != 1 && args.Bar.batch() != 2) ||
            args.Bar.depth() < kLayers || args.Bar.rows() < kBarrierRows ||
            args.Bar.cols() < kBarrierSlots ||
            unsigned(parity) >= unsigned(args.Bar.batch()) ||
            unsigned(auto_advance) > 1 ||
            (auto_advance && args.Bar.batch() != 2)) {
            asm volatile("trap;");
        }
        active_barriers = args.Bar.raw_ptr + size_t(parity) * args.Bar.stride<0>();
    }

    __device__ __forceinline__ void set_embedding(int step) {
        const int64_t token = args.greedy.output_tokens[args.greedy.prompt_len + step];
        if (token < 0 || token >= kVocab) {
            asm volatile("trap;");
        }
        embedding = args.greedy.embed_tokens + size_t(token) * kHidden;
    }

    __device__ __forceinline__ void advance() {
        ++pos_id;
        parity ^= 1;
        active_barriers = args.Bar.raw_ptr + size_t(parity) * args.Bar.stride<0>();
    }

    __device__ __forceinline__ int num_partials() const {
        const int kv_len = pos_id + 1;
        // The request kernel's cached attention can finish short contexts in one CTA per KV head.
        constexpr int kDirectAttentionLimit = 384;
        if (args.request_attention && kv_len <= kDirectAttentionLimit) {
            return 1;
        }
        return select_num_partials(kv_len);
    }

    __device__ __forceinline__ const bf16 *residual_input(int layer) const {
        return layer == 0 && embedding != nullptr ? embedding : args.hidden_states.raw_ptr;
    }

    __device__ __forceinline__ unsigned *counter(int layer, int row, int slot = 0) const {
        return active_barriers +
               (size_t(layer) * size_t(args.Bar.rows()) + size_t(row)) * size_t(args.Bar.cols()) +
               size_t(slot);
    }
};

}  // namespace llama1b
