#pragma once

#include "include/tensor_view.cuh"
#include "kernel_config.cuh"
#include "model_config.cuh"
#include "instruction_list.cuh"

namespace qwen_moe_mb {

using qimeng_megakernel::hopper::bf16;
using qimeng_megakernel::hopper::TensorView;

struct globals {
    using instruction_t =
        TensorView<int, 1, -1, -1, h100_mb16_config::INSTRUCTION_WIDTH>;
    using barrier_t = TensorView<unsigned, -1, NUM_LAYERS, BARRIER_ROWS, BARRIER_SLOTS>;
    using decode_state_t = TensorView<int, 1, 1, 1, 3>;

    using hidden_t = TensorView<bf16, 1, 1, BATCH_CAPACITY, HIDDEN_DIM>;
    using intermediate_t =
        TensorView<bf16, 1, 1, BATCH_CAPACITY, INTERMEDIATE_DIM>;
    using logits_t = TensorView<bf16, 1, 1, BATCH_CAPACITY, VOCAB_SIZE>;

    // [layer, M tile, K tile, 32 lanes x 8 bf16] is also the pybind
    // shape contract. A row-major weight cannot be consumed as a fragment.
    template <int Layers, int M, int K>
    using packed_weight_t = TensorView<bf16, Layers, M / 16, K / 16, 256>;
    using norm_t = TensorView<bf16, 1, 1, NUM_LAYERS, HIDDEN_DIM>;
    using final_norm_t = TensorView<bf16, 1, 1, 1, HIDDEN_DIM>;
    using rope_t = TensorView<float, 1, 1, -1, HEAD_DIM>;

    // Decode KV is head-major [L,capacity,KVH,S,D], with capacity and KVH flattened.
    // Indexing below reconstructs the logical B/S axes.
    using kv_t =
        TensorView<bf16, NUM_LAYERS, BATCH_CAPACITY * NUM_KV_HEADS, -1, HEAD_DIM>;
    using down_partials_t =
        TensorView<float, 1, DOWN_SPLIT_K, BATCH_CAPACITY, HIDDEN_DIM>;
    using control_i64_t = TensorView<long, 1, 1, 1, -1>;
    using control_u8_t = TensorView<uint8_t, 1, 1, 1, -1>;

    instruction_t instructions;
    hidden_t hidden_states;
    hidden_t q_post_rope;
    kv_t k_cache;
    kv_t v_cache;
    hidden_t attn_out;
    intermediate_t silu_out;
    logits_t logits;
    hidden_t attn_rms_out;
    hidden_t mlp_rms_out;
    hidden_t lm_head_rms_out;
    down_partials_t down_partials;

    norm_t attn_norm_weights;
    packed_weight_t<NUM_LAYERS, QKV_OUT_DIM, HIDDEN_DIM> qkv_weights;
    rope_t rope_cos;
    rope_t rope_sin;
    packed_weight_t<NUM_LAYERS, HIDDEN_DIM, HIDDEN_DIM> o_proj_weights;
    norm_t mlp_norm_weights;
    packed_weight_t<NUM_LAYERS, INTERMEDIATE_DIM, HIDDEN_DIM> shared_expert_up_proj_weights;
    packed_weight_t<NUM_LAYERS, INTERMEDIATE_DIM, HIDDEN_DIM> shared_expert_gate_proj_weights;
    packed_weight_t<NUM_LAYERS, HIDDEN_DIM, INTERMEDIATE_DIM> shared_expert_down_proj_weights;
    final_norm_t lm_head_norm_weights;
    packed_weight_t<1, VOCAB_SIZE, HIDDEN_DIM> lm_head_weights;
    TensorView<bf16, 1, 1, NUM_LAYERS, QKV_OUT_DIM> qkv_bias;
    TensorView<bf16, NUM_LAYERS, 4, HIDDEN_DIM / 16, 256> router_gate_weights;
    TensorView<bf16, NUM_LAYERS * NUM_EXPERTS, 2 * EXPERT_DIM / 16, HIDDEN_DIM / 16, 256> expert_gate_up_proj_weights;
    TensorView<bf16, NUM_LAYERS * NUM_EXPERTS, HIDDEN_DIM / 16, EXPERT_DIM / 16, 256> expert_down_proj_weights;
    TensorView<float, 1, 1, -1, NUM_EXPERTS> router_logits_buf;
    TensorView<float, 1, 1, 1, -1> shared_scale;
    TensorView<int, 1, 1, -1, TOP_K> expert_indices;
    TensorView<float, 1, 1, -1, TOP_K> expert_weights;
    TensorView<int, 1, 1, 1, 1 + NUM_EXPERTS + NUM_EXPERTS * BATCH_CAPACITY> route_table;
    TensorView<bf16, 1, NUM_EXPERTS, BATCH_CAPACITY, EXPERT_DIM> expert_silu_packed;
    TensorView<bf16, 1, -1, TOP_K, HIDDEN_DIM> routed_out_partials;
    TensorView<bf16, 1, 1, BATCH_CAPACITY, HIDDEN_DIM> shared_out;
    barrier_t Bar;
    decode_state_t decode_state;
    int host_position;

    TensorView<bf16, 1, 1, VOCAB_SIZE, HIDDEN_DIM> embed_tokens;
    int64_t *output_tokens;
    float *argmax_vals;
    int *argmax_idxs;
    unsigned *step_sync;
    int out_stride, prompt_len, num_steps;

    control_i64_t position_ids;
    control_u8_t active_mask;
    int batch_size;
    int max_seq_len;
    float attn_scale;
    float rms_norm_eps;

    __host__ dim3 grid() const { return dim3(H100_SM_COUNT); }
    __host__ dim3 block() const { return dim3(h100_mb16_config::NUM_THREADS); }
    __host__ int dynamic_shared_memory() const {
        return h100_mb16_config::DYNAMIC_SHARED_MEMORY;
    }

    __device__ inline bool row_active(int b) const {
        return b >= 0 && b < batch_size && active_mask.raw_ptr[b] != 0;
    }
    __device__ inline long position(int b) const {
        return position_ids.raw_ptr[b];
    }
    __device__ inline long kv_index(int layer, int b, int pos, int head,
                                    int d) const {
        return ((((long)layer * BATCH_CAPACITY + b) * NUM_KV_HEADS + head) *
                max_seq_len + pos) * HEAD_DIM + d;
    }
};

// Each CTA snapshots the launch's position and barrier bank exactly once. In
// the autonomous full schedule all 132 SMs contribute to layer-0 QKV and
// the final MoE stage before LM head runs, so CTA 0 cannot advance ahead of reads.
struct decode_step : globals {
    int pos_id, parity, auto_advance;
    unsigned *active_barriers;

    __device__ __forceinline__ explicit decode_step(const globals &args) : globals(args) {
        const volatile int *state = decode_state.raw_ptr;
        pos_id = host_position;
        parity = 0;
        auto_advance = 0;
        if (host_position == -1) {
            pos_id = state[0];
            parity = state[1];
            auto_advance = state[2];
        }
        if ((Bar.batch() != 1 && Bar.batch() != 2) ||
            unsigned(parity) >= unsigned(Bar.batch()) ||
            unsigned(auto_advance) > 1 ||
            (auto_advance && Bar.batch() != 2) ||
            (host_position == -1 &&
             (pos_id < 0 || pos_id >= max_seq_len ||
              pos_id >= rope_cos.rows() || pos_id >= rope_sin.rows())))
            asm volatile("trap;");
        active_barriers = Bar.raw_ptr + size_t(parity) * Bar.stride<0>();
    }
};

}  // namespace qwen_moe_mb
