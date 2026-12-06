#include <algorithm>
#include <cstdint>
#include <optional>

#include <megakernel/common/executor.cuh>
#include <megakernel/common/torch_helpers.cuh>

#include "rms_qkv_gemm_rope.cu"
#include "decode_attention.cu"
#include "oproj_gemm_residual.cu"
#include "rms_upgate_gemm_silu.cu"
#include "shared_down_proj.cu"
#include "router.cu"
#include "routed_experts.cu"
#include "moe_combine.cu"
#include "rms_lmhead_gemm.cu"

#ifndef MK_MODULE_NAME
#define MK_MODULE_NAME qimeng_qwen1_5_moe_a2_7b_h100_multi_batch_kernel
#endif

namespace qwen_moe_mb {

template <class Config, class Globals, template<class, class> class Op,
          template<class, class> class... Rest>
__device__ __forceinline__ int dispatch_op(int opcode, const Globals &g,
        const int *ins, unsigned char *scratch) {
    if (opcode == Op<Config, Globals>::opcode)
        return Op<Config, Globals>::run(g, ins, scratch);
    if constexpr (sizeof...(Rest) > 0)
        return dispatch_op<Config, Globals, Rest...>(opcode, g, ins, scratch);
    asm volatile("trap;");
    return 0;
}

using Config = h100_mb16_config;
constexpr int FULL_QUEUE_SLOTS = NUM_LAYERS * 11 + 1;

template <bool Greedy>
struct kernel_step : decode_step {
    using decode_step::decode_step;
    static constexpr bool fused_greedy = Greedy;
};

template <class Step>
__device__ __forceinline__ void run_queue(const Step &g, int step) {
    constexpr size_t ALIGNMENT = 1024;
    constexpr int CHUNK = Step::fused_greedy ? FULL_QUEUE_SLOTS : 128;
    constexpr int FIELDS = 12;
    constexpr int WIDTH = Config::INSTRUCTION_WIDTH;
    constexpr size_t projection_bytes =
        sizeof(projection::projection_scratch<Config::NUM_THREADS, BATCH_CAPACITY>);
    constexpr size_t attention_bytes = sizeof(decode_attention<Config, decode_step>::scratchpad);
    constexpr size_t scratch_bytes = std::max(projection_bytes, attention_bytes);
    constexpr size_t QUEUE_OFFSET = (scratch_bytes + ALIGNMENT - 1) / ALIGNMENT * ALIGNMENT;
    static_assert(FIELDS <= WIDTH);
    static_assert(ALIGNMENT + QUEUE_OFFSET + CHUNK * FIELDS * sizeof(int) <= Config::DYNAMIC_SHARED_MEMORY);

    extern __shared__ __align__(128) unsigned char raw_smem[];
    const uintptr_t raw = reinterpret_cast<uintptr_t>(raw_smem);
    auto *scratch = reinterpret_cast<unsigned char *>((raw + ALIGNMENT - 1) & ~(ALIGNMENT - 1));
    const int queues = Step::fused_greedy ? CHUNK : g.instructions.rows();
    const int *queue = g.instructions.raw_ptr + blockIdx.x * queues * WIDTH;
    int *local_queue = reinterpret_cast<int *>(scratch + QUEUE_OFFSET);
    for (int base = 0; base < queues; base += CHUNK) {
        const int count = min(CHUNK, queues - base);
        // The complete greedy queue stays resident across token steps.
        if (!Step::fused_greedy || step == 0) {
            __syncthreads();
            megakernel::stage_instruction_chunk<WIDTH, FIELDS, Config::NUM_THREADS>(
                local_queue, queue + base * WIDTH, count);
        }
        __syncthreads();
        for (int slot = 0; slot < count; ++slot) {
            const int *ins = local_queue + slot * FIELDS;
            const int op = ins[0];
            if (!op) continue;
            const int stride = ins[4];
            if (stride <= 0) asm volatile("trap;");
            const int dep_expected = ins[7];
            if (dep_expected > 0) {
                await_count(counter(g, ins[5], ins[6], ins[8]), dep_expected);
            }
            const int completed = dispatch_op<Config, Step, rms_qkv_gemm_rope,
                decode_attention, oproj_gemm_residual, rms_upgate_gemm_silu,
                shared_down_proj, router_projection, router_topk, group_experts,
                routed_upgate, routed_down, moe_combine, rms_lmhead_gemm>(op, g, ins, scratch);
            if (completed)
                publish_count(counter(g, ins[1], ins[9], ins[10]), completed);
        }
    }
}

template <bool Greedy>
__global__ __launch_bounds__(Config::NUM_THREADS, 1) void decode(const __grid_constant__ globals args) {
    kernel_step<Greedy> g(args);
    const bool advance_state = blockIdx.x == 0 && g.auto_advance;
    if constexpr (Greedy) {
        if (!g.auto_advance || g.num_steps > g.max_seq_len - g.pos_id)
            asm volatile("trap;");
        // The layer-0 embed barrier orders initialization before any step waiter.
        if (blockIdx.x == 0 && threadIdx.x == 0)
            *g.step_sync = 0;
    }
    const int steps = Greedy ? g.num_steps : 1;
    for (int step = 0; step < steps; ++step) {
        if constexpr (Greedy) {
            if (blockIdx.x < g.batch_size) {
                const int64_t tok = g.output_tokens[size_t(blockIdx.x) * g.out_stride + g.prompt_len + step];
                megakernel::embed_copy_row<HIDDEN_DIM, Config::NUM_THREADS>(
                    g.hidden_states.raw_ptr + blockIdx.x * HIDDEN_DIM, g.embed_tokens.raw_ptr, tok);
                publish_count(counter(g, 0, BAR_RMS_LMHEAD, BAR_EMBED), 1);
            }
        }
        run_queue(g, step);
        if (advance_state) {
            if constexpr (Greedy) {
                await_count(counter(g, 0, BAR_RMS_LMHEAD, BAR_LMHEAD_DONE), H100_SM_COUNT);
                for (int b = threadIdx.x / 32; b < g.batch_size; b += Config::NUM_THREADS / 32) {
                    const int token = megakernel::final_argmax_reduce_row<H100_SM_COUNT>(
                        g.argmax_vals + b, g.argmax_idxs + b, BATCH_CAPACITY);
                    if (threadIdx.x % 32 == 0)
                        g.output_tokens[size_t(b) * g.out_stride + g.prompt_len + step + 1] =
                            g.row_active(b) ? token : 0;
                }
            }
            if (threadIdx.x == 0) {
                g.decode_state.raw_ptr[0] = g.pos_id + 1;
                g.decode_state.raw_ptr[1] = g.parity ^ 1;
            }
            if (threadIdx.x < g.batch_size && g.row_active(threadIdx.x))
                g.position_ids.raw_ptr[threadIdx.x] = g.position(threadIdx.x) + 1;
            if constexpr (Greedy)
                megakernel::publish_step_done(g.step_sync, step + 1);
        }
        if constexpr (Greedy) {
            megakernel::await_count(g.step_sync, step + 1);
            ++g.pos_id;
            g.parity ^= 1;
            g.active_barriers = g.Bar.raw_ptr + size_t(g.parity) * g.Bar.template stride<0>();
        }
    }
}

using megakernel::make_view;

static void launch_mk(
        const torch::Tensor &instructions,
        const torch::Tensor &hidden_states,
        const torch::Tensor &q_post_rope,
        const torch::Tensor &k_cache,
        const torch::Tensor &v_cache,
        const torch::Tensor &attn_out,
        const torch::Tensor &silu_out,
        const torch::Tensor &logits,
        const torch::Tensor &attn_rms_out,
        const torch::Tensor &mlp_rms_out,
        const torch::Tensor &lm_head_rms_out,
        const torch::Tensor &down_partials,
        const torch::Tensor &attn_norm_weights,
        const torch::Tensor &qkv_weights,
        const torch::Tensor &rope_cos,
        const torch::Tensor &rope_sin,
        const torch::Tensor &o_proj_weights,
        const torch::Tensor &mlp_norm_weights,
        const torch::Tensor &shared_expert_up_proj_weights,
        const torch::Tensor &shared_expert_gate_proj_weights,
        const torch::Tensor &shared_expert_down_proj_weights,
        const torch::Tensor &lm_head_norm_weights,
        const torch::Tensor &lm_head_weights,
        const torch::Tensor &qkv_bias,
        const torch::Tensor &router_gate_weights,
        const torch::Tensor &expert_gate_up_proj_weights,
        const torch::Tensor &expert_down_proj_weights,
        const torch::Tensor &router_logits_buf,
        const torch::Tensor &shared_scale,
        const torch::Tensor &expert_indices,
        const torch::Tensor &expert_weights,
        const torch::Tensor &route_table,
        const torch::Tensor &expert_silu_packed,
        const torch::Tensor &routed_out_partials,
        const torch::Tensor &shared_out,
        const torch::Tensor &Bar,
        const torch::Tensor &decode_state,
        int host_position,
        const torch::Tensor &position_ids,
        const torch::Tensor &active_mask,
        int batch_size,
        int max_seq_len,
        float attn_scale,
        float rms_norm_eps,
        py::object stream_obj = py::none(),
        std::optional<torch::Tensor> embed_tokens = {},
        std::optional<torch::Tensor> output_tokens = {},
        std::optional<torch::Tensor> argmax_vals = {},
        std::optional<torch::Tensor> argmax_idxs = {},
        std::optional<torch::Tensor> step_sync = {},
        int prompt_len = 0, int num_steps = 0) {
    TORCH_CHECK(instructions.is_cuda(), "instructions must be a CUDA tensor");
    const int dev = instructions.get_device();
    static constexpr int kMaxDevices = 16;
    TORCH_CHECK(dev >= 0 && dev < kMaxDevices, "CUDA device index out of range");
    c10::cuda::CUDAGuard device_guard(dev);

    globals g{};
    g.instructions = make_view<int, 1, -1, -1, Config::INSTRUCTION_WIDTH>(
        instructions, "instructions", dev);
    g.hidden_states = make_view<bf16, 1, 1, BATCH_CAPACITY, HIDDEN_DIM>(
        hidden_states, "hidden_states", dev);
    g.q_post_rope = make_view<bf16, 1, 1, BATCH_CAPACITY, HIDDEN_DIM>(
        q_post_rope, "q_post_rope", dev);
    g.k_cache = make_view<bf16, NUM_LAYERS, BATCH_CAPACITY * NUM_KV_HEADS, -1, HEAD_DIM>(
        k_cache, "k_cache", dev);
    g.v_cache = make_view<bf16, NUM_LAYERS, BATCH_CAPACITY * NUM_KV_HEADS, -1, HEAD_DIM>(
        v_cache, "v_cache", dev);
    g.attn_out = make_view<bf16, 1, 1, BATCH_CAPACITY, HIDDEN_DIM>(
        attn_out, "attn_out", dev);
    g.silu_out = make_view<bf16, 1, 1, BATCH_CAPACITY, INTERMEDIATE_DIM>(
        silu_out, "silu_out", dev);
    g.logits = make_view<bf16, 1, 1, BATCH_CAPACITY, VOCAB_SIZE>(
        logits, "logits", dev);
    g.attn_rms_out = make_view<bf16, 1, 1, BATCH_CAPACITY, HIDDEN_DIM>(
        attn_rms_out, "attn_rms_out", dev);
    g.mlp_rms_out = make_view<bf16, 1, 1, BATCH_CAPACITY, HIDDEN_DIM>(
        mlp_rms_out, "mlp_rms_out", dev);
    g.lm_head_rms_out = make_view<bf16, 1, 1, BATCH_CAPACITY, HIDDEN_DIM>(
        lm_head_rms_out, "lm_head_rms_out", dev);
    g.down_partials = make_view<float, 1, DOWN_SPLIT_K, BATCH_CAPACITY, HIDDEN_DIM>(
        down_partials, "down_partials", dev);
    g.attn_norm_weights = make_view<bf16, 1, 1, NUM_LAYERS, HIDDEN_DIM>(
        attn_norm_weights, "attn_norm_weights", dev);
    g.qkv_weights = make_view<bf16, NUM_LAYERS, QKV_OUT_DIM / 16, HIDDEN_DIM / 16, 256>(
        qkv_weights, "qkv_weights", dev);
    g.rope_cos = make_view<float, 1, 1, -1, HEAD_DIM>(rope_cos, "rope_cos", dev);
    g.rope_sin = make_view<float, 1, 1, -1, HEAD_DIM>(rope_sin, "rope_sin", dev);
    g.o_proj_weights = make_view<bf16, NUM_LAYERS, HIDDEN_DIM / 16, HIDDEN_DIM / 16, 256>(
        o_proj_weights, "o_proj_weights", dev);
    g.mlp_norm_weights = make_view<bf16, 1, 1, NUM_LAYERS, HIDDEN_DIM>(
        mlp_norm_weights, "mlp_norm_weights", dev);
    g.shared_expert_up_proj_weights = make_view<bf16, NUM_LAYERS, INTERMEDIATE_DIM / 16, HIDDEN_DIM / 16, 256>(
        shared_expert_up_proj_weights, "shared_expert_up_proj_weights", dev);
    g.shared_expert_gate_proj_weights = make_view<bf16, NUM_LAYERS, INTERMEDIATE_DIM / 16, HIDDEN_DIM / 16, 256>(
        shared_expert_gate_proj_weights, "shared_expert_gate_proj_weights", dev);
    g.shared_expert_down_proj_weights = make_view<bf16, NUM_LAYERS, HIDDEN_DIM / 16, INTERMEDIATE_DIM / 16, 256>(
        shared_expert_down_proj_weights, "shared_expert_down_proj_weights", dev);
    g.lm_head_norm_weights = make_view<bf16, 1, 1, 1, HIDDEN_DIM>(
        lm_head_norm_weights, "lm_head_norm_weights", dev);
    g.lm_head_weights = make_view<bf16, 1, VOCAB_SIZE / 16, HIDDEN_DIM / 16, 256>(
        lm_head_weights, "lm_head_weights", dev);
    g.qkv_bias = make_view<bf16, 1, 1, NUM_LAYERS, QKV_OUT_DIM>(
        qkv_bias, "qkv_bias", dev);
    g.router_gate_weights = make_view<bf16, NUM_LAYERS, 4, HIDDEN_DIM / 16, 256>(
        router_gate_weights, "router_gate_weights", dev);
    g.expert_gate_up_proj_weights = make_view<bf16, NUM_LAYERS * NUM_EXPERTS, 2 * EXPERT_DIM / 16, HIDDEN_DIM / 16, 256>(
        expert_gate_up_proj_weights, "expert_gate_up_proj_weights", dev);
    g.expert_down_proj_weights = make_view<bf16, NUM_LAYERS * NUM_EXPERTS, HIDDEN_DIM / 16, EXPERT_DIM / 16, 256>(
        expert_down_proj_weights, "expert_down_proj_weights", dev);
    g.router_logits_buf = make_view<float, 1, 1, -1, NUM_EXPERTS>(
        router_logits_buf, "router_logits_buf", dev);
    g.shared_scale = make_view<float, 1, 1, 1, -1>(
        shared_scale, "shared_scale", dev);
    g.expert_indices = make_view<int, 1, 1, -1, TOP_K>(
        expert_indices, "expert_indices", dev);
    g.expert_weights = make_view<float, 1, 1, -1, TOP_K>(
        expert_weights, "expert_weights", dev);
    g.route_table = make_view<int, 1, 1, 1, 1 + NUM_EXPERTS + NUM_EXPERTS * BATCH_CAPACITY>(
        route_table, "route_table", dev);
    g.expert_silu_packed = make_view<bf16, 1, NUM_EXPERTS, BATCH_CAPACITY, EXPERT_DIM>(
        expert_silu_packed, "expert_silu_packed", dev);
    g.routed_out_partials = make_view<bf16, 1, -1, TOP_K, HIDDEN_DIM>(
        routed_out_partials, "routed_out_partials", dev);
    g.shared_out = make_view<bf16, 1, 1, BATCH_CAPACITY, HIDDEN_DIM>(
        shared_out, "shared_out", dev);
    g.Bar = make_view<unsigned, -1, NUM_LAYERS, BARRIER_ROWS, BARRIER_SLOTS>(
        Bar, "Bar", dev);
    g.decode_state = make_view<int, 1, 1, 1, 3>(decode_state, "decode_state", dev);
    g.host_position = host_position;
    g.position_ids = make_view<long, 1, 1, 1, -1>(position_ids, "position_ids", dev);
    g.active_mask = make_view<uint8_t, 1, 1, 1, -1>(active_mask, "active_mask", dev);
    g.batch_size = batch_size;
    g.max_seq_len = max_seq_len;
    g.attn_scale = attn_scale;
    g.rms_norm_eps = rms_norm_eps;

    TORCH_CHECK(batch_size >= 2 && batch_size <= BATCH_CAPACITY &&
                position_ids.numel() == batch_size && active_mask.numel() == batch_size &&
                router_logits_buf.size(0) == batch_size && shared_scale.numel() == batch_size &&
                expert_indices.size(0) == batch_size && expert_weights.size(0) == batch_size &&
                routed_out_partials.size(0) == batch_size, "inconsistent logical batch size");
    TORCH_CHECK(instructions.size(0) == H100_SM_COUNT && instructions.size(1) > 0 &&
                k_cache.size(2) == max_seq_len && v_cache.size(2) == max_seq_len &&
                max_seq_len > 0 && rope_cos.size(0) >= max_seq_len &&
                rope_sin.size(0) >= max_seq_len, "inconsistent schedule or KV capacity");

    TORCH_CHECK(num_steps >= 0, "negative greedy step count");
    if (num_steps > 0) {
        TORCH_CHECK(host_position == -1 && g.Bar.batch() == 2, "greedy decode needs banked state");
        TORCH_CHECK(g.instructions.rows() == FULL_QUEUE_SLOTS, "greedy decode requires the full static queue");
        TORCH_CHECK(embed_tokens && output_tokens && argmax_vals && argmax_idxs && step_sync,
                    "missing greedy decode buffers");
        TORCH_CHECK(output_tokens->dim() == 2 && output_tokens->size(0) == batch_size &&
                    output_tokens->size(1) <= INT_MAX && prompt_len >= 0 &&
                    int64_t(prompt_len) + num_steps < output_tokens->size(1),
                    "output_tokens must cover the batch and requested decode window");
        g.embed_tokens = make_view<bf16, 1, 1, VOCAB_SIZE, HIDDEN_DIM>(*embed_tokens, "embed_tokens", dev);
        g.output_tokens = make_view<int64_t, 1, 1, -1, -1>(*output_tokens, "output_tokens", dev).raw_ptr;
        g.argmax_vals = make_view<float, 1, 1, H100_SM_COUNT, BATCH_CAPACITY>(*argmax_vals, "argmax_vals", dev).raw_ptr;
        g.argmax_idxs = make_view<int, 1, 1, H100_SM_COUNT, BATCH_CAPACITY>(*argmax_idxs, "argmax_idxs", dev).raw_ptr;
        g.step_sync = make_view<unsigned, 1, 1, 1, 1>(*step_sync, "step_sync", dev).raw_ptr;
        g.out_stride = output_tokens->size(1);
        g.prompt_len = prompt_len;
        g.num_steps = num_steps;
    }

    megakernel::configure_max_smem(
        dev, g.dynamic_shared_memory(), decode<false>, decode<true>);

    cudaStream_t stream = megakernel::resolve_cuda_stream(stream_obj, dev);
    if (num_steps > 0)
        decode<true><<<g.grid(), g.block(), g.dynamic_shared_memory(), stream>>>(g);
    else
        decode<false><<<g.grid(), g.block(), g.dynamic_shared_memory(), stream>>>(g);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace qwen_moe_mb

PYBIND11_MODULE(MK_MODULE_NAME, m) {
    m.doc() = "Qwen1.5-MoE-A2.7B H100 instruction-queue multi-batch decode";
    m.def("mk", &qwen_moe_mb::launch_mk,
          "Launch the Qwen1.5-MoE-A2.7B H100 multi-batch persistent decode MegaKernel",
          py::arg("instructions"),
          py::arg("hidden_states"),
          py::arg("q_post_rope"),
          py::arg("k_cache"),
          py::arg("v_cache"),
          py::arg("attn_out"),
          py::arg("silu_out"),
          py::arg("logits"),
          py::arg("attn_rms_out"),
          py::arg("mlp_rms_out"),
          py::arg("lm_head_rms_out"),
          py::arg("down_partials"),
          py::arg("attn_norm_weights"),
          py::arg("qkv_weights"),
          py::arg("rope_cos"),
          py::arg("rope_sin"),
          py::arg("o_proj_weights"),
          py::arg("mlp_norm_weights"),
          py::arg("shared_expert_up_proj_weights"),
          py::arg("shared_expert_gate_proj_weights"),
          py::arg("shared_expert_down_proj_weights"),
          py::arg("lm_head_norm_weights"),
          py::arg("lm_head_weights"),
          py::arg("qkv_bias"),
          py::arg("router_gate_weights"),
          py::arg("expert_gate_up_proj_weights"),
          py::arg("expert_down_proj_weights"),
          py::arg("router_logits_buf"),
          py::arg("shared_scale"),
          py::arg("expert_indices"),
          py::arg("expert_weights"),
          py::arg("route_table"),
          py::arg("expert_silu_packed"),
          py::arg("routed_out_partials"),
          py::arg("shared_out"),
          py::arg("Bar"),
          py::arg("decode_state"),
          py::arg("host_position"),
          py::arg("position_ids"),
          py::arg("active_mask"),
          py::arg("batch_size"),
          py::arg("max_seq_len"),
          py::arg("attn_scale"),
          py::arg("rms_norm_eps"),
          py::arg("stream") = py::none(),
          py::arg("embed_tokens") = py::none(), py::arg("output_tokens") = py::none(),
          py::arg("argmax_vals") = py::none(), py::arg("argmax_idxs") = py::none(),
          py::arg("step_sync") = py::none(), py::arg("prompt_len") = 0, py::arg("num_steps") = 0);
}
