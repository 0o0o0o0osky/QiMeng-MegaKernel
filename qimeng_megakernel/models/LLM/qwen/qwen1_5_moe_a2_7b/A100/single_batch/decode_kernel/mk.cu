// ============================================================================
// mk.cu: SM80 flat persistent Ampere MegaKernel entry point and
// pybind11 torch-tensor binding for Qwen1.5-MoE-A2.7B A100 single-batch decode.
// ============================================================================

#include <optional>

#include <megakernel/common/embed_argmax.cuh>
#include <megakernel/common/torch_helpers.cuh>

#include "instruction_list.cuh"
#include "rms_qkv_gemv_rope.cu"           // opcode 1
#include "decode_attention_splitkv.cu"    // opcode 2
#include "decode_attention_reduction.cu"  // opcode 3
#include "oproj_gemv_residual.cu"         // opcode 4
#include "rms_lmhead_gemv.cu"             // opcode 7
#include "router_gemv.cu"                 // opcode 8
#include "router_softmax_topk.cu"         // opcode 9
#include "shared_expert_upgate_silu.cu"   // opcode 10
#include "shared_expert_downproj.cu"      // opcode 11
#include "routed_expert_upgate_silu.cu"   // opcode 12
#include "routed_expert_downproj.cu"      // opcode 13
#include "moe_combine_commit.cu"          // opcode 14

#ifndef MK_MODULE_NAME
#define MK_MODULE_NAME qimeng_qwen1_5_moe_a2_7b_a100_single_batch_kernel
#endif

namespace qwen_moe {

using megakernel::make_view;
using Config = KernelConfig;

template <bool Greedy>
struct KernelStep : DecodeStep {
    static constexpr bool fused_greedy = Greedy;
    int step;

    __device__ KernelStep(const Globals &args, int iteration)
        : DecodeStep(args), step(iteration) {}
};

template <class Step>
__device__ __forceinline__ void run_queue(const Step &g, unsigned char *scratch) {

    constexpr size_t QUEUE_ALIGN = 128;
    constexpr int WIDTH = Config::INSTRUCTION_WIDTH;
    constexpr int CHUNK = Config::QUEUE_CHUNK;

    constexpr size_t scratch_bytes = max_scratch_bytes<
        Config, Step,
        RmsQkvRopeOp, DecodeAttnSplitKvOp, DecodeAttnReductionOp,
        OProjResidualOp, RmsLmHeadOp, RouterGemvOp, RouterSoftmaxTopkOp,
        SharedUpGateOp, SharedDownProjOp, RoutedUpGateOp, RoutedDownProjOp,
        MoeCombineCommitOp>();
    constexpr size_t QUEUE_OFFSET =
        ((scratch_bytes + QUEUE_ALIGN - 1) / QUEUE_ALIGN) * QUEUE_ALIGN;
    constexpr size_t QUEUE_BYTES = size_t(CHUNK) * size_t(WIDTH) * sizeof(int);
    static_assert(WIDTH % 4 == 0,
                  "INSTRUCTION_WIDTH must be 16-byte aligned for cp.async.cg");
    static_assert(QUEUE_OFFSET + QUEUE_BYTES <=
                      size_t(Config::DYNAMIC_SHARED_MEMORY),
                  "op scratchpad + queue chunk exceeds DYNAMIC_SHARED_MEMORY");

    int *local_queue = reinterpret_cast<int *>(scratch + QUEUE_OFFSET);

    const int slots = g.instructions.rows();
    const int *queue = g.instructions.raw_ptr + size_t(blockIdx.x) * size_t(slots) * WIDTH;

    for (int base = 0; base < slots; base += CHUNK) {
        const int count = min(CHUNK, slots - base);
        __syncthreads();

        if (!Step::fused_greedy || g.step == 0 || slots > CHUNK) {
            megakernel::stage_instruction_chunk<WIDTH, WIDTH, Config::NUM_THREADS>(
                local_queue, queue + size_t(base) * WIDTH, count);
        }
        __syncthreads();

        for (int i = 0; i < count; ++i) {
            const int *ins = local_queue + i * WIDTH;
            const int opcode = ins[0];
            if (opcode == NoOp) {
                continue;
            }
            (void)dispatch_op<
                Config, Step,
                RmsQkvRopeOp, DecodeAttnSplitKvOp, DecodeAttnReductionOp,
                OProjResidualOp, RmsLmHeadOp, RouterGemvOp, RouterSoftmaxTopkOp,
                SharedUpGateOp, SharedDownProjOp, RoutedUpGateOp, RoutedDownProjOp,
                MoeCombineCommitOp>(opcode, g, ins, scratch);
        }
    }
}

template <bool Greedy>
__global__ __launch_bounds__(Config::NUM_THREADS, 1) void persistent_kernel(
        const __grid_constant__ Globals args) {
    extern __shared__ __align__(128) unsigned char scratch[];
    const int steps = Greedy ? args.num_steps : 1;
    for (int step = 0; step < steps; ++step) {
        const KernelStep<Greedy> g(args, step);
        if constexpr (Greedy) {
            if (step == 0 && (steps > g.k_cache.depth() - g.pos_id ||
                              steps > g.v_cache.depth() - g.pos_id ||
                              steps > g.rope_cos.rows() - g.pos_id ||
                              steps > g.rope_sin.rows() - g.pos_id))
                asm volatile("trap;");
            if (blockIdx.x == 0) {
                const int64_t token = g.output_tokens[g.prompt_len + step];
                megakernel::embed_copy_row<kHidden, Config::NUM_THREADS>(
                    g.hidden_states.raw_ptr, g.embed_tokens, token);
                megakernel::publish_count(g.step_sync, 1);
            }
        }
        run_queue(g, scratch);
        if constexpr (Greedy) {
            // Complete every queue and every opposite-bank clear before advancing.
            megakernel::publish_count(g.step_sync + 1, 1);
            if (blockIdx.x == 0) {
                megakernel::await_count(g.step_sync + 1, (step + 1u) * kSMs);
                if (threadIdx.x < 32) {
                    const int token = megakernel::final_argmax_reduce_row<kSMs>(
                        g.argmax_vals, g.argmax_idxs, 1);
                    if (threadIdx.x == 0)
                        g.output_tokens[g.prompt_len + step + 1] = token;
                }
            }
        }
        if (g.auto_advance && blockIdx.x == 0 && threadIdx.x == 0) {
            g.decode_state.raw_ptr[0] = g.pos_id + 1;
            g.decode_state.raw_ptr[1] = g.parity ^ 1;
        }
        if constexpr (Greedy) {
            if (blockIdx.x == 0)
                megakernel::publish_step_done(g.step_sync + 2, step + 1);
            megakernel::await_count(g.step_sync + 2, step + 1);
        }
    }
}

static void launch_mk(
        const torch::Tensor &instructions,
        // --- activation buffers ---
        const torch::Tensor &hidden_states,
        const torch::Tensor &normed_hidden_states,
        const torch::Tensor &q_post_rope,
        const torch::Tensor &k_cache,
        const torch::Tensor &v_cache,
        const torch::Tensor &attn_out,
        const torch::Tensor &attn_lse_intermediates,
        const torch::Tensor &attn_out_intermediates,
        const torch::Tensor &shared_expert_silu_out,
        const torch::Tensor &shared_out_partials,
        const torch::Tensor &routed_silu_buffer,
        const torch::Tensor &routed_out_partials,
        const torch::Tensor &router_logits_buf,
        const torch::Tensor &expert_indices,
        const torch::Tensor &expert_weights,
        const torch::Tensor &logits,
        // --- weights ---
        const torch::Tensor &attn_norm_weights,
        const torch::Tensor &qkv_weights,
        const torch::Tensor &qkv_bias,
        const torch::Tensor &rope_cos,
        const torch::Tensor &rope_sin,
        const torch::Tensor &o_proj_weights,
        const torch::Tensor &mlp_norm_weights,
        const torch::Tensor &shared_expert_gate_proj_weights,
        const torch::Tensor &shared_expert_up_proj_weights,
        const torch::Tensor &shared_expert_down_proj_weights,
        const torch::Tensor &shared_expert_gate_weights,
        const torch::Tensor &router_weights,
        const torch::Tensor &expert_gate_up_proj_weights_flat,
        const torch::Tensor &expert_down_proj_weights_flat,
        const torch::Tensor &lm_head_norm_weights,
        const torch::Tensor &lm_head_weights,
        // --- sync + scalars ---
        const torch::Tensor &Bar,
        const torch::Tensor &decode_state,
        int host_position,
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

    Globals g{};
    g.instructions = make_view<int, 1, kSMs, -1, kInstructionWidth>(
        instructions, "instructions", dev);

    g.hidden_states = make_view<bf16, 1, 1, 1, kHidden>(hidden_states, "hidden_states", dev);
    g.normed_hidden_states = make_view<bf16, 1, 1, 1, kHidden>(
        normed_hidden_states, "normed_hidden_states", dev);
    g.q_post_rope = make_view<bf16, 1, 1, 1, kHidden>(q_post_rope, "q_post_rope", dev);
    g.k_cache = make_view<bf16, -1, -1, kKVHeads, kHeadDim>(k_cache, "k_cache", dev);
    g.v_cache = make_view<bf16, -1, -1, kKVHeads, kHeadDim>(v_cache, "v_cache", dev);
    g.attn_out = make_view<bf16, 1, 1, 1, kHidden>(attn_out, "attn_out", dev);
    g.attn_lse_intermediates = make_view<float, 1, 1, kQueryHeads, -1>(
        attn_lse_intermediates, "attn_lse_intermediates", dev);
    g.attn_out_intermediates = make_view<float, 1, kQueryHeads, -1, kHeadDim>(
        attn_out_intermediates, "attn_out_intermediates", dev);
    g.shared_expert_silu_out = make_view<bf16, 1, 1, 1, kSharedIntermediate>(
        shared_expert_silu_out, "shared_expert_silu_out", dev);
    g.shared_out_partials = make_view<float, 1, 1, kSharedSplitK, kHidden>(
        shared_out_partials, "shared_out_partials", dev);
    g.routed_silu_buffer = make_view<bf16, 1, 1, kExpertsPerTok, kMoeIntermediate>(
        routed_silu_buffer, "routed_silu_buffer", dev);
    g.routed_out_partials = make_view<float, 1, 1, kExpertsPerTok, kHidden>(
        routed_out_partials, "routed_out_partials", dev);
    g.router_logits_buf = make_view<float, 1, 1, 1, kNumExperts>(
        router_logits_buf, "router_logits_buf", dev);
    g.expert_indices = make_view<int64_t, 1, 1, 1, kExpertsPerTok>(
        expert_indices, "expert_indices", dev);
    g.expert_weights = make_view<float, 1, 1, 1, kExpertsPerTok>(
        expert_weights, "expert_weights", dev);
    g.logits = make_view<bf16, 1, 1, 1, kVocab>(logits, "logits", dev);

    g.attn_norm_weights = make_view<bf16, 1, 1, -1, kHidden>(
        attn_norm_weights, "attn_norm_weights", dev);
    g.qkv_weights = make_view<bf16, 1, -1, kQkvDim, kHidden>(
        qkv_weights, "qkv_weights", dev);
    g.qkv_bias = make_view<bf16, 1, 1, -1, kQkvDim>(qkv_bias, "qkv_bias", dev);
    g.rope_cos = make_view<float, 1, 1, -1, kHeadDim>(rope_cos, "rope_cos", dev);
    g.rope_sin = make_view<float, 1, 1, -1, kHeadDim>(rope_sin, "rope_sin", dev);
    g.o_proj_weights = make_view<bf16, 1, -1, kHidden, kHidden>(
        o_proj_weights, "o_proj_weights", dev);
    g.mlp_norm_weights = make_view<bf16, 1, 1, -1, kHidden>(
        mlp_norm_weights, "mlp_norm_weights", dev);
    g.shared_expert_gate_proj_weights = make_view<bf16, 1, -1, kSharedIntermediate, kHidden>(
        shared_expert_gate_proj_weights, "shared_expert_gate_proj_weights", dev);
    g.shared_expert_up_proj_weights = make_view<bf16, 1, -1, kSharedIntermediate, kHidden>(
        shared_expert_up_proj_weights, "shared_expert_up_proj_weights", dev);
    g.shared_expert_down_proj_weights = make_view<bf16, 1, -1, kHidden, kSharedIntermediate>(
        shared_expert_down_proj_weights, "shared_expert_down_proj_weights", dev);
    g.shared_expert_gate_weights = make_view<bf16, 1, 1, -1, kHidden>(
        shared_expert_gate_weights, "shared_expert_gate_weights", dev);
    g.router_weights = make_view<bf16, 1, -1, kNumExperts, kHidden>(
        router_weights, "router_weights", dev);
    g.expert_gate_up_proj_weights_flat =
        make_view<bf16, 1, -1, 2 * kMoeIntermediate, kHidden>(
            expert_gate_up_proj_weights_flat, "expert_gate_up_proj_weights_flat", dev);
    g.expert_down_proj_weights_flat =
        make_view<bf16, 1, -1, kHidden, kMoeIntermediate>(
            expert_down_proj_weights_flat, "expert_down_proj_weights_flat", dev);
    g.lm_head_norm_weights = make_view<bf16, 1, 1, 1, kHidden>(
        lm_head_norm_weights, "lm_head_norm_weights", dev);
    g.lm_head_weights = make_view<bf16, 1, 1, kVocab, kHidden>(
        lm_head_weights, "lm_head_weights", dev);

    g.Bar = make_view<unsigned, -1, -1, -1, -1>(Bar, "Bar", dev);
    g.decode_state = make_view<int, 1, 1, 1, 3>(decode_state, "decode_state", dev);
    g.host_position = host_position;
    g.attn_scale = attn_scale;
    g.rms_norm_eps = rms_norm_eps;

    if (num_steps > 0) {
        TORCH_CHECK(host_position == -1 && g.Bar.batch() == 2, "greedy decode requires banked state");
        TORCH_CHECK(embed_tokens && output_tokens && argmax_vals && argmax_idxs && step_sync,
                    "missing greedy decode buffers");
        TORCH_CHECK(output_tokens->dim() == 2 && output_tokens->size(0) == 1 &&
                    prompt_len >= 0 && int64_t(prompt_len) + num_steps < output_tokens->size(1),
                    "invalid greedy output window");
        g.embed_tokens = make_view<bf16, 1, 1, kVocab, kHidden>(*embed_tokens, "embed_tokens", dev).raw_ptr;
        TORCH_CHECK(reinterpret_cast<uintptr_t>(g.embed_tokens) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(g.hidden_states.raw_ptr) % 16 == 0,
                    "embedding copy requires 16-byte alignment");
        g.output_tokens = make_view<int64_t, 1, 1, 1, -1>(*output_tokens, "output_tokens", dev).raw_ptr;
        g.argmax_vals = make_view<float, 1, 1, 1, kSMs>(*argmax_vals, "argmax_vals", dev).raw_ptr;
        g.argmax_idxs = make_view<int, 1, 1, 1, kSMs>(*argmax_idxs, "argmax_idxs", dev).raw_ptr;
        g.step_sync = make_view<unsigned, 1, 1, 1, 3>(*step_sync, "step_sync", dev).raw_ptr;
        g.prompt_len = prompt_len;
        g.num_steps = num_steps;
    }

    megakernel::configure_max_smem(
        dev, g.dynamic_shared_memory(), persistent_kernel<false>, persistent_kernel<true>);

    cudaStream_t stream = megakernel::resolve_cuda_stream(stream_obj, dev);
    if (num_steps > 0)
        persistent_kernel<true><<<g.grid(), g.block(), g.dynamic_shared_memory(), stream>>>(g);
    else
        persistent_kernel<false><<<g.grid(), g.block(), g.dynamic_shared_memory(), stream>>>(g);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace qwen_moe

PYBIND11_MODULE(MK_MODULE_NAME, m) {
    m.doc() = "Qwen1.5-MoE-A2.7B A100 single-batch SM80 flat persistent decode MegaKernel";
    m.def("mk", &qwen_moe::launch_mk,
          "Launch the Qwen1.5-MoE-A2.7B A100 persistent decode MegaKernel",
          py::arg("instructions"),
          py::arg("hidden_states"),
          py::arg("normed_hidden_states"),
          py::arg("q_post_rope"),
          py::arg("k_cache"),
          py::arg("v_cache"),
          py::arg("attn_out"),
          py::arg("attn_lse_intermediates"),
          py::arg("attn_out_intermediates"),
          py::arg("shared_expert_silu_out"),
          py::arg("shared_out_partials"),
          py::arg("routed_silu_buffer"),
          py::arg("routed_out_partials"),
          py::arg("router_logits_buf"),
          py::arg("expert_indices"),
          py::arg("expert_weights"),
          py::arg("logits"),
          py::arg("attn_norm_weights"),
          py::arg("qkv_weights"),
          py::arg("qkv_bias"),
          py::arg("rope_cos"),
          py::arg("rope_sin"),
          py::arg("o_proj_weights"),
          py::arg("mlp_norm_weights"),
          py::arg("shared_expert_gate_proj_weights"),
          py::arg("shared_expert_up_proj_weights"),
          py::arg("shared_expert_down_proj_weights"),
          py::arg("shared_expert_gate_weights"),
          py::arg("router_weights"),
          py::arg("expert_gate_up_proj_weights_flat"),
          py::arg("expert_down_proj_weights_flat"),
          py::arg("lm_head_norm_weights"),
          py::arg("lm_head_weights"),
          py::arg("Bar"),
          py::arg("decode_state"),
          py::arg("host_position"),
          py::arg("attn_scale"),
          py::arg("rms_norm_eps"),
          py::arg("stream") = py::none(),
          py::arg("embed_tokens") = py::none(), py::arg("output_tokens") = py::none(),
          py::arg("argmax_vals") = py::none(), py::arg("argmax_idxs") = py::none(),
          py::arg("step_sync") = py::none(), py::arg("prompt_len") = 0, py::arg("num_steps") = 0);
}
