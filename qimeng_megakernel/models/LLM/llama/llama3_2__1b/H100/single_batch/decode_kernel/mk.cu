// ============================================================================
// mk.cu: Flat persistent Hopper MegaKernel entry point and pybind11
// torch-tensor binding for Llama-3.2-1B H100 single-batch decode.
// ============================================================================

#include <algorithm>
#include <cstdint>
#include <optional>

#include <pybind11/stl.h>

#include <megakernel/common/executor.cuh>
#include <megakernel/common/torch_helpers.cuh>

#include "instruction_list.cuh"
#include "rms_qkv_gemv_rope.cu"
#include "decode_attention_splitkv.cu"
#include "decode_attention_reduction.cu"
#include "oproj_gemv_residual.cu"
#include "rms_upgate_gemv_silu.cu"
#include "down_proj_gemv_residual.cu"
#include "rms_lmhead_gemv.cu"

#ifndef MK_MODULE_NAME
#define MK_MODULE_NAME qimeng_llama3_2_1b_h100_single_batch_kernel
#endif

namespace llama1b {

using megakernel::make_view;

using Config = KernelConfig;

__device__ __forceinline__ void run_queue(
        const DecodeStep &g, unsigned char *scratch, bool reload_queue) {
    constexpr size_t QUEUE_ALIGN = 128;
    constexpr int WIDTH = Config::INSTRUCTION_WIDTH;
    constexpr int CHUNK = Config::QUEUE_CHUNK;

    constexpr size_t scratch_bytes = max_scratch_bytes<
        Config, DecodeStep,
        RmsQkvRopeOp, AttentionSplitKvOp, AttentionReduceOp,
        OProjOp, RmsUpGateOp, DownProjOp, RmsLmHeadOp>();
    constexpr size_t QUEUE_OFFSET =
        ((scratch_bytes + QUEUE_ALIGN - 1) / QUEUE_ALIGN) * QUEUE_ALIGN;
    constexpr size_t QUEUE_BYTES = size_t(CHUNK) * size_t(WIDTH) * sizeof(int);
    static_assert(WIDTH % 4 == 0,
                  "INSTRUCTION_WIDTH must be 16-byte aligned for cp.async.cg");
    static_assert(QUEUE_OFFSET + QUEUE_BYTES <=
                      size_t(Config::DYNAMIC_SHARED_MEMORY),
                  "op scratchpad + queue chunk exceeds DYNAMIC_SHARED_MEMORY");

    int *local_queue = reinterpret_cast<int *>(scratch + QUEUE_OFFSET);

    const int slots = g.args.instructions.rows();
    const int *queue = g.args.instructions.raw_ptr + size_t(blockIdx.x) * size_t(slots) * WIDTH;

    for (int base = 0; base < slots; base += CHUNK) {
        const int count = min(CHUNK, slots - base);
        if (reload_queue || slots > CHUNK) {
            __syncthreads();
            const int *chunk_src = queue + size_t(base) * WIDTH;
            megakernel::stage_instruction_chunk<WIDTH, WIDTH, Config::NUM_THREADS>(
                local_queue, chunk_src, count);
            __syncthreads();
        }

        for (int i = 0; i < count; ++i) {
            const int *ins = local_queue + i * WIDTH;
            const int opcode = ins[0];
            if (opcode == NoOp) {
                continue;
            }
            (void)dispatch_op<
                Config, DecodeStep,
                RmsQkvRopeOp, AttentionSplitKvOp, AttentionReduceOp,
                OProjOp, RmsUpGateOp, DownProjOp, RmsLmHeadOp>(
                opcode, g, ins, scratch);
        }
    }
}

__global__ __launch_bounds__(Config::NUM_THREADS, 1) void decode(
        const __grid_constant__ Globals args) {
    extern __shared__ __align__(128) unsigned char scratch[];
    DecodeStep g(args);

    const bool greedy = args.greedy.num_steps > 0;
    if (greedy && (!g.auto_advance || g.pos_id != args.greedy.prompt_len || g.parity != 0)) {
        asm volatile("trap;");
    }

    const int num_steps = greedy ? args.greedy.num_steps : 1;
    for (int step = 0; step < num_steps; ++step) {
        if (greedy) {
            g.set_embedding(step);
        }
        run_queue(g, scratch, step == 0);

        if (!greedy) {
            if (g.auto_advance && blockIdx.x == 0 && threadIdx.x == 0) {
                args.decode_state.raw_ptr[0] = g.pos_id + 1;
                args.decode_state.raw_ptr[1] = g.parity ^ 1;
            }
            return;
        }
        if (blockIdx.x == 0) {
            megakernel::await_count(g.counter(kLayers - 1, BARRIER_ROW(LmHead)), kSMs);
            if (threadIdx.x < 32) {
                const int best_idx = megakernel::final_argmax_reduce_row<kSMs>(
                    g.args.greedy.argmax_vals, g.args.greedy.argmax_idxs, 1);
                if (threadIdx.x == 0) {
                    g.args.greedy.output_tokens[g.args.greedy.prompt_len + step + 1] = best_idx;
                    g.args.decode_state.raw_ptr[0] = g.pos_id + 1;
                    g.args.decode_state.raw_ptr[1] = g.parity ^ 1;
                }
            }
            megakernel::publish_step_done(g.args.greedy.step_sync, step + 1);
        }
        // LMHead releases each CTA's writes, including its slice of the
        // opposite bank. The step release makes that cleared bank safe to use.
        megakernel::await_count(g.args.greedy.step_sync, step + 1);
        g.advance();
    }
}

static void launch_mk(
        const torch::Tensor &instructions,
        const torch::Tensor &hidden_states,
        const torch::Tensor &q_post_rope,
        const torch::Tensor &k_cache,
        const torch::Tensor &v_cache,
        const torch::Tensor &attn_out,
        const torch::Tensor &attn_lse_intermediates,
        const torch::Tensor &attn_out_intermediates,
        const torch::Tensor &silu_out,
        const torch::Tensor &logits,
        const torch::Tensor &attn_norm_weights,
        const torch::Tensor &qkv_weights,
        const torch::Tensor &rope_cos,
        const torch::Tensor &rope_sin,
        const torch::Tensor &o_weights,
        const torch::Tensor &mlp_norm_weights,
        const torch::Tensor &up_weights,
        const torch::Tensor &gate_weights,
        const torch::Tensor &down_weights,
        const torch::Tensor &lm_head_norm_weights,
        const torch::Tensor &lm_head_weights,
        const torch::Tensor &Bar,
        const torch::Tensor &decode_state,
        int host_position,
        float attn_scale,
        float rms_norm_eps,
        py::object stream_obj,
        int num_steps,
        int prompt_len,
        const std::optional<torch::Tensor> &embed_tokens,
        const std::optional<torch::Tensor> &output_tokens,
        const std::optional<torch::Tensor> &argmax_vals,
        const std::optional<torch::Tensor> &argmax_idxs,
        const std::optional<torch::Tensor> &step_sync,
        bool request_attention) {
    TORCH_CHECK(instructions.is_cuda(), "instructions must be a CUDA tensor");
    const int dev = instructions.get_device();
    static constexpr int kMaxDevices = 16;
    TORCH_CHECK(dev >= 0 && dev < kMaxDevices, "CUDA device index out of range");
    c10::cuda::CUDAGuard device_guard(dev);

    Globals g{};
    g.instructions = make_view<int, 1, kSMs, -1, kInstructionWidth>(
        instructions, "instructions", dev);
    g.hidden_states = make_view<bf16, 1, 1, 1, kHidden>(
        hidden_states, "hidden_states", dev);
    g.q_post_rope = make_view<bf16, 1, 1, 1, kQueryDim>(
        q_post_rope, "q_post_rope", dev);
    g.k_cache = make_view<bf16, -1, -1, kKVHeads, kHeadDim>(k_cache, "k_cache", dev);
    g.v_cache = make_view<bf16, -1, -1, kKVHeads, kHeadDim>(v_cache, "v_cache", dev);
    g.attn_out = make_view<bf16, 1, 1, 1, kQueryDim>(attn_out, "attn_out", dev);
    g.attn_lse_intermediates = make_view<float, 1, 1, kQueryHeads, -1>(
        attn_lse_intermediates, "attn_lse_intermediates", dev);
    g.attn_out_intermediates = make_view<float, 1, kQueryHeads, -1, kHeadDim>(
        attn_out_intermediates, "attn_out_intermediates", dev);
    TORCH_CHECK(
        g.attn_lse_intermediates.cols() >= kMaxPartials &&
        g.attn_out_intermediates.rows() == g.attn_lse_intermediates.cols(),
        "attention intermediate columns must match and cover kMaxPartials");
    g.silu_out = make_view<bf16, 1, 1, 1, kIntermediate>(silu_out, "silu_out", dev);
    g.logits = make_view<bf16, 1, 1, 1, kVocab>(logits, "logits", dev);
    g.attn_norm_weights = make_view<bf16, 1, 1, -1, kHidden>(
        attn_norm_weights, "attn_norm_weights", dev);
    g.qkv_weights = make_view<bf16, 1, -1, kQkvDim, kHidden>(
        qkv_weights, "qkv_weights", dev);
    g.rope_cos = make_view<float, 1, 1, -1, kHeadDim>(rope_cos, "rope_cos", dev);
    g.rope_sin = make_view<float, 1, 1, -1, kHeadDim>(rope_sin, "rope_sin", dev);
    g.o_weights = make_view<bf16, 1, -1, kHidden, kQueryDim>(o_weights, "o_weights", dev);
    g.mlp_norm_weights = make_view<bf16, 1, 1, -1, kHidden>(
        mlp_norm_weights, "mlp_norm_weights", dev);
    g.up_weights = make_view<bf16, 1, -1, kIntermediate, kHidden>(
        up_weights, "up_weights", dev);
    g.gate_weights = make_view<bf16, 1, -1, kIntermediate, kHidden>(
        gate_weights, "gate_weights", dev);
    g.down_weights = make_view<bf16, 1, -1, kHidden, kIntermediate>(
        down_weights, "down_weights", dev);
    g.lm_head_norm_weights = make_view<bf16, 1, 1, 1, kHidden>(
        lm_head_norm_weights, "lm_head_norm_weights", dev);
    g.lm_head_weights = make_view<bf16, 1, 1, kVocab, kHidden>(
        lm_head_weights, "lm_head_weights", dev);
    g.Bar = make_view<unsigned, -1, -1, -1, -1>(Bar, "Bar", dev);
    g.decode_state = make_view<int, 1, 1, 1, 3>(decode_state, "decode_state", dev);
    g.host_position = host_position;
    g.attn_scale = attn_scale;
    g.rms_norm_eps = rms_norm_eps;
    g.request_attention = request_attention;

    TORCH_CHECK(num_steps >= 0, "num_steps must be nonnegative");
    if (num_steps > 0) {
        TORCH_CHECK(embed_tokens && output_tokens && argmax_vals && argmax_idxs && step_sync,
                    "greedy decode needs embedding, output tokens, argmax scratch and step sync");
        const int capacity = std::min({g.k_cache.depth(), g.v_cache.depth(),
                                       g.rope_cos.rows(), g.rope_sin.rows()});
        TORCH_CHECK(host_position == -1 && g.Bar.batch() == 2 &&
                    prompt_len >= 0 && prompt_len < capacity &&
                    num_steps <= capacity - prompt_len,
                    "greedy decode range must fit the banked decode state, KV cache and RoPE");
        const auto embed = make_view<bf16, 1, 1, kVocab, kHidden>(*embed_tokens, "embed_tokens", dev);
        const auto tokens = make_view<int64_t, 1, 1, 1, -1>(*output_tokens, "output_tokens", dev);
        TORCH_CHECK(tokens.cols() > int64_t(prompt_len) + num_steps,
                    "output_tokens must cover the starting token and all generated tokens");
        const auto vals = make_view<float, 1, 1, 1, kSMs>(*argmax_vals, "argmax_vals", dev);
        const auto idxs = make_view<int, 1, 1, 1, kSMs>(*argmax_idxs, "argmax_idxs", dev);
        const auto sync = make_view<unsigned, 1, 1, 1, 1>(*step_sync, "step_sync", dev);
        g.greedy = {embed.raw_ptr, tokens.raw_ptr, vals.raw_ptr, idxs.raw_ptr,
                    sync.raw_ptr, prompt_len, num_steps};
    }

    megakernel::configure_max_smem(dev, g.dynamic_shared_memory(), decode);

    cudaStream_t stream = megakernel::resolve_cuda_stream(stream_obj, dev);
    decode<<<g.grid(), g.block(), g.dynamic_shared_memory(), stream>>>(g);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace llama1b

PYBIND11_MODULE(MK_MODULE_NAME, m) {
    m.doc() = "Llama-3.2-1B H100 single-batch persistent decode MegaKernel";
    m.def("mk", &llama1b::launch_mk,
          "Launch the Llama-3.2-1B H100 persistent decode MegaKernel",
          py::arg("instructions"),
          py::arg("hidden_states"),
          py::arg("q_post_rope"),
          py::arg("k_cache"),
          py::arg("v_cache"),
          py::arg("attn_out"),
          py::arg("attn_lse_intermediates"),
          py::arg("attn_out_intermediates"),
          py::arg("silu_out"),
          py::arg("logits"),
          py::arg("attn_norm_weights"),
          py::arg("qkv_weights"),
          py::arg("rope_cos"),
          py::arg("rope_sin"),
          py::arg("o_weights"),
          py::arg("mlp_norm_weights"),
          py::arg("up_weights"),
          py::arg("gate_weights"),
          py::arg("down_weights"),
          py::arg("lm_head_norm_weights"),
          py::arg("lm_head_weights"),
          py::arg("Bar"),
          py::arg("decode_state"),
          py::arg("host_position"),
          py::arg("attn_scale"),
          py::arg("rms_norm_eps"),
          py::arg("stream") = py::none(),
          py::arg("num_steps") = 0,
          py::arg("prompt_len") = 0,
          py::arg("embed_tokens") = py::none(),
          py::arg("output_tokens") = py::none(),
          py::arg("argmax_vals") = py::none(),
          py::arg("argmax_idxs") = py::none(),
          py::arg("step_sync") = py::none(),
          py::arg("request_attention") = false);
}
