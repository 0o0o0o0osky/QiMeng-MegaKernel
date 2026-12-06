#include <algorithm>
#include <optional>
#include <cstdint>

#include <megakernel/common/executor.cuh>
#include <megakernel/common/torch_helpers.cuh>

#include "instruction_list.cuh"
#include "rms_qkv_gemv.cu"
#include "decode_attention_reduction.cu"
#include "decode_attention_splitkv.cu"
#include "oproj_gemv_residual.cu"
#include "rms_upgate_gemv_silu.cu"
#include "down_proj_gemv_residual.cu"
#include "rms_lmhead_gemv.cu"

#ifndef MK_MODULE_NAME
#define MK_MODULE_NAME qimeng_qwen3_0_6b_h100_single_batch_kernel
#endif

namespace qwen {

using megakernel::make_view;

template <bool FusedGreedy>
struct KernelStep : DecodeStep {
    using DecodeStep::DecodeStep;
    static constexpr bool fused_greedy = FusedGreedy;
};

template <class Step>
__device__ __forceinline__ void run_queue(const Step &g, int step) {
    // The 141-record production queue fits in one batch. Explicit streams
    // with more records reuse the same CTA buffer after each dispatch batch.
    constexpr int width = KernelConfig::INSTRUCTION_WIDTH;
    constexpr int batch = KernelConfig::QUEUE_CHUNK;
    __shared__ __align__(16) int instructions[batch][width];
    int slots = g.instructions.rows();
    const int *queue = g.instructions.raw_ptr + size_t(blockIdx.x) * slots * width;
    for (int base = 0; base < slots; base += batch) {
        int count = Step::fused_greedy ? slots : min(batch, slots - base);
        // Keep the full greedy queue in shared memory across token steps.
        if (!Step::fused_greedy || step == 0) {
            __syncthreads();
            if ((reinterpret_cast<uintptr_t>(queue) & 15) == 0) {
                megakernel::stage_instruction_chunk<width, width, kThreads>(
                    &instructions[0][0], queue + base * width, count);
            } else {
                // A contiguous int32 view can start at an unaligned storage offset.
                // Keep its scalar indexing here so the greedy kernel stays spill-free.
                for (int i = threadIdx.x; i < count * width; i += kThreads)
                    instructions[i / width][i % width] = queue[base * width + i];
            }
        }
        __syncthreads();
        for (int i = 0; i < count; ++i) {
            const int *ins = instructions[i];
            switch (ins[0]) {
            case NoOp:
                break;
            case Qkv:
                rms_qkv_gemv<Step::fused_greedy>(g, ins);
                break;
            case Attention:
                decode_attention_splitkv(g, ins);
                break;
            case Reduction:
                decode_attention_reduction(g, ins);
                break;
            case OProj:
                oproj_gemv_residual(g, ins);
                break;
            case UpGate:
                rms_upgate_gemv_silu(g, ins);
                break;
            case DownProj:
                down_proj_gemv_residual(g, ins);
                break;
            case LmHead:
                rms_lmhead_gemv<Step::fused_greedy>(g, ins);
                break;
            default:
                asm volatile("trap;");
            }
        }
        if constexpr (Step::fused_greedy) break;
    }
}

template <bool FusedGreedy>
__global__ __launch_bounds__(KernelConfig::NUM_THREADS, 1) void decode(
        const __grid_constant__ Globals args) {
    KernelStep<FusedGreedy> g(args);
    if constexpr (FusedGreedy) {
        if (!g.auto_advance || g.num_steps > g.k_cache.depth() - g.pos_id ||
            g.num_steps > g.v_cache.depth() - g.pos_id ||
            g.num_steps > g.rope_cos.rows() - g.pos_id ||
            g.num_steps > g.rope_sin.rows() - g.pos_id)
            asm volatile("trap;");
        // The embed release orders this reset before any CTA can finish LM head.
        if (blockIdx.x == 0 && threadIdx.x == 0)
            *g.step_sync = 0;
    }

    const int steps = FusedGreedy ? g.num_steps : 1;
    for (int step = 0; step < steps; ++step) {
        if constexpr (FusedGreedy) {
            if (blockIdx.x == 0) {
                const int64_t token = g.output_tokens[g.prompt_len + step];
                if (uint64_t(token) >= kVocab) asm volatile("trap;");
                megakernel::embed_copy_row<kHidden, KernelConfig::NUM_THREADS>(
                    g.hidden_states.raw_ptr, g.embed_tokens, token);
                megakernel::publish_count(counter(g, 0, LmHead, BAR_EMBED), 1);
            }
        }

        run_queue(g, step);
        if (blockIdx.x == 0 && g.auto_advance) {
            if constexpr (FusedGreedy) {
                megakernel::await_count(counter(g, 0, LmHead, BAR_LMHEAD_DONE), KernelConfig::SM_COUNT);
                if (threadIdx.x < 32) {
                    int token = megakernel::final_argmax_reduce_row<KernelConfig::SM_COUNT>(
                        g.argmax_vals, g.argmax_idxs, 1);
                    if (threadIdx.x == 0)
                        g.output_tokens[g.prompt_len + step + 1] = token;
                }
            }
            if (threadIdx.x == 0) {
                g.decode_state.raw_ptr[0] = g.pos_id + 1;
                g.decode_state.raw_ptr[1] = g.parity ^ 1;
            }
            if constexpr (FusedGreedy)
                megakernel::publish_step_done(g.step_sync, step + 1);
        }
        if constexpr (FusedGreedy) {
            megakernel::await_count(g.step_sync, step + 1);
            ++g.pos_id;
            g.parity ^= 1;
            g.active_barriers = g.Bar.raw_ptr + size_t(g.parity) * g.Bar.template stride<0>();
        }
    }
}

static void launch_mk(
        const torch::Tensor &instructions,
        const torch::Tensor &hidden_states,
        const torch::Tensor &qkv_raw,
        const torch::Tensor &q_post_rope,
        const torch::Tensor &k_cache,
        const torch::Tensor &v_cache,
        const torch::Tensor &attn_out,
        const torch::Tensor &attn_lse_intermediates,
        const torch::Tensor &attn_out_intermediates,
        const torch::Tensor &silu_out,
        const torch::Tensor &logits,
        const torch::Tensor &attn_norm_weights,
        const torch::Tensor &q_norm_weights,
        const torch::Tensor &k_norm_weights,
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
    g.hidden_states = make_view<bf16, 1, 1, 1, kHidden>(
        hidden_states, "hidden_states", dev);
    g.qkv_raw = make_view<bf16, 1, 1, 1, kQkv>(qkv_raw, "qkv_raw", dev);
    g.q_post_rope = make_view<bf16, 1, 1, 1, kQuery>(q_post_rope, "q_post_rope", dev);
    g.k_cache = make_view<bf16, -1, -1, kKVHeads, kHeadDim>(k_cache, "k_cache", dev);
    g.v_cache = make_view<bf16, -1, -1, kKVHeads, kHeadDim>(v_cache, "v_cache", dev);
    g.attn_out = make_view<bf16, 1, 1, 1, kQuery>(attn_out, "attn_out", dev);
    g.attn_lse_intermediates = make_view<float, 1, 1, kQueryHeads, kAttnIntermediateCols>(
        attn_lse_intermediates, "attn_lse_intermediates", dev);
    g.attn_out_intermediates = make_view<float, 1, kQueryHeads, kAttnIntermediateCols, kHeadDim>(
        attn_out_intermediates, "attn_out_intermediates", dev);
    g.silu_out = make_view<bf16, 1, 1, 1, kIntermediate>(silu_out, "silu_out", dev);
    g.logits = make_view<bf16, 1, 1, 1, kVocab>(logits, "logits", dev);
    g.attn_norm_weights = make_view<bf16, 1, 1, -1, kHidden>(
        attn_norm_weights, "attn_norm_weights", dev);
    g.q_norm_weights = make_view<bf16, 1, 1, -1, kHeadDim>(
        q_norm_weights, "q_norm_weights", dev);
    g.k_norm_weights = make_view<bf16, 1, 1, -1, kHeadDim>(
        k_norm_weights, "k_norm_weights", dev);
    g.qkv_weights = make_view<bf16, 1, -1, kQkv, kHidden>(qkv_weights, "qkv_weights", dev);
    g.rope_cos = make_view<float, 1, 1, -1, kHeadDim>(rope_cos, "rope_cos", dev);
    g.rope_sin = make_view<float, 1, 1, -1, kHeadDim>(rope_sin, "rope_sin", dev);
    g.o_weights = make_view<bf16, 1, -1, kHidden, kQuery>(o_weights, "o_weights", dev);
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

    TORCH_CHECK(num_steps >= 0, "negative greedy step count");
    if (num_steps > 0) {
        TORCH_CHECK(g.instructions.rows() <= KernelConfig::QUEUE_CHUNK,
                    "full greedy instruction table exceeds shared queue capacity");
        TORCH_CHECK(host_position == -1 && g.Bar.batch() == 2 && g.Bar.rows() > BARRIER_ROW(LmHead),
                    "greedy decode requires a banked full-model schedule");
        TORCH_CHECK(embed_tokens && output_tokens && argmax_vals && argmax_idxs && step_sync,
                    "missing greedy decode buffers");
        TORCH_CHECK(output_tokens->dim() == 2 && output_tokens->size(0) == 1 &&
                    output_tokens->size(1) <= INT_MAX && prompt_len >= 0 &&
                    int64_t(prompt_len) + num_steps < output_tokens->size(1),
                    "output_tokens must cover the starting token and requested decode window");
        g.embed_tokens = make_view<bf16, 1, 1, kVocab, kHidden>(*embed_tokens, "embed_tokens", dev).raw_ptr;
        TORCH_CHECK(reinterpret_cast<uintptr_t>(g.embed_tokens) % 16 == 0 &&
                    reinterpret_cast<uintptr_t>(g.hidden_states.raw_ptr) % 16 == 0,
                    "embedding copy requires 16-byte alignment");
        g.output_tokens = make_view<int64_t, 1, 1, 1, -1>(*output_tokens, "output_tokens", dev).raw_ptr;
        g.argmax_vals = make_view<float, 1, 1, 1, KernelConfig::SM_COUNT>(*argmax_vals, "argmax_vals", dev).raw_ptr;
        g.argmax_idxs = make_view<int, 1, 1, 1, KernelConfig::SM_COUNT>(*argmax_idxs, "argmax_idxs", dev).raw_ptr;
        g.step_sync = make_view<unsigned, 1, 1, 1, 1>(*step_sync, "step_sync", dev).raw_ptr;
        g.prompt_len = prompt_len;
        g.num_steps = num_steps;
    }

    megakernel::configure_max_smem(dev, g.dynamic_shared_memory(),
                                  decode<false>, decode<true>);

    cudaStream_t stream = megakernel::resolve_cuda_stream(stream_obj, dev);
    if (num_steps > 0)
        decode<true><<<g.grid(), g.block(), g.dynamic_shared_memory(), stream>>>(g);
    else
        decode<false><<<g.grid(), g.block(), g.dynamic_shared_memory(), stream>>>(g);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace qwen

PYBIND11_MODULE(MK_MODULE_NAME, m) {
    m.doc() = "Qwen3-0.6B single-batch H100 persistent decode";
    m.def("mk", &qwen::launch_mk,
          "Launch the Qwen3-0.6B H100 persistent decode MegaKernel",
          py::arg("instructions"),
          py::arg("hidden_states"),
          py::arg("qkv_raw"),
          py::arg("q_post_rope"),
          py::arg("k_cache"),
          py::arg("v_cache"),
          py::arg("attn_out"),
          py::arg("attn_lse_intermediates"),
          py::arg("attn_out_intermediates"),
          py::arg("silu_out"),
          py::arg("logits"),
          py::arg("attn_norm_weights"),
          py::arg("q_norm_weights"),
          py::arg("k_norm_weights"),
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
          py::arg("embed_tokens") = py::none(), py::arg("output_tokens") = py::none(),
          py::arg("argmax_vals") = py::none(), py::arg("argmax_idxs") = py::none(),
          py::arg("step_sync") = py::none(), py::arg("prompt_len") = 0, py::arg("num_steps") = 0);
}
