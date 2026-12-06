#include <algorithm>
#include <cstdint>
#include <optional>

#include <megakernel/common/torch_helpers.cuh>

#include "rms_qkv_gemm_rope.cu"
#include "decode_attention.cu"
#include "oproj_gemm_residual.cu"
#include "rms_upgate_gemm_silu.cu"
#include "down_proj_gemm_residual.cu"
#include "rms_lmhead_gemm.cu"

#ifndef MK_MODULE_NAME
#define MK_MODULE_NAME qimeng_qwen2_5_3b_h100_multi_batch_kernel
#endif

namespace qwen_mb {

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
constexpr int FULL_QUEUE_SLOTS = NUM_LAYERS * 5 + 1;

template <bool Greedy>
struct kernel_step : decode_step {
    using decode_step::decode_step;
    static constexpr bool fused_greedy = Greedy;
};

template <class Step>
__device__ __forceinline__ void run_queue(const Step &g, int step) {
    constexpr int SCRATCH_ALIGNMENT = 1024;
    constexpr int QUEUE_ALIGNMENT = 128;
    constexpr int CHUNK = Step::fused_greedy ? FULL_QUEUE_SLOTS : 128;
    constexpr int FIELDS = 12;
    constexpr int WIDTH = Config::INSTRUCTION_WIDTH;
    constexpr size_t projection_bytes =
        sizeof(projection::projection_scratch<Config::NUM_THREADS, BATCH_CAPACITY>);
    constexpr size_t attention_bytes = sizeof(decode_attention<Config, decode_step>::scratchpad);
    constexpr size_t scratch_bytes = std::max(projection_bytes, attention_bytes);
    constexpr size_t QUEUE_OFFSET =
        (scratch_bytes + QUEUE_ALIGNMENT - 1) / QUEUE_ALIGNMENT * QUEUE_ALIGNMENT;
    static_assert(FIELDS <= WIDTH);
    static_assert(SCRATCH_ALIGNMENT - 1 + QUEUE_OFFSET + CHUNK * FIELDS * sizeof(int)
                  <= Config::DYNAMIC_SHARED_MEMORY);

    extern __shared__ __align__(QUEUE_ALIGNMENT) unsigned char raw_smem[];
    const auto scratch_addr = (reinterpret_cast<uintptr_t>(raw_smem) + SCRATCH_ALIGNMENT - 1) &
                              ~uintptr_t(SCRATCH_ALIGNMENT - 1);
    auto *scratch = reinterpret_cast<unsigned char *>(scratch_addr);
    const int queues = Step::fused_greedy ? CHUNK : g.instructions.rows();
    const int *queue = g.instructions.raw_ptr + blockIdx.x * queues * WIDTH;
    int *local_queue = reinterpret_cast<int *>(scratch + QUEUE_OFFSET);
    for (int base = 0; base < queues; base += CHUNK) {
        const int count = min(CHUNK, queues - base);
        // The complete greedy queue stays resident across token steps.
        if (!Step::fused_greedy || step == 0) {
            __syncthreads();
            // launch_mk checks that the instruction records start at an aligned address.
            constexpr int INTS_PER_COPY = 4;
            constexpr int COPIES_PER_RECORD = FIELDS / INTS_PER_COPY;
            static_assert(FIELDS % INTS_PER_COPY == 0 && WIDTH % INTS_PER_COPY == 0);
            for (int i = threadIdx.x; i < count * COPIES_PER_RECORD; i += Config::NUM_THREADS) {
                const unsigned dst = static_cast<unsigned>(
                    __cvta_generic_to_shared(local_queue + i * INTS_PER_COPY));
                const int *src = queue + (base + i / COPIES_PER_RECORD) * WIDTH +
                                 (i % COPIES_PER_RECORD) * INTS_PER_COPY;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                             :: "r"(dst), "l"(src) : "memory");
            }
            asm volatile("cp.async.commit_group;" ::: "memory");
            asm volatile("cp.async.wait_group 0;" ::: "memory");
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
                down_proj_gemm_residual, rms_lmhead_gemm>(op, g, ins, scratch);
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
                // CTA 0 owns position advancement. Reloading this scalar frees a
                // register across the attention loop in multi-step decode.
                g.decode_state.raw_ptr[0] = (Greedy ? g.decode_state.raw_ptr[0] : g.pos_id) + 1;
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
        const torch::Tensor &packed_activations,
        const torch::Tensor &attn_partials,
        const torch::Tensor &attn_norm_weights,
        const torch::Tensor &qkv_weights,
        const torch::Tensor &qkv_bias,
        const torch::Tensor &rope_cos,
        const torch::Tensor &rope_sin,
        const torch::Tensor &o_proj_weights,
        const torch::Tensor &mlp_norm_weights,
        const torch::Tensor &up_proj_weights,
        const torch::Tensor &gate_proj_weights,
        const torch::Tensor &down_proj_weights,
        const torch::Tensor &lm_head_norm_weights,
        const torch::Tensor &lm_head_weights,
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
    g.instructions = make_view<int, 1, -1, -1, Config::INSTRUCTION_WIDTH, true>(
        instructions, "instructions", dev);
    g.hidden_states = make_view<bf16, 1, 1, BATCH_CAPACITY, HIDDEN_DIM, true>(
        hidden_states, "hidden_states", dev);
    g.q_post_rope = make_view<bf16, 1, 1, BATCH_CAPACITY, HIDDEN_DIM, true>(
        q_post_rope, "q_post_rope", dev);
    g.k_cache = make_view<bf16, NUM_LAYERS, -1, NUM_KV_HEADS, HEAD_DIM, true>(
        k_cache, "k_cache", dev);
    g.v_cache = make_view<bf16, NUM_LAYERS, -1, NUM_KV_HEADS, HEAD_DIM, true>(
        v_cache, "v_cache", dev);
    g.attn_out = make_view<bf16, 1, 1, BATCH_CAPACITY, HIDDEN_DIM, true>(
        attn_out, "attn_out", dev);
    g.silu_out = make_view<bf16, 1, 1, BATCH_CAPACITY, INTERMEDIATE_DIM, true>(
        silu_out, "silu_out", dev);
    g.logits = make_view<bf16, 1, 1, BATCH_CAPACITY, VOCAB_SIZE, true>(
        logits, "logits", dev);
    g.attn_rms_out = make_view<bf16, 1, 1, BATCH_CAPACITY, HIDDEN_DIM, true>(
        attn_rms_out, "attn_rms_out", dev);
    g.mlp_rms_out = make_view<bf16, 1, 1, BATCH_CAPACITY, HIDDEN_DIM, true>(
        mlp_rms_out, "mlp_rms_out", dev);
    g.lm_head_rms_out = make_view<bf16, 1, 1, BATCH_CAPACITY, HIDDEN_DIM, true>(
        lm_head_rms_out, "lm_head_rms_out", dev);
    g.packed_activations = make_view<bf16, 1, 1, BATCH_CAPACITY, PACKED_ROW_WIDTH, true>(
        packed_activations, "packed_activations", dev);
    g.attn_partials = make_view<float, 1, 1, H100_SM_COUNT, ATTN_PARTIAL_FLOATS>(
        attn_partials, "attn_partials", dev);
    g.attn_norm_weights = make_view<bf16, 1, 1, NUM_LAYERS, HIDDEN_DIM, true>(
        attn_norm_weights, "attn_norm_weights", dev);
    g.qkv_weights = make_view<bf16, NUM_LAYERS, QKV_OUT_DIM / 16, HIDDEN_DIM / 16, 256, true>(
        qkv_weights, "qkv_weights", dev);
    g.qkv_bias = make_view<bf16, 1, 1, NUM_LAYERS, QKV_OUT_DIM, true>(qkv_bias, "qkv_bias", dev);
    g.rope_cos = make_view<float, 1, 1, -1, HEAD_DIM>(rope_cos, "rope_cos", dev);
    g.rope_sin = make_view<float, 1, 1, -1, HEAD_DIM>(rope_sin, "rope_sin", dev);
    g.o_proj_weights = make_view<bf16, NUM_LAYERS, HIDDEN_DIM / 16, HIDDEN_DIM / 16, 256, true>(
        o_proj_weights, "o_proj_weights", dev);
    g.mlp_norm_weights = make_view<bf16, 1, 1, NUM_LAYERS, HIDDEN_DIM, true>(
        mlp_norm_weights, "mlp_norm_weights", dev);
    g.up_proj_weights = make_view<bf16, NUM_LAYERS, INTERMEDIATE_DIM / 16, HIDDEN_DIM / 16, 256, true>(
        up_proj_weights, "up_proj_weights", dev);
    g.gate_proj_weights = make_view<bf16, NUM_LAYERS, INTERMEDIATE_DIM / 16, HIDDEN_DIM / 16, 256, true>(
        gate_proj_weights, "gate_proj_weights", dev);
    g.down_proj_weights = make_view<bf16, NUM_LAYERS, HIDDEN_DIM / 16, INTERMEDIATE_DIM / 16, 256, true>(
        down_proj_weights, "down_proj_weights", dev);
    g.lm_head_norm_weights = make_view<bf16, 1, 1, 1, HIDDEN_DIM, true>(
        lm_head_norm_weights, "lm_head_norm_weights", dev);
    g.lm_head_weights = make_view<bf16, 1, VOCAB_SIZE / 16, HIDDEN_DIM / 16, 256, true>(
        lm_head_weights, "lm_head_weights", dev);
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
    TORCH_CHECK(batch_size >= 2 && batch_size <= BATCH_CAPACITY, "batch_size out of range");
    TORCH_CHECK(instructions.dim() == 3 && g.instructions.depth() == H100_SM_COUNT &&
                g.instructions.rows() > 0, "instructions must have 132 nonempty SM queues");
    TORCH_CHECK(position_ids.numel() == batch_size && active_mask.numel() == batch_size,
                "decode controls must match the logical batch size");
    TORCH_CHECK(max_seq_len > 0 && int64_t(batch_size) * max_seq_len == g.k_cache.depth() &&
                g.k_cache.depth() == g.v_cache.depth() &&
                max_seq_len <= g.rope_cos.rows() && max_seq_len <= g.rope_sin.rows(),
                "KV or RoPE capacity mismatch");
    TORCH_CHECK(g.Bar.batch() == (host_position == -1 ? 2 : 1), "invalid barrier bank count");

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
        g.embed_tokens = make_view<bf16, 1, 1, VOCAB_SIZE, HIDDEN_DIM, true>(*embed_tokens, "embed_tokens", dev);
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

}  // namespace qwen_mb

PYBIND11_MODULE(MK_MODULE_NAME, m) {
    m.doc() = "Qwen2.5-3B H100 instruction-queue multi-batch decode";
    m.def("mk", &qwen_mb::launch_mk,
          "Launch the Qwen2.5-3B H100 multi-batch persistent decode MegaKernel",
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
          py::arg("packed_activations"),
          py::arg("attn_partials"),
          py::arg("attn_norm_weights"),
          py::arg("qkv_weights"),
          py::arg("qkv_bias"),
          py::arg("rope_cos"),
          py::arg("rope_sin"),
          py::arg("o_proj_weights"),
          py::arg("mlp_norm_weights"),
          py::arg("up_proj_weights"),
          py::arg("gate_proj_weights"),
          py::arg("down_proj_weights"),
          py::arg("lm_head_norm_weights"),
          py::arg("lm_head_weights"),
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
