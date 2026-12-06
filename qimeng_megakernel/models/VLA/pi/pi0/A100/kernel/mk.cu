// ============================================================================
// mk.cu: Whole-Model Pi0 A100 Persistent MegaKernel (SM80).
//
// Runs SigLIP (1/2/3 views) + PaliGemma + Action Expert (10 flow steps)
// in one persistent CTA runtime and one prebuilt DSO
// (`qimeng_pi0_a100_kernel`) with 5 parameterized core ops:
//   1. MmaGemmOp     (all single-B SM80 MMA + cp.async.cg projections & epilogues)
//   2. MmaDualGemmOp (Gemma & AE same-A dual-B GeGLU FFNs)
//   3. FlashAttnOp   (SigLIP MHA, Gemma MQA, AE BlockPrefixCausal MQA)
//   4. AttnReduceOp  (Gemma & AE split-KV attention reduction)
//   5. NormAuxOp     (LN/RMSN stats + deterministic FP32 Split-K reduce)
// ============================================================================

#include <array>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <vector>

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <torch/extension.h>

#include "instruction_list.cuh"
#include "ops/attn_reduce.cu"
#include "ops/flash_attn.cu"
#include "ops/mma_dual_gemm.cu"
#include "ops/mma_gemm.cu"
#include "ops/norm_aux.cu"

#ifndef MK_MODULE_NAME
#define MK_MODULE_NAME qimeng_pi0_a100_kernel
#endif

namespace pi0_a100 {

using Config = KernelConfig;
struct PackedActivationConfig : KernelConfig {
    static constexpr bool PACKED_AE_ACTIVATIONS = true;
};

template <class Config>
__global__ __launch_bounds__(Config::NUM_THREADS, 1) void persistent_kernel(
        const __grid_constant__ Globals g) {
    constexpr size_t SCRATCH_ALIGN = 1024;
    constexpr size_t QUEUE_ALIGN = 128;
    constexpr int WIDTH = Config::INSTRUCTION_WIDTH;
    constexpr int CHUNK = Config::QUEUE_CHUNK;

    constexpr size_t scratch_bytes = max_scratch_bytes<
        Config, Globals,
        MmaGemmOp, MmaDualGemmOp, FlashAttnOp, AttnReduceOp, NormAuxOp>();
    constexpr size_t QUEUE_OFFSET =
        ((scratch_bytes + QUEUE_ALIGN - 1) / QUEUE_ALIGN) * QUEUE_ALIGN;
    constexpr size_t QUEUE_BYTES = size_t(CHUNK) * size_t(WIDTH) * sizeof(int);
    static_assert(WIDTH % 4 == 0,
                  "INSTRUCTION_WIDTH must be 16-byte aligned for cp.async.cg");
    static_assert(SCRATCH_ALIGN + QUEUE_OFFSET + QUEUE_BYTES <=
                      size_t(Config::DYNAMIC_SHARED_MEMORY),
                  "Alignment + op scratchpad + queue chunk exceeds DYNAMIC_SHARED_MEMORY");

    extern __shared__ __align__(128) unsigned char raw_smem[];
    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw_smem);
    const uintptr_t aligned_addr =
        (raw_addr + (SCRATCH_ALIGN - 1)) & ~uintptr_t(SCRATCH_ALIGN - 1);
    unsigned char *scratch = reinterpret_cast<unsigned char *>(aligned_addr);
    int *local_queue = reinterpret_cast<int *>(scratch + QUEUE_OFFSET);

    const int slots = g.instructions.rows();
    const int *queue = g.instructions.raw_ptr + size_t(blockIdx.x) * size_t(slots) * WIDTH;

    for (int slot = 0; slot < slots; ++slot) {
        const int index = slot % CHUNK;
        if (index == 0) {
            const int count = min(CHUNK, slots - slot);
            __syncthreads();

            const int *chunk_src = queue + size_t(slot) * WIDTH;
            if ((reinterpret_cast<uintptr_t>(chunk_src) & 15u) == 0u) {
                const int4 *src4 = reinterpret_cast<const int4 *>(chunk_src);
                int4 *dst4 = reinterpret_cast<int4 *>(local_queue);
                const int vec_count = count * (WIDTH / 4);
                for (int i = threadIdx.x; i < vec_count; i += Config::NUM_THREADS) {
                    const uint32_t smem_addr =
                        static_cast<uint32_t>(__cvta_generic_to_shared(dst4 + i));
                    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                                 :: "r"(smem_addr), "l"(src4 + i) : "memory");
                }
                asm volatile("cp.async.commit_group;" ::: "memory");
                asm volatile("cp.async.wait_group 0;" ::: "memory");
            } else {
                const int total_words = count * WIDTH;
                for (int i = threadIdx.x; i < total_words; i += Config::NUM_THREADS) {
                    local_queue[i] = chunk_src[i];
                }
            }
            __syncthreads();
        }
        const int *ins = local_queue + index * WIDTH;
        const int opcode = ins[0];
        if (opcode == NoOp) {
            continue;
        }
        (void)dispatch_op<
            Config, Globals,
            MmaGemmOp, MmaDualGemmOp, FlashAttnOp, AttnReduceOp, NormAuxOp>(
            opcode, g, ins, scratch);
    }
}

// ----------------------------------------------------------------------------
// Host helpers: 2D TensorDesc2D table builder & zero-overhead launcher
// ----------------------------------------------------------------------------

static bool is_register_packed(const torch::Tensor &t) {
    return t.dim() == 4 && t.size(2) == 32 && t.size(3) == 8;
}

static void encode_desc_bf16_2d(
        TensorDesc2D *out_desc, const torch::Tensor &t,
        int box_rows, const char *name, bool activation) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == at::kBFloat16,
                name, " must be a contiguous CUDA bfloat16 tensor");
    TORCH_CHECK(t.dim() >= 2, name, " must have rank >= 2");
    // The final axes are [32 lanes, 8 BF16]. A spans K16 and packed weights span K32.
    const bool packed = is_register_packed(t);
    const bool tiled = t.dim() == 5 && t.size(3) == 128 && t.size(4) == 64;
    const int64_t cols = tiled ? t.size(2) * 64
                             : packed ? t.size(1) * (activation ? 16 : 32) : t.size(-1);
    const int64_t rows = t.numel() / cols;
    TORCH_CHECK(cols >= 64 && (cols % 8 == 0),
                name, " inner dim ", cols, " incompatible with 16B cp.async alignment");
    out_desc->ptr = reinterpret_cast<const bf16 *>(t.data_ptr());
    out_desc->rows = static_cast<int>(rows);
    out_desc->cols = static_cast<int>(cols);
    out_desc->box_rows = box_rows;
    out_desc->register_packed = packed;
    out_desc->tile_packed = tiled;
}

// Build device-memory TensorDesc2D table once (outside CUDA Graph capture).
static torch::Tensor build_tensor_table(const std::vector<torch::Tensor> &tensors) {
    TORCH_CHECK(static_cast<int>(tensors.size()) == NUM_TENSOR_DESCS,
                "build_tensor_table expected ", int(NUM_TENSOR_DESCS), " tensors, got ", tensors.size());

    std::array<TensorDesc2D, NUM_TENSOR_DESCS> host_descs{};
    static const char *kNames[NUM_TENSOR_DESCS] = {
        "siglip_patch_in", "siglip_patch_w", "siglip_vision_x", "siglip_x_normed",
        "siglip_qkv_w", "siglip_attn_out", "siglip_oproj_w", "siglip_fc1_w",
        "siglip_fc1_buf", "siglip_fc2_w", "siglip_proj_w",
        "gemma_enc_x", "gemma_qkv_w", "gemma_qkv_buf", "gemma_k_cache",
        "gemma_v_cache", "gemma_attn_out", "gemma_oproj_w", "gemma_gate_w",
        "gemma_up_w", "gemma_up_buf", "gemma_down_w",
        "ae_x", "ae_qkv_w_32", "ae_qkv_buf", "ae_k_cache",
        "ae_v_cache", "ae_attn_out", "ae_oproj_w", "ae_gate_w_32",
        "ae_up_w_32", "ae_ffn_buf", "ae_down_w", "ae_noise",
        "ae_act_w_in_32", "ae_act_h", "ae_act_w_mlp_32", "ae_act_w_out_32",
    };

    for (int i = 0; i < NUM_TENSOR_DESCS; ++i) {
        const bool is_n32 = (i == DESC_AE_QKV_W_32 || i == DESC_AE_GATE_W_32 ||
                             i == DESC_AE_UP_W_32 || i == DESC_AE_ACT_W_IN_32 ||
                             i == DESC_AE_ACT_W_MLP_32 || i == DESC_AE_ACT_W_OUT_32);
        encode_desc_bf16_2d(&host_descs[i], tensors[i], is_n32 ? 32 : 64, kNames[i], i == DESC_AE_X);
    }

    if (host_descs[DESC_AE_X].register_packed) {
        const auto &x = host_descs[DESC_AE_X];
        TORCH_CHECK(x.rows == Config::DEC_M_PAD && x.cols == Config::DEC_WIDTH &&
                    host_descs[DESC_AE_QKV_W_32].register_packed &&
                    host_descs[DESC_AE_GATE_W_32].register_packed && host_descs[DESC_AE_UP_W_32].register_packed,
                    "Packed AE activations require a 64-row tile and register-packed QKV and gate/up weights");
    }
    TORCH_CHECK(tensors[0].is_cuda(), "build_tensor_table requires CUDA tensors");
    c10::cuda::CUDAGuard device_guard(tensors[0].device());
    auto opts = torch::TensorOptions().dtype(torch::kUInt8).device(tensors[0].device());
    torch::Tensor dev_table = torch::empty({static_cast<int64_t>(sizeof(host_descs))}, opts);
    TORCH_CHECK((reinterpret_cast<uintptr_t>(dev_table.data_ptr()) & 15u) == 0u,
                "Tensor descriptor table must be 16-byte aligned");
    C10_CUDA_CHECK(cudaMemcpy(
        dev_table.data_ptr(), host_descs.data(), sizeof(host_descs), cudaMemcpyHostToDevice));
    return dev_table;
}

template <typename T>
static inline T *checked_ptr(const torch::Tensor &t, at::ScalarType st, const char *name) {
    TORCH_CHECK(t.is_cuda() && t.is_contiguous() && t.scalar_type() == st,
                name, " must be contiguous CUDA tensor of expected dtype");
    return reinterpret_cast<T *>(t.data_ptr());
}

template <class RouteConfig>
static void launch_persistent(const Globals &g, int dev) {
    static constexpr int kMaxDevices = 16;
    static std::array<std::once_flag, kMaxDevices> configured;
    TORCH_CHECK(dev >= 0 && dev < kMaxDevices, "CUDA device index out of range");
    c10::cuda::CUDAGuard device_guard(dev);
    std::call_once(configured[dev], [&] {
        if (g.dynamic_shared_memory() > 48 * 1024)
            C10_CUDA_CHECK(cudaFuncSetAttribute(persistent_kernel<RouteConfig>,
                cudaFuncAttributeMaxDynamicSharedMemorySize, g.dynamic_shared_memory()));
    });
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dev).stream();
    persistent_kernel<RouteConfig><<<g.grid(), g.block(), g.dynamic_shared_memory(), stream>>>(g);
}

static void launch_mk(
        const torch::Tensor &desc_table,
        const torch::Tensor &bar,
        const torch::Tensor &splitk_fp32,
        // SigLIP pointers (15)
        const torch::Tensor &siglip_vision_x,
        const torch::Tensor &siglip_x_normed,
        const torch::Tensor &siglip_ln_gamma,
        const torch::Tensor &siglip_ln_beta,
        const torch::Tensor &siglip_qkv_buf,
        const torch::Tensor &siglip_attn_out,
        const torch::Tensor &siglip_fc1_buf,
        const torch::Tensor &siglip_proj_out,
        const torch::Tensor &siglip_patch_b,
        const torch::Tensor &siglip_oproj_b,
        const torch::Tensor &siglip_fc2_b,
        const torch::Tensor &siglip_proj_b,
        const torch::Tensor &siglip_ln_stats,
        const torch::Tensor &siglip_ln_fold_qkv,
        const torch::Tensor &siglip_ln_fold_fc1,
        // Gemma pointers (10)
        const torch::Tensor &gemma_enc_x,
        const torch::Tensor &gemma_rms_factor,
        const torch::Tensor &gemma_qkv_buf,
        const torch::Tensor &gemma_rope,
        const torch::Tensor &gemma_k_cache,
        const torch::Tensor &gemma_v_cache,
        const torch::Tensor &gemma_attn_partial,
        const torch::Tensor &gemma_attn_stats,
        const torch::Tensor &gemma_attn_out,
        const torch::Tensor &gemma_up_buf,
        // AE pointers (14)
        const torch::Tensor &ae_x,
        const torch::Tensor &ae_x_acc,
        const torch::Tensor &ae_rms_factor,
        const torch::Tensor &ae_qkv_buf,
        const torch::Tensor &ae_rope,
        const torch::Tensor &ae_k_cache,
        const torch::Tensor &ae_v_cache,
        const torch::Tensor &ae_attn_partial,
        const torch::Tensor &ae_attn_stats,
        const torch::Tensor &ae_attn_out,
        const torch::Tensor &ae_ffn_buf,
        const torch::Tensor &ae_noise,
        const torch::Tensor &ae_act_h,
        const torch::Tensor &ae_act_bias,
        // Instructions + runtime dims
        const torch::Tensor &instructions,
        int siglip_seq,
        int gemma_seq,
        int gemma_seq_pad,
        int gemma_rms_stride,
        int gemma_kv_stride,
        int ae_kv_stride) {
    TORCH_CHECK(desc_table.is_cuda() && desc_table.is_contiguous() &&
                desc_table.scalar_type() == at::kByte &&
                desc_table.numel() == int64_t(NUM_TENSOR_DESCS * sizeof(TensorDesc2D)),
                "desc_table must be CUDA uint8 buffer built by build_tensor_table");
    TORCH_CHECK(instructions.is_cuda() && instructions.is_contiguous() &&
                instructions.scalar_type() == at::kInt && instructions.dim() == 4 &&
                instructions.size(0) == 1 && instructions.size(1) == Config::SM_COUNT &&
                instructions.size(3) == Config::INSTRUCTION_WIDTH,
                "instructions must be int32 [1, 108, depth, 16]");
    TORCH_CHECK(bar.is_cuda() && bar.is_contiguous() &&
                (bar.scalar_type() == at::kInt || bar.scalar_type() == at::kUInt32),
                "bar must be contiguous CUDA int32/uint32 tensor");

    Globals g{};
    g.instructions = TensorView<int, 1, Config::SM_COUNT, -1, Config::INSTRUCTION_WIDTH>::make(
        instructions.data_ptr<int>(), 1, Config::SM_COUNT,
        static_cast<int>(instructions.size(2)), Config::INSTRUCTION_WIDTH);
    g.desc_table.descs = reinterpret_cast<const TensorDesc2D *>(desc_table.data_ptr());
    g.desc_table.num_descs = NUM_TENSOR_DESCS;
    g.bar = reinterpret_cast<unsigned *>(bar.data_ptr());
    g.num_barriers = static_cast<int>(bar.numel());
    g.splitk_fp32 = checked_ptr<float>(splitk_fp32, at::kFloat, "splitk_fp32");

    g.siglip_vision_x    = checked_ptr<bf16>(siglip_vision_x, at::kBFloat16, "siglip_vision_x");
    g.siglip_x_normed    = checked_ptr<bf16>(siglip_x_normed, at::kBFloat16, "siglip_x_normed");
    g.siglip_ln_gamma    = checked_ptr<bf16>(siglip_ln_gamma, at::kBFloat16, "siglip_ln_gamma");
    g.siglip_ln_beta     = checked_ptr<bf16>(siglip_ln_beta, at::kBFloat16, "siglip_ln_beta");
    g.siglip_qkv_buf     = checked_ptr<bf16>(siglip_qkv_buf, at::kBFloat16, "siglip_qkv_buf");
    g.siglip_attn_out    = checked_ptr<bf16>(siglip_attn_out, at::kBFloat16, "siglip_attn_out");
    g.siglip_fc1_buf     = checked_ptr<bf16>(siglip_fc1_buf, at::kBFloat16, "siglip_fc1_buf");
    g.siglip_proj_out    = checked_ptr<bf16>(siglip_proj_out, at::kBFloat16, "siglip_proj_out");
    g.siglip_patch_b     = checked_ptr<bf16>(siglip_patch_b, at::kBFloat16, "siglip_patch_b");
    g.siglip_oproj_b     = checked_ptr<bf16>(siglip_oproj_b, at::kBFloat16, "siglip_oproj_b");
    g.siglip_fc2_b       = checked_ptr<bf16>(siglip_fc2_b, at::kBFloat16, "siglip_fc2_b");
    g.siglip_proj_b      = checked_ptr<bf16>(siglip_proj_b, at::kBFloat16, "siglip_proj_b");
    g.siglip_ln_stats    = checked_ptr<float>(siglip_ln_stats, at::kFloat, "siglip_ln_stats");
    g.siglip_ln_fold_qkv = checked_ptr<bf16>(siglip_ln_fold_qkv, at::kBFloat16, "siglip_ln_fold_qkv");
    g.siglip_ln_fold_fc1 = checked_ptr<bf16>(siglip_ln_fold_fc1, at::kBFloat16, "siglip_ln_fold_fc1");

    g.gemma_enc_x        = checked_ptr<bf16>(gemma_enc_x, at::kBFloat16, "gemma_enc_x");
    g.gemma_rms_factor   = checked_ptr<float>(gemma_rms_factor, at::kFloat, "gemma_rms_factor");
    g.gemma_qkv_buf      = checked_ptr<bf16>(gemma_qkv_buf, at::kBFloat16, "gemma_qkv_buf");
    g.gemma_rope         = checked_ptr<bf16>(gemma_rope, at::kBFloat16, "gemma_rope");
    g.gemma_k_cache      = checked_ptr<bf16>(gemma_k_cache, at::kBFloat16, "gemma_k_cache");
    g.gemma_v_cache      = checked_ptr<bf16>(gemma_v_cache, at::kBFloat16, "gemma_v_cache");
    g.gemma_attn_partial = checked_ptr<bf16>(gemma_attn_partial, at::kBFloat16, "gemma_attn_partial");
    g.gemma_attn_stats   = checked_ptr<float>(gemma_attn_stats, at::kFloat, "gemma_attn_stats");
    g.gemma_attn_out     = checked_ptr<bf16>(gemma_attn_out, at::kBFloat16, "gemma_attn_out");
    g.gemma_up_buf       = checked_ptr<bf16>(gemma_up_buf, at::kBFloat16, "gemma_up_buf");

    g.ae_x               = checked_ptr<bf16>(ae_x, at::kBFloat16, "ae_x");
    g.ae_x_acc           = checked_ptr<float>(ae_x_acc, at::kFloat, "ae_x_acc");
    g.ae_rms_factor      = checked_ptr<float>(ae_rms_factor, at::kFloat, "ae_rms_factor");
    g.ae_qkv_buf         = checked_ptr<bf16>(ae_qkv_buf, at::kBFloat16, "ae_qkv_buf");
    g.ae_rope            = checked_ptr<bf16>(ae_rope, at::kBFloat16, "ae_rope");
    g.ae_k_cache         = checked_ptr<bf16>(ae_k_cache, at::kBFloat16, "ae_k_cache");
    g.ae_v_cache         = checked_ptr<bf16>(ae_v_cache, at::kBFloat16, "ae_v_cache");
    g.ae_attn_partial    = checked_ptr<bf16>(ae_attn_partial, at::kBFloat16, "ae_attn_partial");
    g.ae_attn_stats      = checked_ptr<float>(ae_attn_stats, at::kFloat, "ae_attn_stats");
    g.ae_attn_out        = checked_ptr<bf16>(ae_attn_out, at::kBFloat16, "ae_attn_out");
    g.ae_ffn_buf         = checked_ptr<bf16>(ae_ffn_buf, at::kBFloat16, "ae_ffn_buf");
    g.ae_noise           = checked_ptr<bf16>(ae_noise, at::kBFloat16, "ae_noise");
    g.ae_act_h           = checked_ptr<bf16>(ae_act_h, at::kBFloat16, "ae_act_h");
    g.ae_act_bias        = checked_ptr<float>(ae_act_bias, at::kFloat, "ae_act_bias");

    g.siglip_seq         = siglip_seq;
    g.gemma_seq          = gemma_seq;
    g.gemma_seq_pad      = gemma_seq_pad;
    g.gemma_rms_stride   = gemma_rms_stride;
    g.gemma_kv_stride    = gemma_kv_stride;
    g.ae_kv_stride       = ae_kv_stride;

    if (is_register_packed(ae_x))
        launch_persistent<PackedActivationConfig>(g, instructions.get_device());
    else
        launch_persistent<KernelConfig>(g, instructions.get_device());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace pi0_a100

PYBIND11_MODULE(MK_MODULE_NAME, m) {
    m.attr("supports_packed_ae_x") = true;
    m.attr("min_packed_ae_rows") = 17;
    m.doc() = "Pi0 A100 SM80 Whole-Model Persistent MegaKernel";
    m.def("build_tensor_table", &pi0_a100::build_tensor_table,
          "Encode device-memory TensorDesc2D table for Pi0 tensors");
    m.def("mk", &pi0_a100::launch_mk,
          "Launch the Pi0 A100 persistent MegaKernel on the current CUDA stream");
}
