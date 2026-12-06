// Shared LLM CUDA prefill extension entrypoint.
// Keep this file thin: reusable CUDA ops live in prefill_ops.cuh, shared helpers
// live in prefill_common.cuh, and each architecture family has its own *_prefill.cuh.

#include "dense_prefill.cuh"
#include "moe_prefill.cuh"

#ifndef MK_PREFILL_MODULE_NAME
#define MK_PREFILL_MODULE_NAME qimeng_llm_prefill_kernel
#endif

#ifndef MK_PREFILL_GPU_TARGET
#define MK_PREFILL_GPU_TARGET "H100"
#endif

PYBIND11_MODULE(MK_PREFILL_MODULE_NAME, m) {
    m.doc() = "Shared CUDA C++20 + cuBLAS + BF16 SDPA prefill extension for LLMs";
    m.attr("GPU_TARGET") = std::string(MK_PREFILL_GPU_TARGET);
    m.attr("HAS_GROUPED_MM") = static_cast<bool>(QIMENG_HAS_GROUPED_MM);
    m.def(
        "prefill_forward",
        &qimeng_prefill::prefill_forward,
        "Full multi-layer dense GQA + SwiGLU prefill + LMHead forward",
        py::arg("hidden_states_seq"),
        py::arg("prefill_q_seq"),
        py::arg("k_cache"),
        py::arg("v_cache"),
        py::arg("k_cache_decode_opt"),
        py::arg("v_cache_decode_opt"),
        py::arg("hidden_states_last"),
        py::arg("logits_out"),
        py::arg("prompt_lens"),
        py::arg("attn_norm_weights"),
        py::arg("qkv_weights"),
        py::arg("o_proj_weights"),
        py::arg("mlp_norm_weights"),
        py::arg("up_proj_weights"),
        py::arg("gate_proj_weights"),
        py::arg("down_proj_weights"),
        py::arg("lm_head_norm_weights"),
        py::arg("lm_head_weights"),
        py::arg("rope_cos"),
        py::arg("rope_sin"),
        py::arg("scratch_norm"),
        py::arg("scratch_gate"),
        py::arg("scratch_up"),
        py::arg("rms_norm_eps"),
        py::arg("qkv_bias_opt") = std::nullopt,
        py::arg("q_norm_weights_opt") = std::nullopt,
        py::arg("k_norm_weights_opt") = std::nullopt
    );
    m.def(
        "prefill_moe_forward",
        &qimeng_prefill::prefill_moe_forward,
        "Full multi-layer Shared + Routed MoE prefill + LMHead forward",
        py::arg("hidden_states_seq"),
        py::arg("prefill_q_seq"),
        py::arg("k_cache"),
        py::arg("v_cache"),
        py::arg("hidden_states_last"),
        py::arg("logits_out"),
        py::arg("prompt_lens"),
        py::arg("attn_norm_weights"),
        py::arg("qkv_weights"),
        py::arg("qkv_bias_opt"),
        py::arg("o_proj_weights"),
        py::arg("mlp_norm_weights"),
        py::arg("router_weights"),
        py::arg("shared_gate_proj_weights"),
        py::arg("shared_up_proj_weights"),
        py::arg("shared_down_proj_weights"),
        py::arg("shared_gate_weights"),
        py::arg("expert_gate_up_weights"),
        py::arg("expert_down_weights"),
        py::arg("lm_head_norm_weights"),
        py::arg("lm_head_weights"),
        py::arg("rope_cos"),
        py::arg("rope_sin"),
        py::arg("routed_out_last_opt") = std::nullopt,
        py::arg("shared_out_last_opt") = std::nullopt,
        py::arg("expert_indices_last_opt") = std::nullopt,
        py::arg("expert_weights_last_opt") = std::nullopt,
        py::arg("top_k") = 4,
        py::arg("norm_topk_prob") = false,
        py::arg("rms_norm_eps") = 1e-6
    );
    m.def("rmsnorm_bf16", &qimeng_prefill::rmsnorm_bf16, "Fused BF16 RMSNorm");
    m.def("fused_residual_add_rmsnorm_bf16", &qimeng_prefill::fused_residual_add_rmsnorm_bf16,
          "Fused in-place Residual Add + BF16 RMSNorm");
    m.def("swiglu_inplace_bf16", &qimeng_prefill::swiglu_inplace_bf16, "Fused in-place BF16 SwiGLU");
}
