"""Lightweight CPU unit tests for QiMeng-MegaKernel registry, headers, and schedules."""
from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks.llm_decode import has_gibberish, repetition_period
from qimeng_megakernel.models.LLM import registry

REPO_ROOT = Path(__file__).resolve().parent.parent
INCLUDE_ROOT = REPO_ROOT / "qimeng_megakernel" / "include" / "megakernel"

SUPPORTED_MODELS = (
    "llama-3.2-1b",
    "llama-3.2-3b",
    "qwen3-0.6b",
    "qwen2.5-3b",
    "qwen1.5-moe-a2.7b",
)


def test_shared_skeleton_headers_exist() -> None:
    expected = [
        "common/barrier.cuh",
        "common/embed_argmax.cuh",
        "common/executor.cuh",
        "common/mb_attention.cuh",
        "common/tensor_view.cuh",
        "common/torch_helpers.cuh",
        "common/warp_projection.cuh",
        "sm80/attention.cuh",
        "sm80/gemv.cuh",
        "sm80/mb_attention.cuh",
        "sm80/mma_cpasync.cuh",
        "sm90/attention.cuh",
        "sm90/bulk_gemv.cuh",
        "sm90/mbarrier.cuh",
        "sm90/wgmma_tma.cuh",
    ]
    for rel in expected:
        assert (INCLUDE_ROOT / rel).is_file(), f"Missing shared header: {rel}"


@pytest.mark.parametrize("model_key", SUPPORTED_MODELS)
@pytest.mark.parametrize("hardware", ("A100", "H100"))
@pytest.mark.parametrize("batch_size", (1, 8))
def test_all_20_llm_decode_routes_resolve(
    model_key: str, hardware: str, batch_size: int
) -> None:
    sched = registry.import_decode_schedule(
        model_key, hardware=hardware, batch_size=batch_size
    )
    assert sched.scheduler is not None
    assert callable(sched.call_mk)
    assert callable(sched.call_mk_greedy)
    assert sched.globs_cls is not None


def test_benchmark_text_diagnostics() -> None:
    assert not has_gibberish("The Eiffel Tower is located in Paris.")
    assert has_gibberish("")
    assert has_gibberish("hello \ufffd world")
    assert repetition_period("The quick brown fox jumps over the lazy dog.") is None
    assert repetition_period("abcdef12" * 4) == 8


def test_all_verifier_configs_point_to_models_tree() -> None:
    import importlib

    modules = [
        "tests.verifier.LLM.llama.llama3_2__1b.A100.verifier_config",
        "tests.verifier.LLM.llama.llama3_2__1b.H100.verifier_config",
        "tests.verifier.LLM.llama.llama3_2__3b.A100.verifier_config",
        "tests.verifier.LLM.llama.llama3_2__3b.H100.verifier_config",
        "tests.verifier.LLM.qwen.qwen3__0_6b.A100.verifier_config",
        "tests.verifier.LLM.qwen.qwen3__0_6b.H100.verifier_config",
        "tests.verifier.LLM.qwen.qwen2_5__3b.A100.verifier_config",
        "tests.verifier.LLM.qwen.qwen2_5__3b.H100.verifier_config",
        "tests.verifier.LLM.qwen.qwen1_5_moe_a2_7b.A100.verifier_config",
        "tests.verifier.LLM.qwen.qwen1_5_moe_a2_7b.H100.verifier_config",
        "tests.verifier.VLA.pi.pi0.A100.verifier_config",
        "tests.verifier.VLA.pi.pi0.H100.verifier_config",
    ]
    for mod_name in modules:
        mod = importlib.import_module(mod_name)
        for cfg_name in ("CONFIG", "MULTI_BATCH_CONFIG"):
            cfg = getattr(mod, cfg_name, None)
            if cfg is None or cfg.kernel_dirs is None:
                continue
            model_dir = cfg.kernel_dirs.model_side.resolve()
            ver_dir = cfg.kernel_dirs.verifier_side.resolve()
            assert model_dir == ver_dir, f"{mod_name}.{cfg_name}: expected single kernel dir"
            assert (model_dir / "Makefile").is_file(), f"Missing Makefile in {model_dir}"
