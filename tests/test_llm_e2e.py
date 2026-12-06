"""GPU end-to-end greedy decode verification for any registered LLM checkpoint.

Usage:
    QIMENG_TEST_MODEL=/path/to/Llama-3.2-1B-Instruct \
    QIMENG_TEST_HARDWARE=H100 \
    pytest -q tests/test_llm_e2e.py
"""
from __future__ import annotations

import os

import pytest
import torch

from qimeng_megakernel.models.LLM.decode import decode as llm_decode
from qimeng_megakernel.models.LLM.inference import InferenceConfig, run_prefill_fused

MODEL_PATH = os.environ.get("QIMENG_TEST_MODEL", "").strip()
HARDWARE = os.environ.get("QIMENG_TEST_HARDWARE", "auto").strip()
PROMPT = "The quick brown fox jumps over the lazy dog. " * 8


def _resolve_hardware() -> str:
    if HARDWARE != "auto":
        return HARDWARE
    if not torch.cuda.is_available():
        return "A100"
    cap = torch.cuda.get_device_capability(0)
    if cap == (9, 0):
        return "H100"
    if cap == (8, 0):
        return "A100"
    name = torch.cuda.get_device_name(0).upper()
    if "H100" in name or "H800" in name:
        return "H100"
    if "A100" in name or "A800" in name:
        return "A100"
    pytest.skip(f"Unsupported GPU for --hardware auto: {name} (compute {cap[0]}.{cap[1]})")


@pytest.mark.gpu
@pytest.mark.parametrize("batch_size", (1, 4))
def test_mk_matches_fused_reference(batch_size: int, monkeypatch: pytest.MonkeyPatch) -> None:
    if not MODEL_PATH:
        pytest.skip("Set QIMENG_TEST_MODEL=/path/to/checkpoint to run GPU E2E tests.")
    if not torch.cuda.is_available():
        pytest.skip("CUDA device required.")

    hardware = _resolve_hardware()
    cfg = InferenceConfig(
        model=MODEL_PATH,
        device="cuda:0",
        torch_dtype="bfloat16",
        max_input_len=128,
        add_special_tokens=True,
    )
    prompts = [PROMPT] * batch_size
    steps = 16

    prefill_ref = run_prefill_fused(
        config=cfg, prompts=prompts, hardware=hardware, max_new_tokens=steps
    )
    ref = llm_decode(
        MODEL_PATH,
        prefill=prefill_ref,
        max_new_tokens=steps,
        decode_route="fused",
        hardware=hardware,
        ignore_eos=True,
        greedy_fast=True,
    )["new_tokens"]

    for fused_greedy in ("1", "0"):
        monkeypatch.setenv("QIMENG_FUSED_GREEDY", fused_greedy)
        prefill_mk = run_prefill_fused(
            config=cfg, prompts=prompts, hardware=hardware, max_new_tokens=steps
        )
        out = llm_decode(
            MODEL_PATH,
            prefill=prefill_mk,
            max_new_tokens=steps,
            decode_route="mk",
            hardware=hardware,
            ignore_eos=True,
            greedy_fast=True,
        )["new_tokens"]
        assert torch.equal(out, ref), (
            f"Token mismatch for B={batch_size}, QIMENG_FUSED_GREEDY={fused_greedy}"
        )
