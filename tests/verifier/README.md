# Hierarchical Verifier

`tests/verifier/` contains the verification suite validating `qimeng_megakernel/models/` against Hugging Face, PyTorch fused, and Python VM references.

## Structure

- `common/`: shared numeric comparison, tolerance decision tables, stage/gate configs, generation checks, and unit tests (`common/tests/`).
- `LLM/`: end-to-end greedy generation checks against Hugging Face across all 5 LLMs on A100 and H100 (`e2e_generate/`), shared CUDA prefill verification (`test_cuda_prefill.py`), plus operator/layer/module `fused_to_pyvm/` and `pyvm_to_megakernel/` checks for Llama 3.2 1B A100.
- `VLA/pi/pi0/`: Pi0 preprocessing invariant unit tests (`test_preprocess_invariants.py`) and end-to-end action rollout checks against OpenPI (`e2e_generate/`).

## Running

```bash
# Verifier unit tests (CPU-only)
"$QIMENG_PYTHON" -m pytest -q tests/verifier/common/tests

# Llama 3.2 1B H100 E2E check
export MODEL_LLAMA3_2_1B="/path/to/Llama-3.2-1B-Instruct"
"$QIMENG_PYTHON" -m pytest -q \
  tests/verifier/LLM/llama/llama3_2__1b/H100/single_batch/e2e_generate
```
