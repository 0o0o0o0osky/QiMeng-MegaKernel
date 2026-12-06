# QiMeng-MegaKernel

**QiMeng-MegaKernel** provides the generated CUDA MegaKernels, runtime, and hierarchical verification suite for *"QiMeng-MegaKernel: LLMs Optimizing LLM Inference via Automated MegaKernel Generation"*, supporting LLM and VLA inference on NVIDIA **A100 (SM80)** and **H100 (SM90a)** GPUs. The Python package is `qimeng_megakernel`.

## Supported Models

| Family | Model | Hardware | Batch Size / Config |
|---|---|---|---|
| LLM | Llama 3.2 1B | A100, H100 | `1–16` |
| LLM | Llama 3.2 3B | A100, H100 | `1–16` |
| LLM | Qwen3 0.6B | A100, H100 | `1–16` |
| LLM | Qwen2.5 3B | A100, H100 | `1–16` |
| LLM | Qwen1.5 MoE A2.7B | A100, H100 | `1–16` |
| VLA | Pi0 | A100, H100 | `1–3` views, chunk `10 / 20 / 50` |

All 5 LLMs also share an optional BF16 CUDA prefill extension (`qimeng_megakernel/models/LLM/prefill_kernel`); when not compiled, prefill automatically falls back to PyTorch.

## Installation

Clone the repository and install in editable mode (no submodules required):

```bash
conda create -n qimeng_megakernel python=3.11 -y
conda activate qimeng_megakernel

# Install CUDA-enabled PyTorch compatible with your driver and toolkit first.
python -m pip install -e '.[dev]'

export QIMENG_ROOT="$PWD"
export QIMENG_PYTHON="$(command -v python)"
export CUDA_HOME=/usr/local/cuda
```

Toolchain requirements:

- **H100 (`sm_90a`, 132 SMs)**: C++20 compiler and CUDA toolkit (`nvcc` supporting `sm_90a`).
- **A100 (`sm_80`, 108 SMs)**: C++20 compiler and CUDA toolkit (`nvcc` supporting `sm_80`).

Use the same Python/PyTorch environment for both compiling and running the CUDA kernels.

## LLM Usage

Prepare a local Hugging Face checkpoint directory containing `config.json`, tokenizer files, and safetensors weights.

### Quick Start

```bash
export TARGET_MODEL_PATH="/path/to/any-supported-checkpoint"

# Auto-detect GPU (H100 or A100), single-batch (B=1)
bash examples/run_llm.sh "$TARGET_MODEL_PATH"

# Multi-batch (B=8) on H100
bash examples/run_llm.sh "$TARGET_MODEL_PATH" --hardware H100 --batch-size 8

# Explicit A100 single-batch (B=1)
bash examples/run_llm.sh "$TARGET_MODEL_PATH" --hardware A100
```

[examples/run_llm.sh](examples/run_llm.sh) detects the model from `config.json` (supporting all 5 LLMs), registers the local path in `registry.local.json`, compiles the selected CUDA kernel, and runs inference. Subsequent runs reuse the compiled kernel.

### Running Any Supported LLM

1. **Compile the target decode kernel** (`single_batch` is used for `B=1`, `multi_batch` for `B=2..16`):

   ```bash
   make -C qimeng_megakernel/models/LLM/qwen/qwen3__0_6b/H100/single_batch/decode_kernel \
     QIMENG_PYTHON="$QIMENG_PYTHON" CUDA_HOME="$CUDA_HOME"

   # Optional shared BF16 CUDA prefill extension:
   make -C qimeng_megakernel/models/LLM/prefill_kernel \
     QIMENG_PYTHON="$QIMENG_PYTHON" CUDA_HOME="$CUDA_HOME"
   ```

2. **Register custom checkpoint paths** (optional; see `qimeng_megakernel/models/LLM/README_registry.md`). If your directory name does not match a built-in model key, copy `qimeng_megakernel/models/LLM/registry.local.json.example` to `registry.local.json` and map your local path to its model key (`llama-3.2-1b`, `llama-3.2-3b`, `qwen3-0.6b`, `qwen2.5-3b`, or `qwen1.5-moe-a2.7b`).

3. **Run inference via `examples.llm`** (`--hardware auto` selects A100 or H100 automatically):

   ```bash
   # Raw text completion
   "$QIMENG_PYTHON" -m examples.llm \
     --model "$TARGET_MODEL_PATH" --hardware auto --route mk \
     --prompt 'The capital of France is' --raw --max-new-tokens 64 --timing

   # Chat formatting (for Instruct checkpoints)
   "$QIMENG_PYTHON" -m examples.llm \
     --model "$TARGET_MODEL_PATH" --hardware auto --route mk \
     --prompt 'Explain what a megakernel is in two sentences.' --max-new-tokens 64

   # Multi-batch decode (B=4)
   "$QIMENG_PYTHON" -m examples.llm \
     --model "$TARGET_MODEL_PATH" --hardware auto --route mk \
     --batch-size 4 --raw --max-new-tokens 64 --timing
   ```

   Use `--route mk` for MegaKernel inference (`fused`, `python_vm`, and `hf` provide reference routes).

## Pi0 VLA Usage

Install the `vla` extra (`h5py`), compile the A100 or H100 Pi0 kernel, and run `examples.pi0`:

```bash
python -m pip install -e '.[vla]'

# Compile for H100 or A100:
make -C qimeng_megakernel/models/VLA/pi/pi0/H100/kernel QIMENG_PYTHON="$QIMENG_PYTHON"
# or:
make -C qimeng_megakernel/models/VLA/pi/pi0/A100/kernel QIMENG_PYTHON="$QIMENG_PYTHON"

export PI0_CKPT="/path/to/pi0_checkpoint_dir"        # contains model.safetensors and assets/**/norm_stats.json
export PI0_TOKENIZER="/path/to/paligemma_tokenizer"  # SentencePiece tokenizer directory or .model file
export PI0_LIBERO_HDF5="/path/to/libero_demo.hdf5"

"$QIMENG_PYTHON" -m examples.pi0 --views 2 --chunk 10
```

See [examples/README.md](examples/README.md) for additional CLI flags.

## Testing, Verification & Benchmarking

Run unit tests:

```bash
"$QIMENG_PYTHON" -m pytest -q tests/test_registry_and_schedules.py
```

Run verifier unit tests (see [tests/verifier/README.md](tests/verifier/README.md)):

```bash
"$QIMENG_PYTHON" -m pytest -q tests/verifier/common/tests
```

Run GPU end-to-end greedy decode checks for a registered LLM checkpoint (`B=1` and `B=4`):

```bash
QIMENG_TEST_MODEL="$TARGET_MODEL_PATH" QIMENG_TEST_HARDWARE=auto \
  "$QIMENG_PYTHON" -m pytest -q tests/test_llm_e2e.py
```

Or run the Llama 3.2 1B E2E verification suite (128 / 256 / 512 / 1024 tokens against Hugging Face):

```bash
export MODEL_LLAMA3_2_1B="$TARGET_MODEL_PATH"
"$QIMENG_PYTHON" -m pytest -q \
  tests/verifier/LLM/llama/llama3_2__1b/H100/single_batch/e2e_generate
```

Run decode throughput benchmarks (`--hardware auto|H100|A100`, `--batch-sizes 1,4,8,16`):

```bash
"$QIMENG_PYTHON" -m benchmarks.llm_decode \
  --model-path "$TARGET_MODEL_PATH" --hardware auto \
  --batch-sizes 1,16 --output-lengths 128,256 \
  --warmup-iters 2 --bench-iters 5 --out /tmp/qimeng-llama1b-benchmark.json
```

## Repository Layout

| Path | Purpose |
|---|---|
| `qimeng_megakernel/include/megakernel/` | Shared CUDA headers (`common/`, `sm80/`, `sm90/`) |
| `qimeng_megakernel/models/` | LLM and Pi0 VLA runtimes and kernels (`A100` & `H100`) |
| `qimeng_megakernel/skeletons/` | Hardware-agnostic optimization skeletons (`gemv.cuh`, `gemm.cuh`, `attention.cuh`, `executor.cuh`) |
| `examples/` | CLI entry points (`run_llm.sh`, `llm.py`, `pi0.py`) |
| `benchmarks/` | LLM decode benchmark (`llm_decode.py`) |
| `tests/` | Unit tests, GPU E2E checks, and hierarchical verification suite (`tests/verifier/`) |

## License

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for license terms, copyright attribution, and third-party notices.
