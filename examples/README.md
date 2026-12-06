# Examples

This directory contains inference CLI entry points. Tests and hierarchical
verification live in [`tests/`](../tests/), and LLM decode benchmarking lives in
[`benchmarks/llm_decode.py`](../benchmarks/llm_decode.py).

- `run_llm.sh` — One-command build, registration, and inference helper for all 5 supported LLMs (`--hardware auto|A100|H100`, `--batch-size 1..16`).
- `llm.py` — LLM inference entry point (`--route {hf,fused,python_vm,mk}`, `--hardware {auto,A100,H100}`).
- `pi0.py` — Pi0 VLA action-inference entry point on A100 or H100.

## Running LLMs (`llm.py`)

All 5 supported LLMs (`Llama-3.2-1B`, `Llama-3.2-3B`, `Qwen3-0.6B`, `Qwen2.5-3B`,
`Qwen1.5-MoE-A2.7B`) support single-batch (`B=1`) and multi-batch (`B=2..16`)
decode on A100 (SM80) and H100 (SM90a). Build the MegaKernel for your target
model and GPU (example: Llama-3.2-1B):

```bash
# A100 (SM80) single-batch / multi-batch
make -C qimeng_megakernel/models/LLM/llama/llama3_2__1b/A100/single_batch/decode_kernel QIMENG_PYTHON="$QIMENG_PYTHON"
make -C qimeng_megakernel/models/LLM/llama/llama3_2__1b/A100/multi_batch/decode_kernel QIMENG_PYTHON="$QIMENG_PYTHON"

# H100 (SM90) single-batch / multi-batch
make -C qimeng_megakernel/models/LLM/llama/llama3_2__1b/H100/single_batch/decode_kernel QIMENG_PYTHON="$QIMENG_PYTHON"
make -C qimeng_megakernel/models/LLM/llama/llama3_2__1b/H100/multi_batch/decode_kernel QIMENG_PYTHON="$QIMENG_PYTHON"

# Shared CUDA prefill extension
make -C qimeng_megakernel/models/LLM/prefill_kernel QIMENG_PYTHON="$QIMENG_PYTHON"
```

Run inference (`--hardware auto` selects A100 or H100 automatically):

```bash
"$QIMENG_PYTHON" -m examples.llm \
    --model /path/to/Llama-3.2-1B-Instruct \
    --route mk \
    --hardware auto \
    --batch-size 1 \
    --max-new-tokens 128 \
    --timing
```

Supported CLI options: `--model`, `--route {hf,fused,python_vm,mk}`, `--hardware {auto,A100,H100}`,
`--device`, `--prompt`, `--prompts-file`, `--batch-size`, `--max-new-tokens`, `--raw`,
`--thinking` / `--no-thinking`, `--timing`.

For fixed-length throughput sweeps (`128,256,512,1024`):

```bash
"$QIMENG_PYTHON" -m benchmarks.llm_decode \
    --model-path /path/to/Llama-3.2-1B-Instruct \
    --hardware auto \
    --batch-sizes 1 \
    --output-lengths 128,256,512,1024
```

## Running Pi0 VLA (`pi0.py`)

`examples/pi0.py` reads a LIBERO HDF5 observation (requires `h5py`, provided by the `vla`
extra) and runs the Pi0 persistent kernel on A100 or H100:

```bash
python -m pip install -e '.[vla]'

# Build the Pi0 kernel (A100 or H100):
make -C qimeng_megakernel/models/VLA/pi/pi0/A100/kernel QIMENG_PYTHON="$QIMENG_PYTHON"
# or
make -C qimeng_megakernel/models/VLA/pi/pi0/H100/kernel QIMENG_PYTHON="$QIMENG_PYTHON"

export PI0_CKPT="/path/to/pi0_checkpoint_dir"        # contains model.safetensors and assets/**/norm_stats.json
export PI0_TOKENIZER="/path/to/paligemma_tokenizer"  # SentencePiece tokenizer directory or .model file
export PI0_LIBERO_HDF5="/path/to/libero_demo.hdf5"

"$QIMENG_PYTHON" -m examples.pi0 --views 2 --chunk 10
```

When `--views 3` is selected on LIBERO observations (which provide two cameras), the
preprocessing path reuses the wrist view for the third camera slot.
