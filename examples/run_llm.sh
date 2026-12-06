#!/usr/bin/env bash
# Build, register, and run any supported LLM MegaKernel route (A100 or H100).
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: bash examples/run_llm.sh /path/to/model [--hardware auto|A100|H100] [--batch-size N] [examples.llm options]" >&2
    exit 2
fi
export TARGET_MODEL_PATH="$1"
shift

HARDWARE="${HARDWARE:-auto}"
BATCH_SIZE=1
PROMPTS_FILE=""
HAS_HARDWARE_ARG=0
HAS_PROMPT_ARG=0
HAS_FORMAT_ARG=0
EXTRA_ARGS=("$@")
for ((i = 0; i < ${#EXTRA_ARGS[@]}; i++)); do
    arg="${EXTRA_ARGS[$i]}"
    case "$arg" in
        --hardware)
            if (( i + 1 < ${#EXTRA_ARGS[@]} )); then
                HARDWARE="${EXTRA_ARGS[$((i + 1))]}"
                HAS_HARDWARE_ARG=1
            fi
            ;;
        --hardware=*)
            HARDWARE="${arg#--hardware=}"
            HAS_HARDWARE_ARG=1
            ;;
        --batch-size)
            if (( i + 1 < ${#EXTRA_ARGS[@]} )); then
                BATCH_SIZE="${EXTRA_ARGS[$((i + 1))]}"
            fi
            ;;
        --batch-size=*)
            BATCH_SIZE="${arg#--batch-size=}"
            ;;
        --prompts-file)
            if (( i + 1 < ${#EXTRA_ARGS[@]} )); then
                PROMPTS_FILE="${EXTRA_ARGS[$((i + 1))]}"
                HAS_PROMPT_ARG=1
            fi
            ;;
        --prompts-file=*)
            PROMPTS_FILE="${arg#--prompts-file=}"
            HAS_PROMPT_ARG=1
            ;;
        --prompt|--prompt=*)
            HAS_PROMPT_ARG=1
            ;;
        --raw|--thinking|--no-thinking)
            HAS_FORMAT_ARG=1
            ;;
    esac
done

export QIMENG_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export QIMENG_PYTHON="${QIMENG_PYTHON:-python}"
cd "$QIMENG_ROOT"

if [[ -n "$PROMPTS_FILE" ]]; then
    BATCH_SIZE="$("$QIMENG_PYTHON" - "$PROMPTS_FILE" <<'PY'
import sys
from pathlib import Path
lines = [line.strip() for line in Path(sys.argv[1]).read_text().splitlines() if line.strip()]
print(len(lines))
PY
)"
fi

if [[ "$HARDWARE" == "auto" ]]; then
    HARDWARE="$("$QIMENG_PYTHON" - <<'PY'
import torch
if not torch.cuda.is_available():
    print("A100")
else:
    cap = torch.cuda.get_device_capability(0)
    if cap == (9, 0):
        print("H100")
    elif cap == (8, 0):
        print("A100")
    else:
        name = torch.cuda.get_device_name(0).upper()
        if "H100" in name or "H800" in name:
            print("H100")
        elif "A100" in name or "A800" in name:
            print("A100")
        else:
            raise SystemExit(f"unsupported GPU for --hardware auto: {name} (compute {cap[0]}.{cap[1]})")
PY
)"
fi

if [[ "$HARDWARE" != "A100" && "$HARDWARE" != "H100" ]]; then
    echo "Unsupported --hardware value: $HARDWARE (expected auto, A100, or H100)" >&2
    exit 2
fi

BATCH_DIR="single_batch"
if (( BATCH_SIZE > 1 )); then
    BATCH_DIR="multi_batch"
fi

# Detect supported model from config.json and register in gitignored registry.local.json.
MODEL_REL="$("$QIMENG_PYTHON" - <<'PY'
import json
import os
from pathlib import Path

SIGNATURES = {
    ("llama", 2048, 16, 32, 8, 128256): ("llama-3.2-1b", "llama/llama3_2__1b"),
    ("llama", 3072, 28, 24, 8, 128256): ("llama-3.2-3b", "llama/llama3_2__3b"),
    ("qwen3", 1024, 28, 16, 8, 151936): ("qwen3-0.6b", "qwen/qwen3__0_6b"),
    ("qwen2", 2048, 36, 16, 2, 151936): ("qwen2.5-3b", "qwen/qwen2_5__3b"),
    ("qwen2_moe", 2048, 24, 16, 16, 151936): ("qwen1.5-moe-a2.7b", "qwen/qwen1_5_moe_a2_7b"),
}

model = Path(os.environ["TARGET_MODEL_PATH"]).expanduser().resolve()
cfg = json.loads((model / "config.json").read_text())
sig = (
    cfg.get("model_type"),
    cfg.get("hidden_size"),
    cfg.get("num_hidden_layers"),
    cfg.get("num_attention_heads"),
    cfg.get("num_key_value_heads"),
    cfg.get("vocab_size"),
)
if sig not in SIGNATURES:
    raise SystemExit(f"Unsupported model config.json signature: {sig!r}")
model_key, rel_dir = SIGNATURES[sig]

registry = Path("qimeng_megakernel/models/LLM/registry.local.json")
data = json.loads(registry.read_text()) if registry.exists() else {}
data[str(model)] = model_key
registry.write_text(json.dumps(data, indent=2) + "\n")
print(rel_dir)
PY
)"

make -C "qimeng_megakernel/models/LLM/${MODEL_REL}/${HARDWARE}/${BATCH_DIR}/decode_kernel" \
    -j2 QIMENG_PYTHON="$QIMENG_PYTHON" CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"
make -C "qimeng_megakernel/models/LLM/prefill_kernel" \
    -j2 GPU="$HARDWARE" QIMENG_PYTHON="$QIMENG_PYTHON" CUDA_HOME="${CUDA_HOME:-/usr/local/cuda}"

CMD=(
    "$QIMENG_PYTHON" -m examples.llm
    --model "$TARGET_MODEL_PATH" --route mk
    --max-new-tokens 32
)
if (( HAS_PROMPT_ARG == 0 )); then
    CMD+=(--prompt "The capital of France is")
fi
if (( HAS_FORMAT_ARG == 0 )); then
    CMD+=(--raw)
fi
if (( HAS_HARDWARE_ARG == 0 )); then
    CMD+=(--hardware "$HARDWARE")
fi
CMD+=("$@")
exec "${CMD[@]}"
