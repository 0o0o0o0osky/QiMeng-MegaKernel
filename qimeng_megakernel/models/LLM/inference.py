from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from qimeng_megakernel.models.LLM.decode import decode as llm_decode
from qimeng_megakernel.models.LLM.prefill import (
    InferenceConfig,
    PrefillOutput,
    _dtype_from_str,
    get_or_load_hf_model,
    run_prefill,
    run_prefill_fused,
)
from qimeng_megakernel.models.LLM.preprocess import (
    preprocess_decode as llm_preprocess_decode,
)


@dataclass
class InferenceOutput:
    prefill: PrefillOutput
    decode_prep: Any | None = None
    decode_output: Any | None = None


def run_inference(
    config: InferenceConfig,
    prompts: list[str],
    *,
    enable_decode: bool = False,
    debug: bool = False,
    debug_max_new_tokens: int = 0,
    **decode_kwargs: Any,
) -> InferenceOutput:
    """Run LLM prefill and optional decode through the selected route."""
    decode_route = decode_kwargs.get("decode_route", "hf")
    non_hf = decode_route in {"fused", "python_vm", "mk"}
    loaded_model = None
    if enable_decode and not non_hf:
        loaded_model = get_or_load_hf_model(
            config.model,
            device=config.device,
            torch_dtype=_dtype_from_str(config.torch_dtype),
        )

    hardware = decode_kwargs.get("hardware", "A100")
    if enable_decode and non_hf:
        try:
            prefill = run_prefill_fused(
                config=config,
                prompts=prompts,
                loaded_model=loaded_model,
                hardware=hardware,
                max_new_tokens=debug_max_new_tokens if debug_max_new_tokens > 0 else None,
            )
        except NotImplementedError as exc:
            raise NotImplementedError(
                "Non-HF decode routes require fused prefill and must not fallback to HF prefill. "
                f"route={decode_route}, hardware={hardware}, model={config.model}."
            ) from exc
    else:
        prefill = run_prefill(config=config, prompts=prompts, loaded_model=loaded_model)

    if decode_route == "mk":
        print("[mk] Prefill done; entering decode path.", flush=True)

    if not enable_decode:
        decode_prep = (
            llm_preprocess_decode(
                config.model,
                prefill=prefill,
                debug=debug,
                max_new_tokens=debug_max_new_tokens if debug_max_new_tokens > 0 else None,
                **decode_kwargs,
            )
            if debug
            else None
        )
        return InferenceOutput(prefill=prefill, decode_prep=decode_prep)

    if decode_route == "mk":
        print("[mk] Running decode (mk path).", flush=True)
    call_kw = dict(decode_kwargs)
    if decode_route != "hf" and loaded_model is not None:
        call_kw["loaded_model"] = loaded_model
    decode_out = llm_decode(
        config.model,
        prefill=prefill,
        max_new_tokens=debug_max_new_tokens,
        debug=debug,
        **call_kw,
    )
    return InferenceOutput(prefill=prefill, decode_output=decode_out)
