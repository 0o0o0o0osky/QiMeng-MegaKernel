from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any, Callable

import torch

from qimeng_megakernel.models.LLM import cuda_prefill
from qimeng_megakernel.models.LLM.decode_state import advance_decode_state
from qimeng_megakernel.models.LLM.prefill import PrefillOutput, get_or_load_hf_model
from qimeng_megakernel.models.LLM.preprocess import (
    _pad_kv_cache_to_len,
    preprocess_decode as llm_preprocess_decode,
)
from qimeng_megakernel.models.LLM.registry import (
    import_decode_schedule,
    import_pyvm_instruction_modules,
)
from qimeng_megakernel.models.instruction import run_pyvm_sequence

_NON_PREPROCESS_KWARGS = frozenset(
    {
        "eos_token_check_interval",
        "eos_token_ids",
        "debug",
        "mk_dir",
        "greedy_fast",
        "cuda_graph",
        "stream_decode",
    }
)
_NON_HF_GENERATE_KWARGS = (
    "hardware",
    "arch",
    "stream_decode",
    "decode_route",
    "decode_time",
    "memory",
    "ignore_eos",
    "greedy_fast",
    "cuda_graph",
)


def _get_decode_schedule(model_name: str, hardware: str, batch_size: int = 1):
    return import_decode_schedule(model_name, hardware, batch_size=batch_size)


def _load_hf_model(model_name: str, *, device: torch.device, dtype: torch.dtype):
    return get_or_load_hf_model(model_name, device=str(device), torch_dtype=dtype)


def _empty_decode_output(prefill: PrefillOutput) -> dict[str, torch.Tensor]:
    batch_size = int(prefill.input_ids.shape[0])
    return {
        "generated_ids": prefill.input_ids,
        "new_tokens": prefill.input_ids.new_empty((batch_size, 0)),
        "per_row_new_tokens": prefill.input_ids.new_zeros(batch_size, dtype=torch.long),
    }


def _extract_sampling_kwargs(kwargs: dict[str, Any]) -> dict[str, Any]:
    return {
        "temperature": float(kwargs.get("temperature", 0.0)),
        "top_p": float(kwargs.get("top_p", 1.0)),
        "top_k": int(kwargs.get("top_k", 0) or 0),
        "min_p": float(kwargs.get("min_p", 0.0)),
        "presence_penalty": float(kwargs.get("presence_penalty", 0.0)),
    }


def _is_greedy_sampling(sampling: dict[str, Any]) -> bool:
    return (
        sampling["temperature"] <= 0.0
        and sampling["top_p"] >= 1.0
        and sampling["top_k"] <= 0
        and sampling["min_p"] <= 0.0
        and sampling["presence_penalty"] == 0.0
    )


def _sample_logits(
    logits: torch.Tensor,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    presence_penalty: float = 0.0,
    generated_ids: torch.Tensor | None = None,
) -> torch.Tensor:
    """Sample next token id(s) from [vocab] or [B, vocab] logits; fast argmax when greedy."""
    if logits.dim() == 2 and logits.shape[0] > 1:
        B, V = logits.shape
        is_greedy = temperature <= 0 or (
            top_p >= 1.0 and (top_k <= 0 or top_k >= V) and min_p <= 0.0
        )
        if is_greedy and (
            presence_penalty == 0.0 or generated_ids is None or generated_ids.numel() == 0
        ):
            return torch.argmax(logits, dim=-1)
        return torch.stack(
            [
                _sample_logits(
                    logits[b],
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    presence_penalty=presence_penalty,
                    generated_ids=(
                        generated_ids[b : b + 1]
                        if generated_ids is not None and generated_ids.numel() > 0
                        else None
                    ),
                )
                for b in range(B)
            ],
            dim=0,
        )

    if logits.dim() == 2:
        logits = logits.squeeze(0)
    is_greedy = temperature <= 0 or (
        top_p >= 1.0 and (top_k <= 0 or top_k >= logits.numel()) and min_p <= 0.0
    )
    if is_greedy and (
        presence_penalty == 0.0 or generated_ids is None or generated_ids.numel() == 0
    ):
        return torch.argmax(logits, dim=-1, keepdim=True).squeeze(-1)

    logits = logits.float().clone()
    if presence_penalty != 0.0 and generated_ids is not None and generated_ids.numel() > 0:
        logits[generated_ids.flatten().unique()] -= presence_penalty
    if is_greedy:
        return torch.argmax(logits, dim=-1, keepdim=True).squeeze(-1)

    logits = logits / max(temperature, 1e-8)
    probs = torch.softmax(logits, dim=-1)
    if min_p > 0.0:
        filtered = torch.where(probs >= min_p, probs, torch.zeros_like(probs))
        s = filtered.sum()
        probs = filtered / s if s > 1e-9 else torch.softmax(logits, dim=-1)
    if 0 < top_k < logits.numel():
        topk_probs, topk_idx = torch.topk(probs, top_k, dim=-1)
        filtered = torch.zeros_like(probs).scatter_(-1, topk_idx, topk_probs)
        s = filtered.sum()
        if s > 1e-9:
            probs = filtered / s
    if top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True, dim=-1)
        mask = (torch.cumsum(sorted_probs, dim=-1) - sorted_probs) > top_p
        sorted_probs = torch.where(mask, torch.zeros_like(sorted_probs), sorted_probs)
        filtered = torch.zeros_like(probs).scatter_(-1, sorted_idx, sorted_probs)
        s = filtered.sum()
        probs = filtered / s if s > 1e-9 else torch.softmax(logits, dim=-1)

    return torch.multinomial(probs.clamp(min=1e-9), num_samples=1, replacement=True).squeeze(-1)


def _count_generated_tokens_per_row(
    new_tokens: torch.Tensor,
    eos_token_ids: list[int] | None = None,
) -> torch.Tensor:
    """Count generated tokens per row, including the first EOS token when present."""
    if new_tokens.ndim == 1:
        new_tokens = new_tokens.unsqueeze(0)
    batch_size = int(new_tokens.shape[0])
    if new_tokens.numel() == 0:
        return torch.zeros(batch_size, dtype=torch.long, device=new_tokens.device)
    counts = torch.full(
        (batch_size,),
        int(new_tokens.shape[1]),
        dtype=torch.long,
        device=new_tokens.device,
    )
    if not eos_token_ids:
        return counts
    eos_set = {int(tid) for tid in eos_token_ids}
    for b in range(batch_size):
        for j, tid in enumerate(new_tokens[b].tolist()):
            if int(tid) in eos_set:
                counts[b] = j + 1
                break
    return counts


def _pad_decode_kv_cache_to_len(globs: Any, target_seq_len: int) -> None:
    """Grow optional B-capacity decode KV storage while preserving its prefix."""
    k_cache = getattr(globs, "k_cache_decode", None)
    v_cache = getattr(globs, "v_cache_decode", None)
    if k_cache is None and v_cache is None:
        return
    if k_cache is None or v_cache is None:
        raise ValueError("k_cache_decode and v_cache_decode must be allocated together")
    if k_cache.ndim != 5 or tuple(v_cache.shape) != tuple(k_cache.shape):
        raise ValueError(
            "decode KV caches must share [layers, capacity, kv_heads, seq, head_dim] shape"
        )
    current_seq_len = int(k_cache.shape[3])
    if target_seq_len <= current_seq_len:
        return
    for name, cache in (("k_cache_decode", k_cache), ("v_cache_decode", v_cache)):
        shape = list(cache.shape)
        shape[3] = target_seq_len
        padded = cache.new_zeros(shape)
        padded[:, :, :, :current_seq_len, :].copy_(cache)
        setattr(globs, name, padded)


def _prepare_globs(
    model_name: str,
    prefill: PrefillOutput,
    max_new_tokens: int,
    *,
    provided_model: Any,
    for_mk: bool,
    kwargs: dict[str, Any],
) -> tuple[Any, Any]:
    """Reuse prefill.globs (padding KV caches if needed) or run preprocess_decode."""
    device = prefill.input_ids.device
    dtype = prefill.logits.dtype
    prefill_globs = getattr(prefill, "globs", None)
    if prefill_globs is not None and (
        for_mk or getattr(prefill_globs, "embed_tokens", None) is not None
    ):
        model = None
    else:
        model = (
            provided_model
            if provided_model is not None
            else _load_hf_model(model_name, device=torch.device(device), dtype=dtype)
        )
    if prefill_globs is not None:
        globs = prefill_globs
        target_seq_len = int(prefill.input_ids.shape[1]) + max_new_tokens
        if globs.k_cache.shape[2] < target_seq_len:
            globs.k_cache, globs.v_cache = _pad_kv_cache_to_len(
                globs.k_cache, globs.v_cache, target_seq_len=target_seq_len
            )
        if for_mk:
            _pad_decode_kv_cache_to_len(globs, int(globs.k_cache.shape[2]))
        return globs, model

    pre_kw = {k: v for k, v in kwargs.items() if k not in _NON_PREPROCESS_KWARGS}
    if for_mk:
        pre_kw["for_mk"] = True
    globs = llm_preprocess_decode(
        model_name,
        prefill=prefill,
        loaded_model=model,
        max_new_tokens=max_new_tokens,
        **pre_kw,
    )
    return globs, model


def _resolve_eos_and_pad(
    model_name: str,
    *,
    model: Any,
    eos_token_ids: list[int] | None,
    ignore_eos: bool,
    batch_size: int,
) -> tuple[list[int], int | None]:
    if ignore_eos:
        return [], None
    need_tok = eos_token_ids is None or batch_size > 1
    tok = (
        cuda_prefill.load_or_get_tokenizer(
            model_name, local_files_only=Path(model_name).expanduser().is_dir()
        )
        if need_tok
        else None
    )
    pad_id = getattr(tok, "pad_token_id", None) if tok is not None else None
    pad_token_id = int(pad_id) if pad_id is not None else None
    if eos_token_ids is None:
        assert tok is not None
        if tok.eos_token_id is not None:
            eos_token_ids = [int(tok.eos_token_id)]
        else:
            eos_token_ids = list(getattr(tok, "additional_special_tokens_ids", []) or [])
        if not eos_token_ids and model is not None and hasattr(model, "config"):
            eid = getattr(model.config, "eos_token_id", None)
            if eid is not None:
                eos_token_ids = [int(x) for x in eid] if isinstance(eid, (list, tuple)) else [int(eid)]
    return list(eos_token_ids), pad_token_id


def _alloc_output_tokens(prefill: PrefillOutput, max_new_tokens: int) -> torch.Tensor:
    batch_size, prompt_len = int(prefill.input_ids.shape[0]), int(prefill.input_ids.shape[1])
    output_tokens = prefill.input_ids.new_zeros(
        batch_size, prompt_len + max_new_tokens, dtype=prefill.input_ids.dtype
    )
    output_tokens[:, :prompt_len] = prefill.input_ids
    output_tokens[:, prompt_len] = prefill.first_gen_token.squeeze(-1)
    return output_tokens


def _pack_decode_output(
    output_tokens: torch.Tensor,
    prompt_len: int,
    num_new_after_first: int,
    per_row_new_tokens: torch.Tensor | None,
    *,
    timing: dict[str, Any] | None = None,
    include_timing: bool = False,
) -> dict[str, Any]:
    total_new = num_new_after_first + 1
    if per_row_new_tokens is None:
        per_row_new_tokens = torch.full(
            (int(output_tokens.shape[0]),),
            total_new,
            dtype=torch.long,
            device=output_tokens.device,
        )
    result: dict[str, Any] = {
        "generated_ids": output_tokens[:, : prompt_len + total_new],
        "new_tokens": output_tokens[:, prompt_len : prompt_len + total_new],
        "per_row_new_tokens": per_row_new_tokens,
    }
    if include_timing:
        result["timing"] = timing
    return result


def _pad_after_eos(
    output_tokens: torch.Tensor,
    end_exclusive: torch.Tensor,
    slice_end: int,
    pad_token_id: int | None,
) -> None:
    if pad_token_id is None or slice_end <= 0:
        return
    pos = torch.arange(slice_end, device=output_tokens.device, dtype=end_exclusive.dtype)
    pad_mask = pos.unsqueeze(0) >= end_exclusive.unsqueeze(1)
    output_tokens[:, :slice_end] = torch.where(
        pad_mask,
        torch.full_like(output_tokens[:, :slice_end], pad_token_id),
        output_tokens[:, :slice_end],
    )


class FusedGenerator:
    """Step-by-step generator shared by fused, python_vm, and MegaKernel decode routes."""

    def __init__(
        self,
        globs: Any,
        model: Any,
        run_fused_step: Callable[[Any], None],
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        presence_penalty: float = 0.0,
    ):
        self.globs = globs
        self.model = model
        self.run_fused_step = run_fused_step
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.min_p = min_p
        self.presence_penalty = presence_penalty
        self._eos_token_ids_tensor_for_advance: torch.Tensor | None = None
        self._eos_token_ids_for_advance: list[int] = []
        self._pad_token_id_for_inactive: int | None = None
        self._last_end_exclusive: torch.Tensor | None = None
        self._last_per_row_new_tokens: torch.Tensor | None = None

    def run(
        self,
        input_ids: torch.Tensor,
        pos_id: int,
        generated_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """One step: embed -> run_fused_step -> sample/argmax -> advance multi-batch state."""
        dtype = self.globs.hidden_states.dtype
        embed_tokens = getattr(self.globs, "embed_tokens", None)
        if embed_tokens is not None:
            emb = embed_tokens[input_ids.squeeze(-1)]
        else:
            emb = self.model.model.embed_tokens(input_ids).squeeze(-1)
        self.globs.hidden_states.copy_(
            emb.reshape(-1).to(dtype) if self.globs.hidden_states.ndim == 1 else emb.to(dtype)
        )
        if self.globs.hidden_states.ndim == 2 and self.globs.position_ids is not None:
            pid = self.globs.position_ids
            self.globs.position_id = (
                pos_id
                if pid.numel() == int(self.globs.hidden_states.shape[0])
                else int(pid.max().item())
            )
        else:
            self.globs.position_id = pos_id

        self.run_fused_step(self.globs)
        logits = self.globs.logits
        is_greedy_no_penalty = (
            self.temperature <= 0
            and self.top_p >= 1.0
            and self.top_k <= 0
            and self.min_p <= 0.0
            and self.presence_penalty == 0.0
            and (generated_token_ids is None or generated_token_ids.numel() == 0)
        )
        inactive_rows = None
        force_inactive_fill_id = None
        if (
            logits is not None
            and logits.dim() == 2
            and logits.shape[0] > 1
            and self.globs.active_mask is not None
            and self.globs.active_mask.shape[0] == logits.shape[0]
            and not bool(self.globs.active_mask.all().item())
        ):
            fill_id = self._pad_token_id_for_inactive
            if fill_id is None and self._eos_token_ids_for_advance:
                fill_id = int(self._eos_token_ids_for_advance[0])
            inactive = ~self.globs.active_mask
            if fill_id is not None and 0 <= int(fill_id) < logits.shape[1]:
                if is_greedy_no_penalty:
                    inactive_rows = inactive
                    force_inactive_fill_id = int(fill_id)
                else:
                    logits = logits.clone()
                    logits[inactive] = float("-inf")
                    logits[inactive, int(fill_id)] = 0.0

        if is_greedy_no_penalty:
            next_id = (
                torch.argmax(logits, dim=-1)
                if logits.dim() == 2 and logits.shape[0] > 1
                else torch.argmax(logits, dim=-1, keepdim=True).squeeze(-1)
            )
        else:
            next_id = _sample_logits(
                logits,
                temperature=self.temperature,
                top_p=self.top_p,
                top_k=self.top_k,
                min_p=self.min_p,
                presence_penalty=self.presence_penalty,
                generated_ids=generated_token_ids,
            )
        next_id = next_id.unsqueeze(0) if next_id.dim() == 0 else next_id
        if inactive_rows is not None and force_inactive_fill_id is not None:
            next_id[inactive_rows] = force_inactive_fill_id
        if self.globs.hidden_states.ndim == 2 and self.globs.position_ids is not None:
            advance_decode_state(
                self.globs,
                next_id,
                self._eos_token_ids_for_advance,
                eos_token_ids_tensor=self._eos_token_ids_tensor_for_advance,
            )
        return next_id

    def generate(
        self,
        output_tokens: torch.Tensor,
        prompt_len: int,
        ntok: int,
        ntok_already_generated: int = 1,
    ) -> None:
        for i in range(ntok):
            in_pos = prompt_len + ntok_already_generated + i - 1
            out_pos = in_pos + 1
            generated_so_far = output_tokens[:, :out_pos] if self.presence_penalty != 0.0 else None
            next_ids = self.run(
                output_tokens[:, in_pos : in_pos + 1],
                in_pos,
                generated_token_ids=generated_so_far,
            )
            output_tokens[:, out_pos] = next_ids.unsqueeze(0) if next_ids.dim() == 0 else next_ids

    def generate_with_eos(
        self,
        output_tokens: torch.Tensor,
        prompt_len: int,
        ntok: int,
        eos_token_check_interval: int,
        eos_token_ids: list[int],
        pad_token_id: int | None = None,
    ) -> int:
        batch_size = int(output_tokens.shape[0])
        device = output_tokens.device
        self._pad_token_id_for_inactive = pad_token_id
        full_end = int(output_tokens.shape[1])
        end_exclusive = torch.full((batch_size,), full_end, dtype=torch.long, device=device)
        eos_ids_tensor = (
            torch.tensor(eos_token_ids, dtype=output_tokens.dtype, device=device)
            if eos_token_ids
            else None
        )
        self._eos_token_ids_for_advance = list(eos_token_ids)
        self._eos_token_ids_tensor_for_advance = (
            eos_ids_tensor.to(dtype=torch.long) if eos_ids_tensor is not None else None
        )
        for ntok_already in range(1, ntok + 1, eos_token_check_interval):
            ntok_chunk = min(eos_token_check_interval, ntok - ntok_already + 1)
            if ntok_chunk <= 0:
                break
            self.generate(
                output_tokens,
                prompt_len=prompt_len,
                ntok=ntok_chunk,
                ntok_already_generated=ntok_already,
            )
            if eos_ids_tensor is not None:
                start_out = prompt_len + ntok_already - 1
                chunk = output_tokens[:, start_out : start_out + ntok_chunk]
                eos_hits = (chunk.unsqueeze(-1) == eos_ids_tensor.view(1, 1, -1)).any(dim=-1)
                has_eos = eos_hits.any(dim=1)
                if bool(has_eos.any().item()):
                    first_rel = eos_hits.to(torch.int32).argmax(dim=1).to(torch.long)
                    candidate = end_exclusive.clone()
                    candidate[has_eos] = start_out + first_rel[has_eos] + 1
                    end_exclusive = torch.minimum(end_exclusive, candidate)
                if bool((end_exclusive < full_end).all().item()):
                    break
        slice_end = int(end_exclusive.max().item())
        self._last_end_exclusive = end_exclusive.clone()
        self._last_per_row_new_tokens = (end_exclusive - prompt_len).clamp(min=0).clone()
        _pad_after_eos(output_tokens, end_exclusive, slice_end, pad_token_id)
        return max(0, slice_end - prompt_len - 1)

    def generate_greedy_fast(
        self,
        output_tokens: torch.Tensor,
        prompt_len: int,
        ntok: int,
        eos_token_ids: list[int] | None = None,
        pad_token_id: int | None = None,
        call_mk: Callable[[Any], None] | None = None,
        call_mk_greedy: Callable[[Any, torch.Tensor, int, int], None] | None = None,
        mk_step_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] | None = None,
        reset_barriers: bool = True,
        cuda_graph: bool = False,
    ) -> int:
        """Tight greedy loop: zero per-step allocation, fused single-launch greedy, or optional CUDA Graph."""
        globs = self.globs
        embed = globs.embed_tokens
        dtype = globs.hidden_states.dtype
        is_multibatch = globs.hidden_states.ndim == 2 and globs.position_ids is not None
        device = output_tokens.device
        batch_size = int(output_tokens.shape[0])
        step_fn = call_mk if call_mk is not None else self.run_fused_step

        if ntok > 0 and call_mk_greedy is not None and device.type == "cuda" and embed.dtype == dtype:
            if mk_step_events is not None and len(mk_step_events) > 0:
                mk_step_events[0][0].record()
            call_mk_greedy(globs, output_tokens, prompt_len, ntok)
            if mk_step_events is not None and len(mk_step_events) > 0:
                mk_step_events[0][1].record()
            if not is_multibatch:
                globs.position_id = prompt_len + ntok - 1
            else:
                globs.position_ids.add_(ntok)
                torch.add(globs.position_ids, 1, out=globs.kv_lengths)
        elif ntok > 0:
            hidden_2d = (
                globs.hidden_states.view(1, -1)
                if globs.hidden_states.ndim == 1
                else globs.hidden_states
            )
            cur_tok = torch.empty(batch_size, dtype=torch.long, device=device)
            cur_tok.copy_(output_tokens[:, prompt_len])
            scalar_tok = cur_tok.view(()) if batch_size == 1 else None
            same_dtype = embed.dtype == dtype
            emb_buf = (
                None
                if same_dtype
                else torch.empty(batch_size, embed.shape[-1], dtype=embed.dtype, device=device)
            )
            logits_1d = globs.logits.ndim == 1

            def _embed_into_hidden() -> None:
                if same_dtype:
                    torch.index_select(embed, 0, cur_tok, out=hidden_2d)
                else:
                    torch.index_select(embed, 0, cur_tok, out=emb_buf)
                    hidden_2d.copy_(emb_buf)

            def _argmax_into_cur_tok() -> None:
                logits = globs.logits
                if logits.ndim == 1:
                    if scalar_tok is not None:
                        torch.argmax(logits, out=scalar_tok)
                    else:
                        cur_tok.fill_(logits.argmax())
                else:
                    torch.argmax(logits, dim=-1, out=cur_tok)

            use_graph = (
                cuda_graph
                and device.type == "cuda"
                and not reset_barriers
                and call_mk is not None
                and ntok > 1
                and (not logits_1d or scalar_tok is not None)
            )
            if use_graph:
                # Step 0 runs eagerly: computes the first decode token while triggering
                # one-time smem_configured setup in mk.cu and PyTorch op warmup.
                _embed_into_hidden()
                step_fn(globs)
                _argmax_into_cur_tok()
                output_tokens[:, prompt_len + 1].copy_(cur_tok)

                caller_stream = torch.cuda.current_stream(device)
                capture_stream = torch.cuda.Stream(device=device)
                capture_stream.wait_stream(caller_stream)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=capture_stream):
                    _embed_into_hidden()
                    step_fn(globs)
                    _argmax_into_cur_tok()
                caller_stream.wait_stream(capture_stream)

                for pos in range(prompt_len + 1, prompt_len + ntok):
                    graph.replay()
                    output_tokens[:, pos + 1].copy_(cur_tok)

                if not is_multibatch:
                    globs.position_id = prompt_len + ntok - 1
                else:
                    globs.position_ids.add_(ntok)
                    torch.add(globs.position_ids, 1, out=globs.kv_lengths)
            else:
                for i in range(ntok):
                    pos = prompt_len + i
                    _embed_into_hidden()
                    if not is_multibatch:
                        globs.position_id = pos
                    if reset_barriers:
                        globs.barriers.zero_()
                    if mk_step_events is not None and i < len(mk_step_events):
                        mk_step_events[i][0].record()
                    step_fn(globs)
                    if mk_step_events is not None and i < len(mk_step_events):
                        mk_step_events[i][1].record()
                    _argmax_into_cur_tok()
                    output_tokens[:, pos + 1].copy_(cur_tok)
                    if is_multibatch:
                        globs.position_ids.add_(1)
                        torch.add(globs.position_ids, 1, out=globs.kv_lengths)

        if not eos_token_ids:
            self._last_per_row_new_tokens = torch.full(
                (int(output_tokens.shape[0]),), ntok + 1, dtype=torch.long, device=device
            )
            return max(0, ntok)

        eos_ids_tensor = torch.tensor(eos_token_ids, dtype=output_tokens.dtype, device=device)
        full_end = prompt_len + ntok + 1
        chunk = output_tokens[:, prompt_len:full_end]
        eos_hits = (chunk.unsqueeze(-1) == eos_ids_tensor.view(1, 1, -1)).any(dim=-1)
        has_eos = eos_hits.any(dim=1)
        end_exclusive = torch.full(
            (int(output_tokens.shape[0]),), full_end, dtype=torch.long, device=device
        )
        if bool(has_eos.any().item()):
            first_rel = eos_hits.to(torch.int32).argmax(dim=1).to(torch.long)
            end_exclusive[has_eos] = prompt_len + first_rel[has_eos] + 1
        slice_end = int(end_exclusive.max().item())
        self._last_end_exclusive = end_exclusive
        self._last_per_row_new_tokens = (end_exclusive - prompt_len).clamp(min=0)
        _pad_after_eos(output_tokens, end_exclusive, slice_end, pad_token_id)
        return max(0, slice_end - prompt_len - 1)


@torch.inference_mode()
def _decode_fused(
    model_name: str,
    *,
    prefill: PrefillOutput,
    max_new_tokens: int,
    eos_token_check_interval: int = 16,
    eos_token_ids: list[int] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    if max_new_tokens <= 0:
        return _empty_decode_output(prefill)
    ignore_eos = bool(kwargs.pop("ignore_eos", False))
    provided_model = kwargs.pop("loaded_model", None)
    globs, model = _prepare_globs(
        model_name, prefill, max_new_tokens, provided_model=provided_model, for_mk=False, kwargs=kwargs
    )
    batch_size, prompt_len = int(prefill.input_ids.shape[0]), int(prefill.input_ids.shape[1])
    if batch_size > 1:
        pg = getattr(prefill, "globs", None)
        if pg is None or getattr(pg, "embed_tokens", None) is None:
            raise NotImplementedError(
                "fused decode with batch_size>1 requires fused prefill (prefill.globs)."
            )
        if int(pg.k_cache.shape[1]) != batch_size:
            raise ValueError(
                f"prefill.globs.k_cache batch dim {pg.k_cache.shape[1]} != prefill batch_size {batch_size}"
            )
    eos_ids, pad_id = _resolve_eos_and_pad(
        model_name, model=model, eos_token_ids=eos_token_ids, ignore_eos=ignore_eos, batch_size=batch_size
    )
    schedule = _get_decode_schedule(model_name, kwargs.get("hardware", "A100"), batch_size=batch_size)
    output_tokens = _alloc_output_tokens(prefill, max_new_tokens)
    generator = FusedGenerator(
        globs, model, schedule.layer_scheduler.run_fused_decode_step, **_extract_sampling_kwargs(kwargs)
    )
    num_new = generator.generate_with_eos(
        output_tokens,
        prompt_len=prompt_len,
        ntok=max_new_tokens - 1,
        eos_token_check_interval=eos_token_check_interval,
        eos_token_ids=eos_ids,
        pad_token_id=pad_id,
    )
    return _pack_decode_output(output_tokens, prompt_len, num_new, generator._last_per_row_new_tokens)


@torch.inference_mode()
def _decode_python_vm(
    model_name: str,
    *,
    prefill: PrefillOutput,
    max_new_tokens: int,
    eos_token_check_interval: int = 16,
    eos_token_ids: list[int] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    if max_new_tokens <= 0:
        return _empty_decode_output(prefill)
    ignore_eos = bool(kwargs.pop("ignore_eos", False))
    provided_model = kwargs.pop("loaded_model", None)
    globs, model = _prepare_globs(
        model_name, prefill, max_new_tokens, provided_model=provided_model, for_mk=False, kwargs=kwargs
    )
    batch_size, prompt_len = int(prefill.input_ids.shape[0]), int(prefill.input_ids.shape[1])
    hardware = kwargs.get("hardware", "A100")
    if batch_size > 1:
        if getattr(prefill, "globs", None) is None or globs.hidden_states is None or globs.hidden_states.ndim != 2:
            raise NotImplementedError(
                "python_vm decode with batch_size>1 requires fused prefill with 2D hidden_states [B, H]."
            )
        if int(globs.hidden_states.shape[0]) != batch_size:
            raise ValueError(
                f"prefill.globs.hidden_states batch {globs.hidden_states.shape[0]} != prefill batch_size {batch_size}"
            )
    py_sched, py_vm = import_pyvm_instruction_modules(model_name, hardware, batch_size)
    eos_ids, pad_id = _resolve_eos_and_pad(
        model_name, model=model, eos_token_ids=eos_token_ids, ignore_eos=ignore_eos, batch_size=batch_size
    )
    build_selector = getattr(py_sched, "build_instruction_list_selector", None)
    selector = build_selector(globs) if batch_size == 1 and build_selector is not None else None
    cached_inst = (
        py_sched.build_instruction_list(globs) if batch_size == 1 and selector is None else None
    )

    def run_pyvm_step(g: Any) -> None:
        g.barriers.zero_()
        inst = (
            selector(g.position_id)
            if selector is not None
            else (cached_inst if cached_inst is not None else py_sched.build_instruction_list(g))
        )
        run_pyvm_sequence(g, inst, py_vm.INSTRUCTION_TO_HANDLER)

    output_tokens = _alloc_output_tokens(prefill, max_new_tokens)
    generator = FusedGenerator(globs, model, run_pyvm_step, **_extract_sampling_kwargs(kwargs))
    num_new = generator.generate_with_eos(
        output_tokens,
        prompt_len=prompt_len,
        ntok=max_new_tokens - 1,
        eos_token_check_interval=eos_token_check_interval,
        eos_token_ids=eos_ids,
        pad_token_id=pad_id,
    )
    return _pack_decode_output(output_tokens, prompt_len, num_new, generator._last_per_row_new_tokens)


@torch.inference_mode()
def _decode_mk(
    model_name: str,
    *,
    prefill: PrefillOutput,
    max_new_tokens: int,
    mk_dir: str | None = None,
    eos_token_check_interval: int = 16,
    eos_token_ids: list[int] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    if max_new_tokens <= 0:
        return _empty_decode_output(prefill)
    ignore_eos = bool(kwargs.pop("ignore_eos", False))
    decode_time_enabled = bool(kwargs.pop("decode_time", False))
    greedy_fast_override = kwargs.pop("greedy_fast", None)
    cuda_graph_override = kwargs.pop("cuda_graph", None)
    kwargs.pop("stream_decode", None)
    provided_model = kwargs.pop("loaded_model", None)
    device = prefill.input_ids.device

    globs, model = _prepare_globs(
        model_name, prefill, max_new_tokens, provided_model=provided_model, for_mk=True, kwargs=kwargs
    )
    batch_size, prompt_len = int(prefill.input_ids.shape[0]), int(prefill.input_ids.shape[1])
    hardware = kwargs.get("hardware", "A100")
    schedule = _get_decode_schedule(model_name, hardware, batch_size=batch_size)
    if schedule.get_mk is None or schedule.call_mk is None:
        raise NotImplementedError(
            f"MK decode not implemented for model={model_name!r} hardware={hardware!r}; "
            "use --route fused or python_vm."
        )
    static_megakernel = bool(getattr(schedule.package, "STATIC_MEGAKERNEL", False))
    sampling = _extract_sampling_kwargs(kwargs)
    use_greedy_fast = _is_greedy_sampling(sampling)
    if greedy_fast_override is not None:
        use_greedy_fast = bool(greedy_fast_override)

    setup_t0 = time.perf_counter()
    mk = schedule.get_mk(Path(mk_dir) if mk_dir else None)
    if not static_megakernel:
        queues = (
            schedule.scheduler.build_instruction_queues(globs)
            if batch_size <= 1
            else schedule.scheduler.build_runtime_instruction_queues(globs, batch_size=batch_size)
        )
        queue_build_wall_s = time.perf_counter() - setup_t0
        tensorize_t0 = time.perf_counter()
        schedule.scheduler.tensorize_instructions(globs, queues)
    else:
        queue_build_wall_s = time.perf_counter() - setup_t0
        tensorize_t0 = time.perf_counter()
        bind = getattr(mk, "bind", None)
        if callable(bind):
            if batch_size <= 1:
                globs.position_id = prompt_len
            bind(globs)
    if decode_time_enabled and device.type == "cuda":
        torch.cuda.synchronize(device)
    tensorize_wall_s = time.perf_counter() - tensorize_t0
    instruction_setup_wall_s = time.perf_counter() - setup_t0

    eos_ids, pad_id = _resolve_eos_and_pad(
        model_name, model=model, eos_token_ids=eos_token_ids, ignore_eos=ignore_eos, batch_size=batch_size
    )
    output_tokens = _alloc_output_tokens(prefill, max_new_tokens)

    mk_step_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
    step_count = [0]

    def run_mk_step(g: Any) -> None:
        if not static_megakernel:
            g.barriers.zero_()
        if decode_time_enabled and device.type == "cuda":
            s_ev = torch.cuda.Event(enable_timing=True)
            e_ev = torch.cuda.Event(enable_timing=True)
            s_ev.record()
            schedule.call_mk(g, mk)
            e_ev.record()
            mk_step_events.append((s_ev, e_ev))
        else:
            schedule.call_mk(g, mk)
        step_count[0] += 1

    generator = FusedGenerator(globs, model, run_mk_step, **sampling)
    start_wall_s = 0.0
    start_ev = end_ev = None
    if decode_time_enabled:
        start_wall_s = time.perf_counter()
        if device.type == "cuda":
            start_ev = torch.cuda.Event(enable_timing=True)
            end_ev = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize(device)
            start_ev.record()

    use_cuda_graph = (
        bool(cuda_graph_override)
        if cuda_graph_override is not None
        else os.environ.get("QIMENG_CUDA_GRAPH", "0").strip().lower() in ("1", "true", "yes")
    )
    use_fused_greedy = (
        os.environ.get("QIMENG_FUSED_GREEDY", "1").strip().lower() not in ("0", "false", "no")
        and callable(getattr(schedule, "call_mk_greedy", None))
        and static_megakernel
        and device.type == "cuda"
        and globs.embed_tokens.dtype == globs.hidden_states.dtype
    )
    if use_greedy_fast:
        graph_active = (
            use_cuda_graph
            and not use_fused_greedy
            and static_megakernel
            and device.type == "cuda"
            and (max_new_tokens - 1) > 1
        )
        if use_fused_greedy:
            fast_events = (
                [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))]
                if decode_time_enabled and device.type == "cuda" and (max_new_tokens - 1) > 0
                else []
            )
            fused_fn = lambda g, out_toks, p_len, n_steps: schedule.call_mk_greedy(
                g, mk, out_toks, p_len, n_steps
            )
        else:
            fast_events = (
                [
                    (torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
                    for _ in range(max_new_tokens - 1)
                ]
                if decode_time_enabled and device.type == "cuda" and not graph_active
                else []
            )
            fused_fn = None
        num_new = generator.generate_greedy_fast(
            output_tokens,
            prompt_len=prompt_len,
            ntok=max_new_tokens - 1,
            eos_token_ids=eos_ids,
            pad_token_id=pad_id,
            call_mk=lambda g: schedule.call_mk(g, mk),
            call_mk_greedy=fused_fn,
            mk_step_events=fast_events,
            reset_barriers=not static_megakernel,
            cuda_graph=graph_active,
        )
        mk_step_events.extend(fast_events)
    else:
        num_new = generator.generate_with_eos(
            output_tokens,
            prompt_len=prompt_len,
            ntok=max_new_tokens - 1,
            eos_token_check_interval=eos_token_check_interval,
            eos_token_ids=eos_ids,
            pad_token_id=pad_id,
        )

    timing: dict[str, Any] | None = None
    if decode_time_enabled:
        if device.type == "cuda" and start_ev is not None and end_ev is not None:
            end_ev.record()
            torch.cuda.synchronize(device)
            decode_gpu_s = start_ev.elapsed_time(end_ev) / 1000.0
            mk_kernel_gpu_s = sum(s.elapsed_time(e) for s, e in mk_step_events) / 1000.0
        else:
            decode_gpu_s = 0.0
            mk_kernel_gpu_s = 0.0
        decode_wall_s = time.perf_counter() - start_wall_s
        per_row = generator._last_per_row_new_tokens
        per_row_list = [int(x) for x in per_row.tolist()] if per_row is not None else [num_new + 1] * batch_size
        effective_new_tokens = sum(per_row_list)
        # First token per row comes from prefill (outside the decode timing window).
        window_tokens = max(effective_new_tokens - batch_size, 0)
        non_kernel_gpu_s = max(decode_gpu_s - mk_kernel_gpu_s, 0.0)
        non_kernel_wall_s = max(decode_wall_s - mk_kernel_gpu_s, 0.0)
        timing = {
            "instruction_setup_wall_s": instruction_setup_wall_s,
            "queue_build_wall_s": queue_build_wall_s,
            "tensorize_wall_s": tensorize_wall_s,
            "decode_wall_s": decode_wall_s,
            "decode_gpu_s": decode_gpu_s,
            "mk_kernel_gpu_s": mk_kernel_gpu_s,
            "non_kernel_gpu_s": non_kernel_gpu_s,
            "non_kernel_wall_s": non_kernel_wall_s,
            "effective_new_tokens": effective_new_tokens,
            "decode_window_new_tokens": window_tokens,
            "effective_tok_s_wall": (window_tokens / decode_wall_s) if (decode_wall_s > 0 and window_tokens > 0) else 0.0,
            "effective_tok_s_gpu": (window_tokens / decode_gpu_s) if (decode_gpu_s > 0 and window_tokens > 0) else 0.0,
            "kernel_tok_s": (window_tokens / mk_kernel_gpu_s) if (mk_kernel_gpu_s > 0 and window_tokens > 0) else 0.0,
            "kernel_steps": len(mk_step_events) if use_greedy_fast else step_count[0],
        }
        label = "[mk] decode_time_fast" if use_greedy_fast else "[mk] decode_time"
        print(
            f"{label}: wall={decode_wall_s:.3f} s, gpu={decode_gpu_s:.3f} s, "
            f"mk_kernel_gpu={mk_kernel_gpu_s:.3f} s, non_kernel_gpu={non_kernel_gpu_s:.3f} s, "
            f"setup={instruction_setup_wall_s:.3f} s (queue={queue_build_wall_s:.3f} s, "
            f"tensorize={tensorize_wall_s:.3f} s), effective_new_tokens={effective_new_tokens}, "
            f"tok/s[wall={timing['effective_tok_s_wall']:.2f} gpu={timing['effective_tok_s_gpu']:.2f} "
            f"kernel={timing['kernel_tok_s']:.2f}], decode_window_new_tokens={window_tokens}, "
            f"per_row_new_tokens[min/avg/max]={min(per_row_list) if per_row_list else 0}/"
            f"{(effective_new_tokens / len(per_row_list)) if per_row_list else 0.0:.1f}/"
            f"{max(per_row_list) if per_row_list else 0}",
            flush=True,
        )

    return _pack_decode_output(
        output_tokens,
        prompt_len,
        num_new,
        generator._last_per_row_new_tokens,
        timing=timing,
        include_timing=True,
    )


@torch.inference_mode()
def _decode_hf(
    model_name: str,
    *,
    prefill: PrefillOutput,
    max_new_tokens: int,
    **gen_kwargs: Any,
) -> dict[str, Any]:
    if max_new_tokens <= 0:
        return _empty_decode_output(prefill)
    from transformers import GenerationConfig

    model = gen_kwargs.pop("loaded_model", None) or _load_hf_model(
        model_name, device=prefill.input_ids.device, dtype=prefill.logits.dtype
    )
    do_sample = gen_kwargs.pop("do_sample", None)
    temperature = gen_kwargs.pop("temperature", 0.0)
    top_p = gen_kwargs.pop("top_p", 1.0)
    top_k = gen_kwargs.pop("top_k", 0)
    gen_kwargs.pop("min_p", None)
    repetition_penalty = gen_kwargs.pop("repetition_penalty", 1.0)
    presence_penalty = gen_kwargs.pop("presence_penalty", 0.0)
    use_sampling = (do_sample is True) or (temperature is not None and float(temperature) > 0)

    pad_id = getattr(model.config, "pad_token_id", None)
    if isinstance(pad_id, list):
        pad_id = pad_id[0] if pad_id else None
    if pad_id is None:
        pad_id = getattr(model.config, "eos_token_id", None)
        if isinstance(pad_id, list):
            pad_id = pad_id[0] if pad_id else None

    if use_sampling:
        cfg_kw: dict[str, Any] = dict(
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=float(temperature) if temperature is not None else 0.7,
            top_p=float(top_p) if top_p is not None else 1.0,
            top_k=int(top_k) if top_k else 0,
            pad_token_id=pad_id,
        )
        if repetition_penalty is not None and float(repetition_penalty) != 1.0:
            cfg_kw["repetition_penalty"] = float(repetition_penalty)
        if presence_penalty is not None and float(presence_penalty) != 0.0:
            cfg_kw["presence_penalty"] = float(presence_penalty)
        generation_config = GenerationConfig(**cfg_kw)
    else:
        generation_config = GenerationConfig(
            max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad_id
        )

    for key in _NON_HF_GENERATE_KWARGS:
        gen_kwargs.pop(key, None)

    generated = model.generate(
        input_ids=prefill.input_ids,
        attention_mask=prefill.attention_mask,
        generation_config=generation_config,
        **gen_kwargs,
    )
    new_tokens = generated[:, prefill.input_ids.shape[1] :]
    eos_ids = generation_config.eos_token_id
    eos_list = (
        None
        if eos_ids is None
        else ([int(x) for x in eos_ids] if isinstance(eos_ids, (list, tuple)) else [int(eos_ids)])
    )
    return {
        "generated_ids": generated,
        "new_tokens": new_tokens,
        "per_row_new_tokens": _count_generated_tokens_per_row(new_tokens, eos_list),
    }


def _timed_decode(
    route: str,
    fn: Callable[..., dict[str, Any]],
    model: str,
    *,
    prefill: PrefillOutput,
    **kwargs: Any,
) -> dict[str, Any]:
    device = prefill.input_ids.device
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.synchronize()
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)
        start_ev.record()
        out = fn(model, prefill=prefill, **kwargs)
        end_ev.record()
        torch.cuda.synchronize()
        elapsed = start_ev.elapsed_time(end_ev) / 1000.0
    else:
        t0 = time.perf_counter()
        out = fn(model, prefill=prefill, **kwargs)
        elapsed = time.perf_counter() - t0

    per_row = out.get("per_row_new_tokens")
    if isinstance(per_row, torch.Tensor):
        counts = [int(x) for x in per_row.tolist()]
    else:
        nt = out.get("new_tokens")
        counts = [int(nt.shape[1] if nt.ndim >= 2 else nt.numel())] if isinstance(nt, torch.Tensor) else []
    total = sum(counts)
    src = "GPU" if device.type == "cuda" else "wall"
    print(
        f"[{route}] decode_time: {elapsed:.3f} s ({src}), effective_new_tokens={total}, "
        f"{(total / elapsed) if elapsed > 0 else 0.0:.2f} tok/s, "
        f"per_row_new_tokens[min/avg/max]={min(counts) if counts else 0}/"
        f"{(total / len(counts)) if counts else 0.0:.1f}/{max(counts) if counts else 0}",
        flush=True,
    )
    return out


def _prepare_zero_step_globals(
    model: str,
    prefill: PrefillOutput,
    *,
    for_mk: bool,
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    globs = llm_preprocess_decode(model, prefill=prefill, max_new_tokens=0, **kwargs)
    schedule = _get_decode_schedule(
        model, kwargs.get("hardware", "A100"), batch_size=int(prefill.input_ids.shape[0])
    )
    if not (for_mk and getattr(schedule.package, "STATIC_MEGAKERNEL", False)):
        queues = schedule.scheduler.build_instruction_queues(globs)
        schedule.scheduler.tensorize_instructions(globs, queues)
    return {"globals": globs}


def decode(
    model: str,
    *,
    prefill: PrefillOutput,
    decode_route: str = "hf",
    max_new_tokens: int = 1,
    **kwargs: Any,
) -> dict[str, Any]:
    decode_time_enabled = bool(kwargs.pop("decode_time", False))
    kwargs.pop("instruction_dump_path", None)

    if decode_route == "hf":
        kwargs.pop("debug", None)
        return (
            _timed_decode("hf", _decode_hf, model, prefill=prefill, max_new_tokens=max_new_tokens, **kwargs)
            if decode_time_enabled
            else _decode_hf(model, prefill=prefill, max_new_tokens=max_new_tokens, **kwargs)
        )
    if decode_route == "fused":
        kwargs.pop("debug", None)
        return (
            _timed_decode("fused", _decode_fused, model, prefill=prefill, max_new_tokens=max_new_tokens, **kwargs)
            if decode_time_enabled
            else _decode_fused(model, prefill=prefill, max_new_tokens=max_new_tokens, **kwargs)
        )
    if decode_route == "python_vm":
        if max_new_tokens <= 0:
            return _prepare_zero_step_globals(model, prefill, for_mk=False, kwargs=kwargs)
        return (
            _timed_decode("python_vm", _decode_python_vm, model, prefill=prefill, max_new_tokens=max_new_tokens, **kwargs)
            if decode_time_enabled
            else _decode_python_vm(model, prefill=prefill, max_new_tokens=max_new_tokens, **kwargs)
        )
    if decode_route == "mk":
        if max_new_tokens <= 0:
            return _prepare_zero_step_globals(model, prefill, for_mk=True, kwargs=kwargs)
        return _decode_mk(
            model,
            prefill=prefill,
            max_new_tokens=max_new_tokens,
            decode_time=decode_time_enabled,
            **kwargs,
        )
    raise NotImplementedError(f"decode route not implemented: {decode_route}")
