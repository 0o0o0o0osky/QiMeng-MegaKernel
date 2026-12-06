"""Checkpoint layout for the weight operand of mma.sync.m16n8k16."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch.utils.weak import WeakTensorKeyDictionary

PROJECTION_WEIGHTS = (
    "qkv_weights", "o_proj_weights", "lm_head_weights",
    "shared_expert_up_proj_weights", "shared_expert_gate_proj_weights",
    "shared_expert_down_proj_weights", "router_gate_weights",
    "expert_gate_up_proj_weights", "expert_down_proj_weights",
)


@torch.no_grad()
def pack_weight(weight: torch.Tensor) -> torch.Tensor:
    if weight.ndim not in (2, 3, 4):
        raise ValueError("projection weights must have shape [M,K], [L,M,K], or [L,E,M,K]")
    m, k = weight.shape[-2:]
    if m % 16 or k % 16:
        raise ValueError("projection weight dimensions M and K must be multiples of 16")
    # Each thread reads a uint4 containing four bf16 pairs. In fragment
    # order these are the low/high M halves, then the same two at K + 8.
    blocks = weight.reshape(-1, m // 16, 2, 8, k // 16, 2, 4, 2)
    fragments = blocks.permute(0, 1, 4, 3, 6, 5, 2, 7).contiguous()
    return fragments.view(-1, m // 16, k // 16, 256)


@dataclass(eq=False)
class _Pack:
    version: int | None
    tensor: torch.Tensor
    producer: torch.cuda.Stream
    ready: torch.cuda.Event
    complete: bool = False


CapturedPacks = set[_Pack]


# Weak tensor keys compare source identity and release the pack with the checkpoint.
_packs = WeakTensorKeyDictionary()


def packed_weight(
    weight: torch.Tensor,
    stream: torch.cuda.Stream,
    capture_owners: CapturedPacks | None = None,
) -> torch.Tensor:
    """Cache versioned weights. Replace an immutable inference tensor to change it."""
    capturing = torch.cuda.is_current_stream_capturing()
    version = None if weight.is_inference() else weight._version
    entry = _packs.get(weight)
    if entry is None or entry.version != version:
        if capturing:
            raise RuntimeError("projection weights must be packed before CUDA graph capture")
        source_stream = torch.cuda.current_stream(weight.device)
        with torch.cuda.stream(stream):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("projection weights must be packed before CUDA graph capture")
            if stream != source_stream:
                stream.wait_stream(source_stream)
                weight.record_stream(stream)
            tensor = pack_weight(weight)
            # A different stream may start capture while this pack is in flight.
            # That case needs an external wait node. Outside capture PyTorch
            # records and waits on this event with the default CUDA flags.
            try:
                ready = torch.cuda.Event(external=True)
            except TypeError:
                ready = torch.cuda.Event()

            ready.record(stream)
        entry = _Pack(version, tensor, stream, ready)
        _packs[weight] = entry
    elif entry.producer != stream:
        if not entry.complete:
            # CUDA forbids event queries during capture. Reuse completion
            # observed eagerly, or capture an external wait for this generation.
            if not capturing and entry.ready.query():
                entry.complete = True
            else:
                stream.wait_event(entry.ready)
        entry.tensor.record_stream(stream)
    if capture_owners is not None and capturing:
        capture_owners.add(entry)
    return entry.tensor
