"""A100 multi-batch state with a fixed B<=16 production capacity."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field

import torch

from ...single_batch.decode_schedule.globs import Globals as _BaseGlobals
from .packed_weights import PROJECTION_WEIGHTS, CapturedPacks, packed_weight

BATCH_CAPACITY = 16
MAX_BATCH_SIZE = BATCH_CAPACITY
NUM_LAYERS = 36
HIDDEN_SIZE = 2048
INTERMEDIATE_SIZE = 11008
NUM_Q_HEADS = 16
NUM_KV_HEADS = 2
HEAD_DIM = 128
VOCAB_SIZE = 151936
A100_SM_COUNT = 108
PACKED_ACTIVATIONS_SHAPE = (BATCH_CAPACITY, HIDDEN_SIZE + INTERMEDIATE_SIZE)
ATTN_PARTIALS_SHAPE = (A100_SM_COUNT, NUM_Q_HEADS // NUM_KV_HEADS * (HEAD_DIM + 2))
MK_BARRIER_SHAPE = (NUM_LAYERS, 10, 48)
MK_BANKED_BARRIER_SHAPE = (2, NUM_LAYERS, 10, 48)


@dataclass
class Globals(_BaseGlobals):
    """Logical B views plus contiguous B16 storage for the A100 VM kernel."""

    position_ids: torch.Tensor | None = None
    kv_lengths: torch.Tensor | None = None
    active_mask: torch.Tensor | None = None
    eos_reached: torch.Tensor | None = None
    last_generated_tokens: torch.Tensor | None = None
    eos_token_id: int | None = None
    attn_partial_valid: torch.Tensor | None = None
    attn_rms_out: torch.Tensor | None = None
    mlp_rms_out: torch.Tensor | None = None
    lm_head_rms_out: torch.Tensor | None = None

    logical_batch_size: int = 0
    batch_capacity: int = BATCH_CAPACITY
    hidden_states_backing: torch.Tensor | None = None
    q_post_rope_backing: torch.Tensor | None = None
    attn_out_backing: torch.Tensor | None = None
    silu_out_backing: torch.Tensor | None = None
    logits_backing: torch.Tensor | None = None
    attn_rms_out_backing: torch.Tensor | None = None
    mlp_rms_out_backing: torch.Tensor | None = None
    lm_head_rms_out_backing: torch.Tensor | None = None
    packed_activations: torch.Tensor | None = None
    attn_partials: torch.Tensor | None = None
    mk_barriers: torch.Tensor | None = None

    # Keep Globals alive for every graph captured with it. Graphs hold raw
    # pointers, so each capture pins its exact pack and any pending ready event
    # even if another request repacks the same checkpoint after a mutation.
    _captured_packs: CapturedPacks = field(default_factory=set, init=False, repr=False)

    def packed_weight(self, name: str, stream: torch.cuda.Stream) -> torch.Tensor:
        weight = getattr(self, name)
        if weight is None or weight.device != stream.device or not weight.is_contiguous():
            raise ValueError(f"Globals.{name} must be contiguous and on {stream.device}")
        if weight.dtype != torch.bfloat16:
            raise ValueError(f"Globals.{name} must be bfloat16")
        return packed_weight(weight, stream, self._captured_packs)

    def prepare_projection_weights(self, stream: torch.cuda.Stream) -> dict[str, torch.Tensor]:
        """Warm all MK weights before capture. Inference tensors are immutable checkpoints."""
        return {name: self.packed_weight(name, stream) for name in PROJECTION_WEIGHTS}

    def validate_padded_storage(self) -> None:
        """Validate that logical tensors alias contiguous B16 backings."""
        batch_size = int(self.logical_batch_size)
        if not 2 <= batch_size <= MAX_BATCH_SIZE:
            raise ValueError(
                f"logical_batch_size must be in [2, {MAX_BATCH_SIZE}], got {batch_size}"
            )
        if int(self.batch_capacity) != BATCH_CAPACITY:
            raise ValueError(
                f"batch_capacity must be {BATCH_CAPACITY}, got {self.batch_capacity}"
            )
        pairs = (
            ("hidden_states", "hidden_states_backing", HIDDEN_SIZE),
            ("q_post_rope", "q_post_rope_backing", HIDDEN_SIZE),
            ("attn_out", "attn_out_backing", HIDDEN_SIZE),
            ("silu_out", "silu_out_backing", INTERMEDIATE_SIZE),
            ("logits", "logits_backing", VOCAB_SIZE),
            ("attn_rms_out", "attn_rms_out_backing", HIDDEN_SIZE),
            ("mlp_rms_out", "mlp_rms_out_backing", HIDDEN_SIZE),
            ("lm_head_rms_out", "lm_head_rms_out_backing", HIDDEN_SIZE),
        )
        for logical_name, backing_name, width in pairs:
            logical = getattr(self, logical_name)
            backing = getattr(self, backing_name)
            if logical is None or backing is None:
                raise ValueError(f"{logical_name}/{backing_name} must both be allocated")
            if tuple(backing.shape) != (BATCH_CAPACITY, width):
                raise ValueError(
                    f"{backing_name} must have shape {(BATCH_CAPACITY, width)}"
                )
            if tuple(logical.shape) != (batch_size, width):
                raise ValueError(f"{logical_name} shape does not match logical rows")
            if logical.data_ptr() != backing.data_ptr():
                raise ValueError(f"{logical_name} must alias the start of {backing_name}")
            if not logical.is_contiguous() or not backing.is_contiguous():
                raise ValueError(f"{logical_name}/{backing_name} must be contiguous")
            if logical.dtype != torch.bfloat16 or backing.dtype != torch.bfloat16:
                raise ValueError(f"{logical_name}/{backing_name} must be bfloat16")

        if self.k_cache is None or self.v_cache is None:
            raise ValueError("k_cache/v_cache must both be allocated")
        if self.k_cache.ndim != 5:
            raise ValueError("k_cache/v_cache must be rank-5")
        max_seq_len = int(self.k_cache.shape[2])
        if max_seq_len <= 0:
            raise ValueError("k_cache/v_cache sequence capacity must be positive")
        expected_primary_kv_shape = (
            NUM_LAYERS,
            batch_size,
            max_seq_len,
            NUM_KV_HEADS,
            HEAD_DIM,
        )
        for name in ("k_cache", "v_cache"):
            cache = getattr(self, name)
            if cache is None or tuple(cache.shape) != expected_primary_kv_shape:
                raise ValueError(f"{name} must have shape {expected_primary_kv_shape}")
            if cache.dtype != torch.bfloat16 or not cache.is_contiguous():
                raise ValueError(f"{name} must be contiguous bfloat16")

        for name, shape, dtype in (
            ("qkv_bias", (NUM_LAYERS, (NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM), torch.bfloat16),
            ("packed_activations", PACKED_ACTIVATIONS_SHAPE, torch.bfloat16),
            ("attn_partials", ATTN_PARTIALS_SHAPE, torch.float32),
        ):
            tensor = getattr(self, name)
            if tensor is None or tensor.shape != shape or tensor.dtype != dtype or not tensor.is_contiguous():
                raise ValueError(f"{name} must be contiguous {dtype} with shape {shape}")
        if self.mk_barriers is None or self.mk_barriers.shape not in (
            MK_BARRIER_SHAPE,
            MK_BANKED_BARRIER_SHAPE,
        ):
            raise ValueError(
                f"mk_barriers must have shape {MK_BARRIER_SHAPE} or {MK_BANKED_BARRIER_SHAPE}"
            )
        if (
            self.mk_barriers.dtype != torch.int32
            or not self.mk_barriers.is_contiguous()
        ):
            raise ValueError("mk_barriers must be contiguous int32")

    def row_view(self, row: int) -> _BaseGlobals:
        """Share one logical row with the single-batch fused reference."""
        view = copy(self)
        for name in (
            "hidden_states", "q_post_rope", "attn_out", "silu_out", "logits",
            "attn_out_intermediates", "attn_lse_intermediates", "hidden_states_seq",
            "prefill_q_seq", "attn_out_seq",
        ):
            tensor = getattr(self, name)
            if tensor is not None:
                setattr(view, name, tensor[row])
        view.k_cache = self.k_cache[:, row : row + 1]
        view.v_cache = self.v_cache[:, row : row + 1]
        return view
