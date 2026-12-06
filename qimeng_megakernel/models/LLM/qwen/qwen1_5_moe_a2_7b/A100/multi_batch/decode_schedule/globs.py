"""Qwen MoE request-local state and packed checkpoint ownership for A100 batches."""
from __future__ import annotations

from copy import copy
from dataclasses import dataclass, field

import torch

from ...single_batch.decode_schedule.globs import Globals as SingleBatchGlobals
from ...single_batch.decode_schedule.model_config import QwenMoeConfig as C
from .packed_weights import PROJECTION_WEIGHTS, CapturedPacks, packed_weight

A100_SM_COUNT = 108
BATCH_CAPACITY = MAX_BATCH_SIZE = 16
DOWN_SPLIT_K = 4
MK_BARRIER_SHAPE = (C.num_hidden_layers, 16, 48)
MK_BANKED_BARRIER_SHAPE = (2, *MK_BARRIER_SHAPE)

# Each logical tensor is a contiguous prefix of its full MMA tile.
PADDED_WIDTHS = {
    "hidden_states": C.hidden_size,
    "q_post_rope": C.hidden_size,
    "attn_out": C.hidden_size,
    "silu_out": C.intermediate_size,
    "logits": C.vocab_size,
    "attn_rms_out": C.hidden_size,
    "mlp_rms_out": C.hidden_size,
    "lm_head_rms_out": C.hidden_size,
}


@dataclass
class Globals(SingleBatchGlobals):
    logical_batch_size: int = 0
    batch_capacity: int = BATCH_CAPACITY

    position_ids: torch.Tensor | None = None
    kv_lengths: torch.Tensor | None = None
    active_mask: torch.Tensor | None = None
    eos_reached: torch.Tensor | None = None
    last_generated_tokens: torch.Tensor | None = None
    eos_token_id: int | None = None

    hidden_states_backing: torch.Tensor | None = None
    q_post_rope_backing: torch.Tensor | None = None
    attn_out_backing: torch.Tensor | None = None
    silu_out_backing: torch.Tensor | None = None
    logits_backing: torch.Tensor | None = None
    attn_rms_out: torch.Tensor | None = None
    mlp_rms_out: torch.Tensor | None = None
    lm_head_rms_out: torch.Tensor | None = None
    attn_rms_out_backing: torch.Tensor | None = None
    mlp_rms_out_backing: torch.Tensor | None = None
    lm_head_rms_out_backing: torch.Tensor | None = None
    k_cache_decode: torch.Tensor | None = None
    v_cache_decode: torch.Tensor | None = None
    down_partials: torch.Tensor | None = None
    mk_barriers: torch.Tensor | None = None

    router_gate_weights: torch.Tensor | None = None
    shared_scale: torch.Tensor | None = None
    route_table: torch.Tensor | None = None
    expert_silu_packed: torch.Tensor | None = None
    _captured_packs: CapturedPacks = field(default_factory=set, init=False, repr=False)

    def packed_weight(self, name: str, stream: torch.cuda.Stream) -> torch.Tensor:
        weight = getattr(self, name)
        if weight is None or weight.device != stream.device or not weight.is_contiguous():
            raise ValueError(f"Globals.{name} must be contiguous and on {stream.device}")
        if weight.dtype != torch.bfloat16:
            raise ValueError(f"Globals.{name} must be bfloat16")
        return packed_weight(weight, stream, self._captured_packs)

    def prepare_projection_weights(self, stream: torch.cuda.Stream) -> dict[str, torch.Tensor]:
        return {name: self.packed_weight(name, stream) for name in PROJECTION_WEIGHTS}

    def single_row(self, row: int) -> SingleBatchGlobals:
        """Make views for the single-row fused reference over this row's primary KV."""
        state = copy(self)
        for name in (
            "hidden_states", "q_post_rope", "attn_out", "logits", "shared_out",
            "routed_out", "expert_indices", "expert_weights", "normed_hidden_states",
            "hidden_states_seq", "prefill_q_seq", "attn_out_seq",
        ):
            tensor = getattr(self, name)
            if tensor is not None:
                setattr(state, name, tensor[row])
        state.silu_out = self.routed_silu_buffer[row, 0]
        state.k_cache = self.k_cache[:, row:row + 1]
        state.v_cache = self.v_cache[:, row:row + 1]
        if self.position_ids is not None:
            state.position_id = int(self.position_ids[row].item())
        return state

    def validate_padded_storage(self) -> None:
        b = self.logical_batch_size
        if not 2 <= b <= MAX_BATCH_SIZE or self.batch_capacity != BATCH_CAPACITY:
            raise ValueError(f"Invalid A100 multi-batch dimensions {b}/{self.batch_capacity}")
        for name, width in PADDED_WIDTHS.items():
            backing = getattr(self, name + "_backing")
            view = getattr(self, name)
            if (backing is None or backing.shape != (BATCH_CAPACITY, width)
                    or view is None or view.shape != (b, width)
                    or view.data_ptr() != backing.data_ptr()
                    or not view.is_contiguous() or not backing.is_contiguous()
                    or backing.dtype != torch.bfloat16 or view.dtype != backing.dtype):
                raise ValueError(f"{name} must alias its contiguous padded BF16 backing")
        if self.k_cache is None or self.k_cache.ndim != 5:
            raise ValueError("Missing rank-five primary KV cache")
        length = self.k_cache.shape[2]
        primary = (C.num_hidden_layers, b, length, C.num_key_value_heads, C.head_dim)
        decode = (C.num_hidden_layers, BATCH_CAPACITY, C.num_key_value_heads, length, C.head_dim)
        for name, shape, dtype in (
            ("k_cache", primary, torch.bfloat16), ("v_cache", primary, torch.bfloat16),
            ("k_cache_decode", decode, torch.bfloat16), ("v_cache_decode", decode, torch.bfloat16),
            ("down_partials", (DOWN_SPLIT_K, BATCH_CAPACITY, C.hidden_size), torch.float32),
        ):
            tensor = getattr(self, name)
            if (tensor is None or tensor.shape != shape or not tensor.is_contiguous()
                    or tensor.dtype != dtype or tensor.device != self.hidden_states.device):
                raise ValueError(f"{name} must be a contiguous {dtype} tensor of shape {shape}")
        if (self.mk_barriers is None
                or self.mk_barriers.shape not in (MK_BARRIER_SHAPE, MK_BANKED_BARRIER_SHAPE)
                or self.mk_barriers.dtype != torch.int32 or not self.mk_barriers.is_contiguous()):
            raise ValueError("Invalid A100 multi-batch barrier storage")


def decode_buffers(batch_size: int, prompt_len: int, kv_len: int, device: torch.device,
                   dtype: torch.dtype, router: torch.Tensor, shared_gate: torch.Tensor) -> dict:
    """Allocate batched activations and pack the scalar gate alongside the 60 router rows."""
    def buf(shape, dt=dtype):
        return torch.zeros(shape, device=device, dtype=dt)

    b, capacity = batch_size, BATCH_CAPACITY
    if not 2 <= b <= capacity:
        raise ValueError(f"batch size {b} is outside [2, {capacity}]")
    hidden, experts, top_k = C.hidden_size, C.num_experts, C.num_experts_per_tok
    layers, heads = C.num_hidden_layers, C.num_key_value_heads
    router_gate = buf((layers, 64, hidden))
    router_gate[:, :experts].copy_(router)
    router_gate[:, experts:experts + 1].copy_(shared_gate)

    result = {}
    for name, width in PADDED_WIDTHS.items():
        backing = buf((capacity, width))
        result[name + "_backing"] = backing
        result[name] = backing[:b]
    result.update(
        logical_batch_size=b,
        down_partials=buf((DOWN_SPLIT_K, capacity, hidden), torch.float32),
        k_cache_decode=buf((layers, capacity, heads, kv_len, C.head_dim)),
        v_cache_decode=buf((layers, capacity, heads, kv_len, C.head_dim)),
        mk_barriers=buf(MK_BANKED_BARRIER_SHAPE, torch.int32),
        router_gate_weights=router_gate,
        route_table=buf(1 + experts + experts * capacity, torch.int32),
        router_logits_buf=buf((b, experts), torch.float32),
        expert_indices=buf((b, top_k), torch.int32),
        expert_weights=buf((b, top_k), torch.float32),
        shared_scale=buf(b, torch.float32),
        expert_silu_packed=buf((experts, capacity, C.moe_intermediate_size)),
        shared_out=buf((capacity, hidden)),
        routed_out_partials=buf((b, top_k, hidden)),
        routed_out=buf((b, hidden)),
        routed_silu_buffer=buf((b, top_k, C.moe_intermediate_size)),
        normed_hidden_states=result["mlp_rms_out"],
        shared_expert_silu_out=result["silu_out"],
        hidden_states_seq=buf((b, prompt_len, hidden)),
    )
    return result
