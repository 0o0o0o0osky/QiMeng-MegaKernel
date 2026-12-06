from dataclasses import dataclass, field, fields
from typing import Optional

import torch


@dataclass
class Globals:
    # instructions / sync (megakernel-related)
    instructions: Optional[torch.Tensor] = None
    barriers: Optional[torch.Tensor] = None
    position_id: Optional[int] = None

    # weights (ordered by a layer's compute flow)
    attn_norm_weights: Optional[torch.Tensor] = None
    qkv_weights: Optional[torch.Tensor] = None
    rope_cos: Optional[torch.Tensor] = None
    rope_sin: Optional[torch.Tensor] = None
    o_proj_weights: Optional[torch.Tensor] = None
    mlp_norm_weights: Optional[torch.Tensor] = None
    up_proj_weights: Optional[torch.Tensor] = None
    gate_proj_weights: Optional[torch.Tensor] = None
    down_proj_weights: Optional[torch.Tensor] = None
    lm_head_norm_weights: Optional[torch.Tensor] = None
    lm_head_weights: Optional[torch.Tensor] = None

    # buffers (ordered by a layer's compute flow)
    k_cache: Optional[torch.Tensor] = None
    v_cache: Optional[torch.Tensor] = None
    hidden_states: Optional[torch.Tensor] = None
    q_post_rope: Optional[torch.Tensor] = None
    attn_out: Optional[torch.Tensor] = None
    attn_out_intermediates: Optional[torch.Tensor] = None
    attn_lse_intermediates: Optional[torch.Tensor] = None
    silu_out: Optional[torch.Tensor] = None
    logits: Optional[torch.Tensor] = None
    down_partials: Optional[torch.Tensor] = None

    # Prefill-only: sequence-sized buffers [seq_len, ...].
    hidden_states_seq: Optional[torch.Tensor] = None  # [S, hidden_size]
    prefill_q_seq: Optional[torch.Tensor] = None  # [S, n_heads, head_dim]
    attn_out_seq: Optional[torch.Tensor] = None  # [S, n_heads * head_dim]

    decode_state: Optional[torch.Tensor] = None  # int32 [position, barrier bank, auto-advance]
    _mk_instruction_copy: Optional[torch.Tensor] = field(default=None, init=False, repr=False)
    # Aliases retain the original storage metadata to detect resize_ and set_.
    _mk_aliases: dict[str, tuple[torch.Tensor, torch.Tensor]] = field(
        default_factory=dict, init=False, repr=False
    )

    def get_down_partials(self) -> torch.Tensor:
        partials = self.down_partials
        if partials is None:
            from .instructions.instruction_defs import NUM_DOWNPROJ_SPLIT_K

            hidden = self.hidden_states
            assert hidden is not None
            partials = hidden.new_empty(
                (NUM_DOWNPROJ_SPLIT_K, hidden.numel()), dtype=torch.float32
            )
            self.down_partials = partials
        return partials

    def diff(self, other: "Globals", skip_kv_cache: bool = False):
        for f in fields(self):
            name = f.name
            attr = getattr(self, name)
            other_attr = getattr(other, name)
            if not isinstance(attr, torch.Tensor):
                continue
            if "weights" in name or name in {"rope_cos", "rope_sin"}:
                continue
            if skip_kv_cache and "cache" in name:
                continue
            diff_tensors(attr, other_attr, name)


def diff_tensors(a: torch.Tensor, b: torch.Tensor, name: str):
    a = a.float()
    b = b.float()
    diff = a - b
    adiff = diff.abs()
    rdiff = 2 * adiff / (a.abs() + b.abs() + 1e-6)
    print(f"{name}: max adiff: {adiff.max()}, mean rdiff: {rdiff.mean()}")
    return diff, adiff, rdiff
