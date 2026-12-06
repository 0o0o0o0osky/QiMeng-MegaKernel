"""Run the 3B fused reference on logical rows with their own positions."""

from copy import copy

import torch

from ....single_batch.decode_schedule.fused import layer_scheduler as single_batch
from ....single_batch.decode_schedule.fused import operations
from ..globs import Globals


def _row_view(globs: Globals, batch: int) -> Globals:
    row = copy(globs)
    row.k_cache = globs.k_cache[:, batch:batch + 1]
    row.v_cache = globs.v_cache[:, batch:batch + 1]
    for name in (
        "hidden_states", "q_post_rope", "attn_out", "silu_out", "logits",
        "attn_out_intermediates", "attn_lse_intermediates",
    ):
        setattr(row, name, getattr(globs, name)[batch])
    return row


def run_fused_prefill(globs: Globals, prompt_lens: torch.Tensor) -> None:
    for batch, length in enumerate(prompt_lens.tolist()):
        row = _row_view(globs, batch)
        row.hidden_states_seq = globs.hidden_states_seq[batch, :length]
        row.prefill_q_seq = globs.prefill_q_seq[batch, :length]
        row.attn_out_seq = torch.empty_like(row.hidden_states_seq)
        for layer in range(row.qkv_weights.shape[0]):
            single_batch.run_fused_prefill_layer(row, layer, length)
        row.hidden_states.copy_(row.hidden_states_seq[-1])
        operations.fused_rms_lmhead_gemv(row)


def run_fused_decode_step(globs: Globals, num_layers: int | None = None) -> None:
    positions = globs.position_ids.tolist() if globs.position_ids is not None else [
        globs.position_id
    ] * globs.logical_batch_size
    mask = globs.active_mask.tolist() if globs.active_mask is not None else [
        True
    ] * globs.logical_batch_size
    for batch, (position, active) in enumerate(zip(positions, mask)):
        if not active:
            globs.logits[batch].fill_(-1e9)
            continue
        row = _row_view(globs, batch)
        row.position_id = position
        single_batch.run_fused_decode_step(row, num_layers)
