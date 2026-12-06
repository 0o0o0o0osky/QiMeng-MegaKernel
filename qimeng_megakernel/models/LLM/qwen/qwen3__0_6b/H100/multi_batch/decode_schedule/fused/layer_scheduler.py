"""Qwen3 fused reference for ragged decode and row views for prefill."""
from copy import copy

import torch
import torch.nn.functional as F

from ....single_batch.decode_schedule.fused.operations import (
    _per_head_rms_norm, _rms_norm, _rotate_half_interleaved,
)
from ..model_config import Qwen3Config as Config


def row_view(globs, b):
    row = copy(globs)
    for field in ("hidden_states", "qkv_raw", "q_post_rope", "attn_out",
                  "attn_out_intermediates", "attn_lse_intermediates", "silu_out", "logits"):
        setattr(row, field, getattr(globs, field)[b])
    row.k_cache = globs.k_cache[:, b:b + 1]
    row.v_cache = globs.v_cache[:, b:b + 1]
    return row


def run_fused_decode_step(globs, num_layers=None):
    layers = Config.num_hidden_layers if num_layers is None else num_layers
    qh, kh, d = Config.num_attention_heads, Config.num_key_value_heads, Config.head_dim
    live = globs.active_mask.nonzero().flatten()
    globs.logits[~globs.active_mask.bool()] = -1e9
    if not live.numel():
        return

    x = globs.hidden_states[live]
    pos = globs.position_ids[live]
    length = int(pos.max().item()) + 1
    mask = torch.arange(length, device=x.device)[None, :] <= pos[:, None]
    cos = globs.rope_cos[pos, None, :]
    sin = globs.rope_sin[pos, None, :]
    eps = Config.rms_norm_eps
    for layer in range(layers):
        norm = _rms_norm(x, globs.attn_norm_weights[layer], eps)
        raw = F.linear(norm, globs.qkv_weights[layer])
        globs.qkv_raw[live] = raw
        q, k, v = raw.view(len(live), -1, d).split((qh, kh, kh), dim=1)
        q = _per_head_rms_norm(q, globs.q_norm_weights[layer], eps)
        k = _per_head_rms_norm(k, globs.k_norm_weights[layer], eps)
        q = (q * cos + _rotate_half_interleaved(q) * sin).to(x.dtype)
        k = (k * cos + _rotate_half_interleaved(k) * sin).to(x.dtype)
        globs.q_post_rope[live] = q.flatten(1)
        k = k.to(globs.k_cache.dtype)
        v = v.to(globs.v_cache.dtype)
        globs.k_cache[layer, live, pos] = k
        globs.v_cache[layer, live, pos] = v
        globs.k_cache_decode[layer, live, :, pos] = k
        globs.v_cache_decode[layer, live, :, pos] = v
        keys = globs.k_cache[layer, live, :length].transpose(1, 2)
        values = globs.v_cache[layer, live, :length].transpose(1, 2)
        attn = F.scaled_dot_product_attention(
            q.float().unsqueeze(2), keys.float(), values.float(),
            attn_mask=mask[:, None, None, :], enable_gqa=True,
        ).flatten(1).to(x.dtype)
        globs.attn_out[live] = attn
        x = x + F.linear(attn, globs.o_proj_weights[layer])
        norm = _rms_norm(x, globs.mlp_norm_weights[layer], eps)
        up = F.linear(norm, globs.up_proj_weights[layer])
        gate = F.linear(norm, globs.gate_proj_weights[layer])
        silu = F.silu(gate) * up
        globs.silu_out[live] = silu
        x = x + F.linear(silu, globs.down_proj_weights[layer])
    globs.hidden_states[live] = x
    if layers == Config.num_hidden_layers:
        norm = _rms_norm(x, globs.lm_head_norm_weights, eps)
        globs.logits[live] = F.linear(norm, globs.lm_head_weights)
