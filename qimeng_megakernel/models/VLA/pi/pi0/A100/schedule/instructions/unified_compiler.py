"""5-opcode schedule compiler for the SM80 Pi0 A100 MegaKernel.

Lowers SigLIP (1/2/3 views), PaliGemma, Action Expert (10 flow steps), and
standalone op/layer/module schedules onto the 5 Ampere SM80 opcodes:
  1. MmaGemm     (all single-B SM80 MMA + cp.async.cg projections & epilogues)
  2. MmaDualGemm (Gemma & AE same-A dual-B GeGLU FFNs)
  3. FlashAttn   (SigLIP MHA, Gemma MQA, AE BlockPrefixCausal MQA)
  4. AttnReduce  (Gemma & AE split-KV attention reduction)
  5. NormAux     (LN/RMSN stats + deterministic FP32 Split-K reduction)
"""
from __future__ import annotations

from dataclasses import dataclass
from heapq import heapreplace
from itertools import zip_longest
from typing import Callable, Sequence

import torch

from qimeng_megakernel.models.instruction import Instruction

from ..pi0_config import Pi0A100Config as C
from . import instruction_defs as I
from . import scheduler

UNIFIED_INSTRUCTION_WIDTH = 16

# Opcodes (must match kernel/instruction_list.cuh)
OP_NOOP, OP_MMA_GEMM, OP_MMA_DUAL_GEMM, OP_FLASH_ATTN, OP_ATTN_REDUCE, OP_NORM_AUX = range(6)

# Tensor descriptor IDs (must match kernel/globals.cuh::TensorDescId)
(
    DESC_SIGLIP_PATCH_IN, DESC_SIGLIP_PATCH_W, DESC_SIGLIP_VISION_X, DESC_SIGLIP_X_NORMED,
    DESC_SIGLIP_QKV_W, DESC_SIGLIP_ATTN_OUT, DESC_SIGLIP_OPROJ_W, DESC_SIGLIP_FC1_W,
    DESC_SIGLIP_FC1_BUF, DESC_SIGLIP_FC2_W, DESC_SIGLIP_PROJ_W,
    DESC_GEMMA_ENC_X, DESC_GEMMA_QKV_W, DESC_GEMMA_QKV_BUF, DESC_GEMMA_K_CACHE,
    DESC_GEMMA_V_CACHE, DESC_GEMMA_ATTN_OUT, DESC_GEMMA_OPROJ_W, DESC_GEMMA_GATE_W,
    DESC_GEMMA_UP_W, DESC_GEMMA_UP_BUF, DESC_GEMMA_DOWN_W,
    DESC_AE_X, DESC_AE_QKV_W_32, DESC_AE_QKV_BUF, DESC_AE_K_CACHE,
    DESC_AE_V_CACHE, DESC_AE_ATTN_OUT, DESC_AE_OPROJ_W, DESC_AE_GATE_W_32,
    DESC_AE_UP_W_32, DESC_AE_FFN_BUF, DESC_AE_DOWN_W, DESC_AE_NOISE,
    DESC_AE_ACT_W_IN_32, DESC_AE_ACT_H, DESC_AE_ACT_W_MLP_32, DESC_AE_ACT_W_OUT_32,
) = range(38)

# Output buffer IDs (must match kernel/globals.cuh::OutBufId)
(
    OUT_SIGLIP_VISION_X, OUT_SIGLIP_QKV_BUF, OUT_SIGLIP_FC1_BUF, OUT_SIGLIP_PROJ_OUT,
    OUT_GEMMA_ENC_X, OUT_GEMMA_QKV_BUF, OUT_GEMMA_UP_BUF, OUT_AE_QKV_BUF,
    OUT_AE_FFN_BUF, OUT_AE_ACT_H, OUT_AE_X_ACC, OUT_AE_NOISE, OUT_SPLITK_FP32,
) = range(13)

# Bias buffer IDs (must match kernel/globals.cuh::BiasBufId)
BIAS_NONE, BIAS_SIGLIP_PATCH, BIAS_SIGLIP_OPROJ, BIAS_SIGLIP_FC2, BIAS_SIGLIP_PROJ = range(5)

# GEMM tile & epilogue modes (must match kernel/ops/mma_gemm.cu)
TILE_M128_N128 = 0
TILE_M64_N128 = 2
TILE_M64_N32 = 4
TILE_M64_N64_PAIR = 5
TILE_M16_N32 = 6
TILE_M16_N64_PAIR = 7

(
    EPI_PLAIN, EPI_BIAS, EPI_BIAS_RESID, EPI_BIAS_RESID_SIGLIP_STATS,
    EPI_SIGLIP_LNFOLD, EPI_SIGLIP_LNFOLD_GELU, EPI_SPLITK_FP32,
    EPI_GEMMA_QKV_ROPE, EPI_GEMMA_RESID_STATS, EPI_AE_QKV_ROPE,
    EPI_AE_ACT_IN, EPI_AE_ACT_MLP, EPI_AE_ACT_OUT,
) = range(13)

# Attention modes (must match kernel/ops/flash_attn.cu::AttnMode)
ATTN_SIGLIP_MHA, ATTN_GEMMA_MQA, ATTN_AE_MQA, ATTN_AE_HEAD_BLOCK = range(4)

# NormAux sub-ops (must match kernel/ops/norm_aux.cu::NormAuxSubOp)
(
    SUBOP_SIGLIP_STATS, SUBOP_SIGLIP_FINAL_NORM, SUBOP_SIGLIP_SPLITK_REDUCE,
    SUBOP_GEMMA_RMSN, SUBOP_GEMMA_SPLITK_REDUCE, SUBOP_AE_RMSN, SUBOP_AE_SPLITK_REDUCE,
) = range(7)


@dataclass(frozen=True)
class CompiledSchedule:
    instructions: torch.Tensor
    num_barriers: int


def _pack_cfg(tile_mode: int, epi_mode: int, aux0: int = 0, aux1: int = 0, aux2: int = 0) -> int:
    return (
        (tile_mode & 7)
        | ((epi_mode & 31) << 3)
        | ((aux0 & 255) << 8)
        | ((aux1 & 255) << 16)
        | ((aux2 & 255) << 24)
    )


def _gemm(
    desc_a: int, desc_b: int, a_row: int, b_row: int, k_begin: int, k_end: int,
    out_buf: int, out_row: int, out_col: int, cfg: int,
    extra0: int = 0, extra1: int = 0, dep: tuple[int, int] = (-1, 0), pub_id: int = -1,
) -> list[int]:
    return [
        OP_MMA_GEMM, desc_a, desc_b, a_row, b_row, k_begin, k_end,
        out_buf, out_row, out_col, cfg, extra0, extra1, dep[0], dep[1], pub_id,
    ]


def _dual(
    desc_a: int, desc_b0: int, desc_b1: int, a_row: int, b_row: int, k_begin: int, k_end: int,
    out_buf: int, out_row: int, out_col: int, dual_mode: int, norm_sel: int, is_ae: int,
    max_r: int = 0, dep: tuple[int, int] = (-1, 0), pub_id: int = -1,
) -> list[int]:
    mode_flags = (dual_mode & 3) | ((norm_sel & 63) << 2) | ((is_ae & 1) << 8)
    return [
        OP_MMA_DUAL_GEMM, desc_a, desc_b0, desc_b1, a_row, b_row, k_begin, k_end,
        out_buf, out_row, out_col, mode_flags, max_r, dep[0], dep[1], pub_id,
    ]


def _attn(
    attn_mode: int, layer: int, head_idx: int, kv_split: int, q_row_start: int,
    kv_blk0: int, kv_nblk: int, kv_valid_end: int, prefix_len: int, state_key: int,
    kv_base_row: int, direct_out: int, max_r: int = 0,
    dep: tuple[int, int] = (-1, 0), pub_id: int = -1, query_rows: int = 0,
) -> list[int]:
    mode_layer = (
        (attn_mode & 3) | ((layer & 63) << 2)
        | ((head_idx & 255) << 8) | ((kv_split & 255) << 16)
    )
    return [
        OP_FLASH_ATTN, mode_layer, q_row_start, kv_blk0, kv_nblk, kv_valid_end,
        prefix_len, state_key, kv_base_row, direct_out, max_r, query_rows, 0,
        dep[0], dep[1], pub_id,
    ]


def _attn_reduce(
    is_ae: int, q_row0: int, head_idx: int, col_start: int, col_width: int,
    n_splits: int, n_rows: int, dep: tuple[int, int] = (-1, 0), pub_id: int = -1,
) -> list[int]:
    return [
        OP_ATTN_REDUCE, is_ae, q_row0, head_idx, col_start, col_width, n_splits, n_rows,
        0, 0, 0, 0, 0, dep[0], dep[1], pub_id,
    ]


def _norm_aux(
    sub_op: int, token_row: int, num_tokens: int, param0: int = 0, param1: int = 0,
    num_splits: int = 0, split_rows: int = 0, bias_layer: int = 0,
    dep: tuple[int, int] = (-1, 0), pub_id: int = -1,
) -> list[int]:
    return [
        OP_NORM_AUX, sub_op, token_row, num_tokens, param0, param1, num_splits, split_rows,
        bias_layer, 0, 0, 0, 0, dep[0], dep[1], pub_id,
    ]


class _UnifiedBuilder:
    """Monotonic barrier allocator + round-robin SM queue packer."""

    def __init__(self, sm_count: int = C.sm_count) -> None:
        self.sm_count = sm_count
        self.bar_id = 0
        self.work: list[list[int]] = []

    def alloc_bar(self) -> int:
        bid = self.bar_id
        self.bar_id += 1
        return bid

    def emit_phase(self, items: list[list[int]]) -> tuple[int, int]:
        if not items:
            return (-1, 0)
        pub = self.alloc_bar()
        for w in items:
            w[15] = pub
        self.work.extend(items)
        return (pub, len(items))

    def _balance_tiles(self, items: list[list[int]], costs: list[int]) -> list[list[int]]:
        """Place heavier tiles first, preserving issue order within each SM queue."""
        loads = [(0, sm) for sm in range(self.sm_count)]
        placement = [0] * len(items)
        for i in sorted(range(len(items)), key=costs.__getitem__, reverse=True):
            cost, sm = loads[0]
            placement[i] = sm
            heapreplace(loads, (cost + costs[i], sm))
        queues: list[list[list[int]]] = [[] for _ in loads]
        for sm, item in zip(placement, items):
            queues[sm].append(item)
        noop = [0] * UNIFIED_INSTRUCTION_WIDTH
        return [item for wave in zip_longest(*queues, fillvalue=noop) for item in wave]

    def emit_groups(
        self, items: list[list[int]], key: Callable[[list[int]], object], *, costs: list[int] | None = None,
    ) -> dict[object, tuple[int, int]]:
        """Publish separate counters for tiles consumed together, preserving queue order."""
        counts: dict[object, tuple[int, int]] = {}
        for words in items:
            group = key(words)
            barrier, count = counts.get(group, (None, 0))
            if barrier is None:
                barrier = self.alloc_bar()
            words[15] = barrier
            counts[group] = (barrier, count + 1)
        self.work.extend(items if costs is None else self._balance_tiles(items, costs))
        return counts

    def finalize(self, device: torch.device) -> CompiledSchedule:
        queues: list[list[list[int]]] = [[] for _ in range(self.sm_count)]
        for i, words in enumerate(self.work):
            queues[i % self.sm_count].append(words)
        # Barrier thresholds increase monotonically; a CTA needs to wait once per threshold.
        for queue in queues:
            acquired: dict[int, int] = {}
            for i, words in enumerate(queue):
                barrier, threshold = words[13], words[14]
                if threshold:
                    if acquired.get(barrier, 0) >= threshold:
                        queue[i] = words[:13] + [-1, 0, words[15]]
                    else:
                        acquired[barrier] = threshold
        depth = max((len(q) for q in queues), default=1)
        noop = [0] * UNIFIED_INSTRUCTION_WIDTH
        for q in queues:
            q.extend([noop] * (depth - len(q)))
        tensor = torch.tensor(queues, dtype=torch.int32, device=device).unsqueeze(0).contiguous()
        return CompiledSchedule(instructions=tensor, num_barriers=max(1, self.bar_id))


# ── Phase Emitters (SigLIP, Gemma, Action Expert) ───────────────────────────


def _projection_rows(rows: int, columns: int, sm_count: int) -> tuple[int, int]:
    """Use 64-row CTAs when the projection still fits in one execution wave."""
    if rows <= 320 and ((rows + 63) // 64) * (columns // 128) <= sm_count:
        return 64, TILE_M64_N128
    return 128, TILE_M128_N128


def _siglip_wave_split_gemm(
    b: _UnifiedBuilder, m_tiles: int, n_tiles: int, desc_b: int, b_row_base: int,
    out_buf: int, epi_mode: int, layer: int, aux1: int, extra0: int,
    dep_ready: dict[object, tuple[int, int]],
    out_pos: Callable[[int, int], tuple[int, int]],
    group_key: Callable[[list[int]], object],
) -> dict[object, tuple[int, int]]:
    """Emit SigLIP M128_N128 tiles, subdividing spare-wave tiles into 64-row halves."""
    spare_sms = max(0, b.sm_count - m_tiles * n_tiles)
    items: list[list[int]] = []
    for m in range(m_tiles):
        for n in range(n_tiles):
            split = n * m_tiles + m < spare_sms
            cfg = _pack_cfg(TILE_M64_N128 if split else TILE_M128_N128, epi_mode, aux0=layer, aux1=aux1)
            for row in range(m * 128, (m + 1) * 128, 64 if split else 128):
                out_row, out_col = out_pos(row, n)
                items.append(_gemm(
                    DESC_SIGLIP_VISION_X, desc_b, row, b_row_base + n * 128, 0, C.vision_width,
                    out_buf, out_row, out_col, cfg, extra0=extra0, extra1=n * 128, dep=dep_ready[m],
                ))
    return b.emit_groups(items, group_key)


def _emit_siglip_patch(b: _UnifiedBuilder, views: int, dep: tuple[int, int]) -> dict[object, tuple[int, int]]:
    seq = C.siglip_seq_for(views)
    cfg = _pack_cfg(TILE_M128_N128, EPI_BIAS_RESID, aux0=0, aux1=BIAS_SIGLIP_PATCH)
    items = [
        _gemm(
            DESC_SIGLIP_PATCH_IN, DESC_SIGLIP_PATCH_W, m * 128, n * 128, 0, 768,
            OUT_SIGLIP_VISION_X, m * 128, n * 128, cfg, dep=dep,
        )
        for m in range(seq // 128)
        for n in range(1280 // 128)
    ]
    return b.emit_groups(items, lambda w: w[8] // 128)


def _emit_siglip_layer(
    b: _UnifiedBuilder, layer: int, views: int, row_ready: dict[object, tuple[int, int]], *,
    fuse_prev_fc2_splits: int = 0, prev_fc2_layer: int = 0, append_fc2_reduce: bool = False,
) -> dict[object, tuple[int, int]]:
    seq = C.siglip_seq_for(views)
    m_tiles = seq // 128
    oproj_rows, oproj_mode = _projection_rows(seq, 1280, b.sm_count)
    stats_tiles = C.vision_width // 128
    ln_attn_sr = 2 * stats_tiles

    # 1. LayerNorm stats (+ fused previous FC2 Split-K reduction); split to 4 rows when 1 wave fits.
    ln_step = 4 if seq // 4 <= b.sm_count else 8
    ln_items = [
        _norm_aux(
            SUBOP_SIGLIP_STATS, tok, min(ln_step, row + 128 - tok),
            param0=ln_attn_sr, param1=ln_attn_sr + 1, num_splits=fuse_prev_fc2_splits,
            split_rows=seq, bias_layer=prev_fc2_layer, dep=row_ready[tok // 128],
        )
        for row in range(0, seq, 128)
        for tok in range(row, row + 128, ln_step)
    ]
    stats_ready = b.emit_groups(ln_items, lambda w: w[2] // 128)

    # 2. SigLIP QKV (LN-fold), wave-split when spare SMs allow 64-row tiles.
    qkv_ready = _siglip_wave_split_gemm(
        b, m_tiles, 3840 // 128, DESC_SIGLIP_QKV_W, layer * 3840, OUT_SIGLIP_QKV_BUF,
        EPI_SIGLIP_LNFOLD, layer, 1, ln_attn_sr, stats_ready,
        lambda row, n: (row, n * 128), lambda w: w[3] // 256,
    )

    # 3. SigLIP Attention (64 query rows with split-WG KV when 1 wave fits, else 128 rows).
    attn_rows = 64 if (seq // 64) * C.vision_num_heads <= b.sm_count else 128
    attn_group = max(attn_rows, oproj_rows)
    attn_items = [
        _attn(
            ATTN_SIGLIP_MHA, layer, h, 0, v * 256 + qt * attn_rows, 0, 4, 256,
            0, 0, v * 256, 1, dep=qkv_ready[v], query_rows=attn_rows if attn_rows == 64 else 0,
        )
        for v in range(views)
        for qt in range(256 // attn_rows)
        for h in range(C.vision_num_heads)
    ]
    attn_ready = b.emit_groups(attn_items, lambda w: w[2] // attn_group)

    # 4. SigLIP OProj (bias + residual + partial LN stats for FC1)
    oproj_items = [
        _gemm(
            DESC_SIGLIP_ATTN_OUT, DESC_SIGLIP_OPROJ_W, m * oproj_rows, layer * 1280 + n * 128,
            0, 1280, OUT_SIGLIP_VISION_X, m * oproj_rows, n * 128,
            _pack_cfg(oproj_mode, EPI_BIAS_RESID_SIGLIP_STATS, aux0=layer, aux1=BIAS_SIGLIP_OPROJ, aux2=n),
            extra0=stats_tiles, dep=attn_ready[m * oproj_rows // attn_group],
        )
        for m in range((seq + oproj_rows - 1) // oproj_rows)
        for n in range(stats_tiles)
    ]
    oproj_ready = b.emit_groups(oproj_items, lambda w: w[3] // 128)

    # 5. SigLIP FC1 (LN-fold + GeLU -> split-major fc1_buf [6*seq, 768])
    mlp_tiles = (C.vision_mlp_width + 127) // 128
    mlp_k_pad = (C.vision_mlp_width + 63) // 64 * 64
    fc1_ready = _siglip_wave_split_gemm(
        b, m_tiles, mlp_tiles, DESC_SIGLIP_FC1_W, layer * 4608, OUT_SIGLIP_FC1_BUF,
        EPI_SIGLIP_LNFOLD_GELU, layer, stats_tiles, 0, oproj_ready,
        lambda row, n: ((n // 6) * seq + row, (n % 6) * 128), lambda w: w[8] // 128 * 128,
    )

    # 6. SigLIP FC2 (6 deterministic FP32 splits -> splitk_fp32)
    fc2_cfg = _pack_cfg(TILE_M128_N128, EPI_SPLITK_FP32)
    fc2_items = [
        _gemm(
            DESC_SIGLIP_FC1_BUF, DESC_SIGLIP_FC2_W, sp * seq + m * 128,
            (layer * 6 + sp) * 1280 + n * 128, 0, min(768, mlp_k_pad - sp * 768),
            OUT_SPLITK_FP32, sp * seq + m * 128, n * 128, fc2_cfg, extra1=1280,
            dep=fc1_ready[sp * seq + m * 128],
        )
        for m in range(m_tiles)
        for sp in range(6)
        for n in range(C.vision_width // 128)
    ]
    row_ready = b.emit_groups(fc2_items, lambda w: (w[8] % seq) // 128)

    if append_fc2_reduce:
        red_items = [
            _norm_aux(
                SUBOP_SIGLIP_SPLITK_REDUCE, tok, min(8, seq - tok),
                num_splits=6, split_rows=seq, bias_layer=layer, dep=row_ready[tok // 128],
            )
            for tok in range(0, seq, 8)
        ]
        row_ready = b.emit_groups(red_items, lambda w: w[2] // 128)
    return row_ready


def _emit_siglip_projector(
    b: _UnifiedBuilder, views: int, dep: tuple[int, int], *, direct_to_gemma: bool,
) -> tuple[int, int]:
    seq = C.siglip_seq_for(views)
    out_buf = OUT_GEMMA_ENC_X if direct_to_gemma else OUT_SIGLIP_PROJ_OUT
    proj_cfg = _pack_cfg(TILE_M128_N128, EPI_BIAS, aux0=0, aux1=BIAS_SIGLIP_PROJ)
    return b.emit_phase([
        _gemm(
            DESC_SIGLIP_X_NORMED, DESC_SIGLIP_PROJ_W, m * 128, n * 128, 0, C.vision_width,
            out_buf, m * 128, n * 128, proj_cfg, dep=dep,
        )
        for m in range(seq // 128)
        for n in range(C.encoder_width // 128)
    ])


def _emit_siglip_tail(
    b: _UnifiedBuilder, views: int, row_ready: dict[object, tuple[int, int]], *,
    fuse_prev_fc2_splits: int = 0, prev_fc2_layer: int = C.vision_layers - 1, direct_to_gemma: bool = False,
) -> tuple[int, int]:
    seq = C.siglip_seq_for(views)
    fn_items = [
        _norm_aux(
            SUBOP_SIGLIP_FINAL_NORM, tok, min(8, row + 128 - tok),
            param0=2 * C.vision_layers, num_splits=fuse_prev_fc2_splits,
            split_rows=seq, bias_layer=prev_fc2_layer, dep=row_ready[tok // 128],
        )
        for row in range(0, seq, 128)
        for tok in range(row, row + 128, 8)
    ]
    return _emit_siglip_projector(b, views, b.emit_phase(fn_items), direct_to_gemma=direct_to_gemma)


def _emit_gemma_layer(
    b: _UnifiedBuilder, layer: int, seq_len: int, kv_stride: int, dep: tuple[int, int], *,
    prev_was_fused_down: bool = False, prev_was_splitk_down: int = 0,
    kv_only: bool = False, first_qkv_col: int = 0, append_splitk_reduce: bool = False,
) -> tuple[tuple[int, int], bool, int]:
    seq_pad = C.encoder_seq_pad_for(seq_len)
    m_tiles = seq_pad // 128
    down_splits = scheduler.unified_down_splits(seq_len)

    # 1. RMSN_ATTN (skip when previous single-split Down fused partial RMS stats)
    if prev_was_fused_down:
        qkv_norm_sel = 2
    else:
        dep = b.emit_phase([
            _norm_aux(
                SUBOP_GEMMA_RMSN, tok, min(8, seq_len - tok), param0=0,
                num_splits=prev_was_splitk_down, split_rows=seq_pad, dep=dep,
            )
            for tok in range(0, seq_len, 8)
        ])
        qkv_norm_sel = 0

    # 2. Gemma QKV + RoPE (+ K/V cache write)
    rows, tile_mode = _projection_rows(seq_len, C.encoder_qkv_out - first_qkv_col, b.sm_count)
    qkv_cfg = _pack_cfg(tile_mode, EPI_GEMMA_QKV_ROPE, aux0=layer, aux1=qkv_norm_sel)
    dep = b.emit_phase([
        _gemm(
            DESC_GEMMA_ENC_X, DESC_GEMMA_QKV_W, m * rows, layer * C.encoder_qkv_out + n * 128,
            0, C.encoder_width, OUT_GEMMA_QKV_BUF, m * rows, n * 128, qkv_cfg, dep=dep,
        )
        for m in range((seq_len + rows - 1) // rows)
        for n in range(first_qkv_col // 128, C.encoder_qkv_out // 128)
    ])
    if kv_only:
        return dep, False, 0

    # 3. Gemma Attention Partial + Reduce
    spans = scheduler.kv_spans(seq_len)
    n_splits = len(spans)
    direct = int(n_splits == 1)
    attn_items = [
        _attn(
            ATTN_GEMMA_MQA, layer, h, sp, qt * 128, b0, cnt, seq_len, 0, 0,
            layer * kv_stride, direct, dep=dep,
        )
        for qt in range(m_tiles)
        for h in range(C.num_heads)
        for sp, (b0, cnt) in enumerate(spans)
    ]
    if direct:
        attn_ready = b.emit_groups(attn_items, lambda w: w[2])
    else:
        partial_ready = b.emit_groups(attn_items, lambda w: (w[2], (w[1] >> 8) & 255))
        red_items = [
            _attn_reduce(0, qt * 128, h, half * 128, 128, n_splits, 128, dep=partial_ready[qt * 128, h])
            for qt in range(m_tiles)
            for h in range(C.num_heads)
            for half in range(2)
        ]
        attn_ready = b.emit_groups(red_items, lambda w: w[2])

    # 4. Gemma OProj (residual + partial RMS stats for FFN into rows 18..33)
    rows, tile_mode = _projection_rows(seq_len, C.encoder_width, b.sm_count)
    oproj_items = [
        _gemm(
            DESC_GEMMA_ATTN_OUT, DESC_GEMMA_OPROJ_W, m * rows, layer * C.encoder_width + n * 128,
            0, C.encoder_width, OUT_GEMMA_ENC_X, m * rows, n * 128,
            _pack_cfg(tile_mode, EPI_GEMMA_RESID_STATS, aux2=n), extra0=18,
            dep=attn_ready[m * rows // 128 * 128],
        )
        for m in range((seq_len + rows - 1) // rows)
        for n in range(C.encoder_width // 128)
    ]
    oproj_ready = b.emit_groups(oproj_items, lambda w: w[8] // 128)

    # 5. Gemma FFN Dual-B (rotate the short final row panel across SM queues per wave)
    ffn_coords = [
        ((i + (n * m_tiles // b.sm_count if b.sm_count % m_tiles == 0 else 0)) % m_tiles, n)
        for n in range(C.encoder_mlp_width // 128)
        for i in range(m_tiles)
    ]
    ffn_items = [
        _dual(
            DESC_GEMMA_ENC_X, DESC_GEMMA_GATE_W, DESC_GEMMA_UP_W, m * 128,
            layer * C.encoder_mlp_width + n * 128, 0, C.encoder_width,
            OUT_GEMMA_UP_BUF, m * 128, n * 128, dual_mode=0, norm_sel=3, is_ae=0, dep=oproj_ready[m],
        )
        for m, n in ffn_coords
    ]
    segment = C.encoder_mlp_width // max(1, down_splits)
    costs = (
        [2 if w[4] + 128 <= seq_len else 1 for w in ffn_items]
        if 0 < seq_len % 128 <= 16 and b.sm_count % m_tiles == 0 else None
    )
    gemma_ready = b.emit_groups(ffn_items, lambda w: (w[9], w[10] // segment), costs=costs)

    # 6. Gemma Down (fused residual RMS stats at 1 split, else deterministic FP32 split-K)
    if down_splits <= 1:
        dep = b.emit_phase([
            _gemm(
                DESC_GEMMA_UP_BUF, DESC_GEMMA_DOWN_W, m * 128, layer * C.encoder_width + n * 128,
                0, C.encoder_mlp_width, OUT_GEMMA_ENC_X, m * 128, n * 128,
                _pack_cfg(TILE_M128_N128, EPI_GEMMA_RESID_STATS, aux2=n), extra0=2,
                dep=gemma_ready[m * 128, 0],
            )
            for m in range(m_tiles)
            for n in range(C.encoder_width // 128)
        ])
        return dep, True, 0

    k_per_split = C.encoder_mlp_width // down_splits
    dep = b.emit_phase([
        _gemm(
            DESC_GEMMA_UP_BUF, DESC_GEMMA_DOWN_W, m * 128, layer * C.encoder_width + n * 128,
            sp * k_per_split, (sp + 1) * k_per_split, OUT_SPLITK_FP32,
            sp * seq_pad + m * 128, n * 128, _pack_cfg(TILE_M128_N128, EPI_SPLITK_FP32),
            extra1=C.encoder_width, dep=gemma_ready[m * 128, sp],
        )
        for sp in range(down_splits)
        for n in range(C.encoder_width // 128)
        for m in range(m_tiles)
    ])
    if append_splitk_reduce:
        dep = b.emit_phase([
            _norm_aux(
                SUBOP_GEMMA_SPLITK_REDUCE, tok, min(8, seq_len - tok),
                num_splits=down_splits, split_rows=seq_pad, dep=dep,
            )
            for tok in range(0, seq_len, 8)
        ])
        return dep, False, 0
    return dep, False, down_splits


def _emit_ae_layer(
    b: _UnifiedBuilder, layer: int, layout: dict[str, int], kv_stride: int, dep: tuple[int, int], *,
    fuse_prev_down_splits: int = 0, append_down_reduce: bool = False, active_rows: int = 64,
) -> tuple[int, int]:
    # 1. AE RMSN_ATTN (active_rows CTAs x 1 token, 256 threads cooperate)
    dep = b.emit_phase([
        _norm_aux(SUBOP_AE_RMSN, tok, 1, param0=0, num_splits=fuse_prev_down_splits, split_rows=64, dep=dep)
        for tok in range(active_rows)
    ])

    # 2. AE QKV + RoPE
    narrow = active_rows <= 16
    tile_rows = min(64, max(16, 1 << (active_rows - 1).bit_length()))
    pair_tile = TILE_M16_N64_PAIR if narrow else TILE_M64_N64_PAIR
    qkv_cfg = _pack_cfg(TILE_M16_N32 if narrow else TILE_M64_N32, EPI_AE_QKV_ROPE, aux0=layer, aux2=tile_rows)
    dep = b.emit_phase([
        _gemm(
            DESC_AE_X, DESC_AE_QKV_W_32, 0, layer * C.encoder_qkv_out + n * 32, 0, C.decoder_width,
            OUT_AE_QKV_BUF, 0, n * 32, qkv_cfg, extra0=layout["state_key"], dep=dep,
        )
        for n in range(C.encoder_qkv_out // 32)
    ])

    # 3. AE FlashAttention + Reduce (step prefix spans to 2 blocks when 2-panel 32-row blocks fit 1 wave)
    spans = scheduler.ae_attn_spans(
        layout["prefix_len"], seq=layout["seq"],
        prefix_splits=scheduler.prefix_splits_for(layout["prefix_len"], 1),
    )
    if active_rows > 32 and b.sm_count // 2 < C.num_heads * len(spans) <= b.sm_count:
        spans = scheduler.ae_attn_spans(
            layout["prefix_len"], seq=layout["seq"],
            prefix_splits=scheduler.prefix_splits_for(layout["prefix_len"], 2),
        )
    n_splits = len(spans)
    head_splits = C.num_heads * n_splits
    query_rows = 16 if ((active_rows + 15) // 16) * head_splits <= b.sm_count else 32
    head_blocks = ((active_rows + query_rows - 1) // query_rows) * head_splits
    if active_rows > query_rows and head_splits <= b.sm_count < head_blocks:
        query_rows, head_blocks = 64, head_splits
    single_head = narrow or head_blocks <= b.sm_count
    heads_per_cta = 1 if single_head else 2

    attn_items = [
        _attn(
            ATTN_AE_HEAD_BLOCK if single_head else ATTN_AE_MQA, layer, head, si, query,
            b0, nblk, span_end, layout["prefix_len"], layout["state_key"], layer * kv_stride, 0,
            max_r=active_rows, dep=dep, query_rows=query_rows if single_head else 0,
        )
        for query in range(0, active_rows, query_rows if single_head else 64)
        for si, (b0, nblk, span_end) in enumerate(spans)
        for head in range(0, C.num_heads, heads_per_cta)
    ]
    head_ready = b.emit_groups(attn_items, lambda w: (w[1] >> 8) & 255)

    reduce_width = 64 if active_rows <= 32 else 32
    red_items = [
        _attn_reduce(
            1, 0, h, col, reduce_width, n_splits, active_rows,
            dep=head_ready[h // heads_per_cta * heads_per_cta],
        )
        for h in range(C.num_heads)
        for col in range(0, 256, reduce_width)
    ]
    pair_ready = b.emit_groups(red_items, lambda w: w[3] // 2)

    # 4. AE OProj (4 FP32 splits over head pairs) -> 5. RMSN_FFN
    oproj_cfg = _pack_cfg(pair_tile, EPI_SPLITK_FP32, aux2=tile_rows)
    dep = b.emit_phase([
        _gemm(
            DESC_AE_ATTN_OUT, DESC_AE_OPROJ_W, 2 * sp * 64,
            (layer * 8 + 2 * sp) * C.decoder_width + n * 64, 0, 256, OUT_SPLITK_FP32,
            sp * 64, n * 64, oproj_cfg, extra0=active_rows, extra1=C.decoder_width, dep=pair_ready[sp],
        )
        for sp in range(4)
        for n in range(C.decoder_width // 64)
    ])
    dep = b.emit_phase([
        _norm_aux(SUBOP_AE_RMSN, tok, 1, param0=1, num_splits=4, split_rows=64, dep=dep)
        for tok in range(active_rows)
    ])

    # 6. AE Dual-B FFN -> 7. Down (8 FP32 splits)
    ffn_items = [
        _dual(
            DESC_AE_X, DESC_AE_GATE_W_32, DESC_AE_UP_W_32, 0, layer * C.decoder_mlp_width + n * 32,
            0, C.decoder_width, OUT_AE_FFN_BUF, (n // 8) * 64, (n % 8) * 32,
            dual_mode=2 if narrow else 1, norm_sel=1, is_ae=1, max_r=active_rows, dep=dep,
        )
        for n in range(C.decoder_mlp_width // 32)
    ]
    ffn_ready = b.emit_groups(ffn_items, lambda w: w[9] // 128)

    down_cfg = _pack_cfg(pair_tile, EPI_SPLITK_FP32, aux2=tile_rows)
    dep = b.emit_phase([
        _gemm(
            DESC_AE_FFN_BUF, DESC_AE_DOWN_W, 2 * sp * 64,
            (layer * 16 + 2 * sp) * C.decoder_width + n * 64, 0, 256, OUT_SPLITK_FP32,
            sp * 64, n * 64, down_cfg, extra0=active_rows, extra1=C.decoder_width, dep=ffn_ready[sp],
        )
        for sp in range(8)
        for n in range(C.decoder_width // 64)
    ])
    if append_down_reduce:
        dep = b.emit_phase([
            _norm_aux(SUBOP_AE_SPLITK_REDUCE, tok, min(8, 64 - tok), num_splits=8, split_rows=64, dep=dep)
            for tok in range(0, 64, 8)
        ])
    return dep


def _emit_ae_act_in(
    b: _UnifiedBuilder, bias_row: int, dep: tuple[int, int],
) -> tuple[int, int]:
    cfg = _pack_cfg(TILE_M64_N32, EPI_AE_ACT_IN, aux0=bias_row)
    return b.emit_phase([
        _gemm(
            DESC_AE_NOISE, DESC_AE_ACT_W_IN_32, 0, n * 32, 0, 256,
            OUT_AE_ACT_H, 0, n * 32, cfg, dep=dep,
        )
        for n in range(C.decoder_width // 32)
    ])


def _emit_ae_flow(
    b: _UnifiedBuilder, layout: dict[str, int], kv_stride: int, dep: tuple[int, int], *,
    num_steps: int = C.num_flow_steps,
) -> tuple[int, int]:
    active_rows = layout["seq"]
    for step in range(num_steps):
        dep = _emit_ae_act_in(b, step, dep)
        act_mlp_cfg = _pack_cfg(TILE_M64_N32, EPI_AE_ACT_MLP, aux0=10, aux1=active_rows)
        dep = b.emit_phase([
            _gemm(
                DESC_AE_ACT_H, DESC_AE_ACT_W_MLP_32, 0, n * 32, 0, C.decoder_width,
                OUT_AE_X_ACC, 0, n * 32, act_mlp_cfg, dep=dep,
            )
            for n in range(C.decoder_width // 32)
        ])
        for layer in range(C.decoder_layers):
            dep = _emit_ae_layer(
                b, layer, layout, kv_stride, dep,
                fuse_prev_down_splits=0 if layer == 0 else 8, active_rows=active_rows,
            )
        dep = b.emit_phase([
            _norm_aux(SUBOP_AE_RMSN, tok, 1, param0=2, num_splits=8, split_rows=64, dep=dep)
            for tok in range(active_rows)
        ])
        dep = b.emit_phase([
            _gemm(
                DESC_AE_X, DESC_AE_ACT_W_OUT_32, 0, 0, 0, C.decoder_width,
                OUT_AE_NOISE, 0, 0, _pack_cfg(TILE_M64_N32, EPI_AE_ACT_OUT, aux0=11, aux1=2), dep=dep,
            )
        ])
    return dep


# ── Public Compilation Entrypoints ──────────────────────────────────────────


def compile_whole_model(
    *, num_views: int, prompt_len: int, chunk: int,
    gemma_kv_stride: int = C.gemma_max_seq_pad, ae_kv_stride: int = C.gemma_max_seq_pad,
    device: torch.device, sm_count: int = C.sm_count,
) -> CompiledSchedule:
    """Compile one instruction table for SigLIP -> Gemma -> 10-step AE."""
    b = _UnifiedBuilder(sm_count=sm_count)
    seq_enc = C.encoder_seq_for(num_views, prompt_len)
    layout = C.ae_kv_layout_for(num_views, chunk, prompt_len)

    row_ready = _emit_siglip_patch(b, num_views, (-1, 0))
    for layer in range(C.vision_layers):
        row_ready = _emit_siglip_layer(
            b, layer, num_views, row_ready,
            fuse_prev_fc2_splits=0 if layer == 0 else 6, prev_fc2_layer=max(0, layer - 1),
        )
    dep = _emit_siglip_tail(
        b, num_views, row_ready,
        fuse_prev_fc2_splits=6, prev_fc2_layer=C.vision_layers - 1, direct_to_gemma=True,
    )

    prev_fused, prev_splitk = False, 0
    for layer in range(C.encoder_layers):
        kv_only = layer == C.encoder_layers - 1
        dep, prev_fused, prev_splitk = _emit_gemma_layer(
            b, layer, seq_enc, gemma_kv_stride, dep,
            prev_was_fused_down=prev_fused, prev_was_splitk_down=prev_splitk,
            kv_only=kv_only, first_qkv_col=C.encoder_width if kv_only else 0,
        )

    _emit_ae_flow(b, layout, ae_kv_stride, dep, num_steps=C.num_flow_steps)
    return b.finalize(device)


def compile_standalone_instructions(
    instructions: Sequence[Instruction], *, num_views: int, prompt_len: int, chunk: int,
    gemma_kv_stride: int, ae_kv_stride: int, device: torch.device, sm_count: int = C.sm_count,
) -> CompiledSchedule:
    """Compile a standalone op/layer/module instruction list onto the 5-opcode format."""
    if not instructions:
        return _UnifiedBuilder(sm_count).finalize(device)

    types = {type(inst) for inst in instructions}
    b = _UnifiedBuilder(sm_count=sm_count)
    seq_enc = C.encoder_seq_for(num_views, prompt_len)
    layout = C.ae_kv_layout_for(num_views, chunk, prompt_len)

    if types == {I.SiglipProjector}:
        _emit_siglip_projector(b, num_views, (-1, 0), direct_to_gemma=False)
        return b.finalize(device)

    if I.SiglipQkv in types:
        layers = sorted({inst.layer_idx for inst in instructions if isinstance(inst, I.SiglipQkv)})
        has_head_tail = I.SiglipPatch in types and I.SiglipProjector in types
        dep = (
            _emit_siglip_patch(b, num_views, (-1, 0))
            if has_head_tail else dict.fromkeys(range(C.siglip_seq_for(num_views) // 128), (-1, 0))
        )
        for idx, layer in enumerate(layers):
            is_last = idx == len(layers) - 1
            dep = _emit_siglip_layer(
                b, layer, num_views, dep,
                fuse_prev_fc2_splits=0 if idx == 0 else 6,
                prev_fc2_layer=layers[idx - 1] if idx > 0 else 0,
                append_fc2_reduce=is_last and not has_head_tail,
            )
        if has_head_tail:
            _emit_siglip_tail(
                b, num_views, dep, fuse_prev_fc2_splits=6, prev_fc2_layer=layers[-1], direct_to_gemma=False,
            )
        return b.finalize(device)

    if types == {I.GemmaRmsnAttn}:
        b.emit_phase([_norm_aux(SUBOP_GEMMA_RMSN, tok, min(8, seq_enc - tok)) for tok in range(0, seq_enc, 8)])
        return b.finalize(device)

    if I.GemmaQkvRope in types:
        layers = sorted({inst.layer_idx for inst in instructions if isinstance(inst, I.GemmaQkvRope)})
        has_last_down = any(
            isinstance(inst, (I.GemmaDown, I.GemmaDownSplitK)) and inst.layer_idx == layers[-1]
            for inst in instructions
        )
        dep, prev_fused, prev_splitk = (-1, 0), False, 0
        for idx, layer in enumerate(layers):
            is_last = idx == len(layers) - 1
            dep, prev_fused, prev_splitk = _emit_gemma_layer(
                b, layer, seq_enc, gemma_kv_stride, dep,
                prev_was_fused_down=prev_fused, prev_was_splitk_down=prev_splitk,
                kv_only=is_last and not has_last_down, append_splitk_reduce=is_last,
            )
        return b.finalize(device)

    if types == {I.AeActIn}:
        _emit_ae_act_in(b, int(instructions[0].bias_row), (-1, 0))  # type: ignore[attr-defined]
        return b.finalize(device)

    if I.AeActIn in types and I.AeActOut in types:
        _emit_ae_flow(b, layout, ae_kv_stride, (-1, 0),
                      num_steps=sum(1 for inst in instructions if isinstance(inst, I.AeActOut)))
        return b.finalize(device)

    if I.AeQkvRope in types:
        layers = sorted({inst.layer_idx for inst in instructions if isinstance(inst, I.AeQkvRope)})
        dep = (-1, 0)
        for idx, layer in enumerate(layers):
            dep = _emit_ae_layer(
                b, layer, layout, ae_kv_stride, dep,
                fuse_prev_down_splits=0 if idx == 0 else 8,
                append_down_reduce=idx == len(layers) - 1,
            )
        return b.finalize(device)

    raise ValueError(f"unsupported standalone instruction set: {sorted(t.__name__ for t in types)}")


__all__ = [
    "CompiledSchedule",
    "UNIFIED_INSTRUCTION_WIDTH",
    "compile_standalone_instructions",
    "compile_whole_model",
]
