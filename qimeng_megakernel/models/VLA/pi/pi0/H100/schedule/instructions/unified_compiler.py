"""5-opcode schedule compiler for the Pi0 H100 MegaKernel.

Lowers SigLIP (1/2/3 views), PaliGemma, Action Expert (10 flow steps), and
standalone op/layer/module schedules onto the 5 Hopper opcodes:
  1. WgmmaGemm     (all single-B WGMMA+TMA projections & epilogues)
  2. WgmmaDualGemm (Gemma & AE same-A dual-B GeGLU FFNs)
  3. FlashAttn     (SigLIP MHA, Gemma MQA, AE BlockPrefixCausal MQA)
  4. AttnReduce    (Gemma & AE split-KV attention reduction)
  5. NormAux       (LN/RMSN stats + deterministic FP32 Split-K reduction)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from qimeng_megakernel.models.instruction import Instruction

from ..pi0_config import Pi0H100Config as C
from . import instruction_defs as I
from . import scheduler


UNIFIED_INSTRUCTION_WIDTH = 16

# Opcodes (must match kernel/instruction_list.cuh)
OP_NOOP = 0
OP_WGMMA_GEMM = 1
OP_WGMMA_DUAL_GEMM = 2
OP_FLASH_ATTN = 3
OP_ATTN_REDUCE = 4
OP_NORM_AUX = 5

# TMA descriptor IDs (must match kernel/globals.cuh::TmaDescId)
DESC_SIGLIP_PATCH_IN = 0
DESC_SIGLIP_PATCH_W = 1
DESC_SIGLIP_VISION_X = 2
DESC_SIGLIP_X_NORMED = 3
DESC_SIGLIP_QKV_W = 4
DESC_SIGLIP_ATTN_OUT = 5
DESC_SIGLIP_OPROJ_W = 6
DESC_SIGLIP_FC1_W = 7
DESC_SIGLIP_FC1_BUF = 8
DESC_SIGLIP_FC2_W = 9
DESC_SIGLIP_PROJ_W = 10

DESC_GEMMA_ENC_X = 11
DESC_GEMMA_QKV_W = 12
DESC_GEMMA_QKV_BUF = 13
DESC_GEMMA_K_CACHE = 14
DESC_GEMMA_V_CACHE = 15
DESC_GEMMA_ATTN_OUT = 16
DESC_GEMMA_OPROJ_W = 17
DESC_GEMMA_GATE_W = 18
DESC_GEMMA_UP_W = 19
DESC_GEMMA_UP_BUF = 20
DESC_GEMMA_DOWN_W = 21

DESC_AE_X = 22
DESC_AE_QKV_W_32 = 23
DESC_AE_QKV_BUF = 24
DESC_AE_K_CACHE = 25
DESC_AE_V_CACHE = 26
DESC_AE_ATTN_OUT = 27
DESC_AE_OPROJ_W = 28
DESC_AE_GATE_W_32 = 29
DESC_AE_UP_W_32 = 30
DESC_AE_FFN_BUF = 31
DESC_AE_DOWN_W = 32
DESC_AE_NOISE = 33
DESC_AE_ACT_W_IN_32 = 34
DESC_AE_ACT_H = 35
DESC_AE_ACT_W_MLP_32 = 36
DESC_AE_ACT_W_OUT_32 = 37

# Output buffer IDs (must match kernel/globals.cuh::OutBufId)
OUT_SIGLIP_VISION_X = 0
OUT_SIGLIP_QKV_BUF = 1
OUT_SIGLIP_FC1_BUF = 2
OUT_SIGLIP_PROJ_OUT = 3
OUT_GEMMA_ENC_X = 4
OUT_GEMMA_QKV_BUF = 5
OUT_GEMMA_UP_BUF = 6
OUT_AE_QKV_BUF = 7
OUT_AE_FFN_BUF = 8
OUT_AE_ACT_H = 9
OUT_AE_X_ACC = 10
OUT_AE_NOISE = 11
OUT_SPLITK_FP32 = 12

# Bias buffer IDs (must match kernel/globals.cuh::BiasBufId)
BIAS_NONE = 0
BIAS_SIGLIP_PATCH = 1
BIAS_SIGLIP_OPROJ = 2
BIAS_SIGLIP_FC2 = 3
BIAS_SIGLIP_PROJ = 4

# GEMM tile modes (must match kernel/ops/wgmma_gemm.cu::GemmTileMode)
TILE_M128_N128 = 0
TILE_M128_N64 = 1
TILE_M64_N128 = 2
TILE_M64_N64 = 3
TILE_M64_N32 = 4
TILE_M64_N64_PAIR = 5

# GEMM epilogue modes (must match kernel/ops/wgmma_gemm.cu::GemmEpiMode)
EPI_PLAIN = 0
EPI_BIAS = 1
EPI_BIAS_RESID = 2
EPI_BIAS_RESID_SIGLIP_STATS = 3
EPI_SIGLIP_LNFOLD = 4
EPI_SIGLIP_LNFOLD_GELU = 5
EPI_SPLITK_FP32 = 6
EPI_GEMMA_QKV_ROPE = 7
EPI_GEMMA_RESID_STATS = 8
EPI_AE_QKV_ROPE = 9
EPI_AE_ACT_IN = 10
EPI_AE_ACT_MLP = 11
EPI_AE_ACT_OUT = 12

# Attention modes (must match kernel/ops/flash_attn.cu::AttnMode)
ATTN_SIGLIP_MHA = 0
ATTN_GEMMA_MQA = 1
ATTN_AE_MQA = 2

# NormAux sub-ops (must match kernel/ops/norm_aux.cu::NormAuxSubOp)
SUBOP_SIGLIP_STATS = 0
SUBOP_SIGLIP_FINAL_NORM = 1
SUBOP_SIGLIP_SPLITK_REDUCE = 2
SUBOP_GEMMA_RMSN = 3
SUBOP_GEMMA_SPLITK_REDUCE = 4
SUBOP_AE_RMSN = 5
SUBOP_AE_SPLITK_REDUCE = 6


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
    desc_a: int,
    desc_b: int,
    a_row: int,
    b_row: int,
    k_begin: int,
    k_end: int,
    out_buf: int,
    out_row: int,
    out_col: int,
    cfg: int,
    extra0: int = 0,
    extra1: int = 0,
    dep: tuple[int, int] = (-1, 0),
    pub_id: int = -1,
) -> list[int]:
    return [
        OP_WGMMA_GEMM,
        desc_a,
        desc_b,
        a_row,
        b_row,
        k_begin,
        k_end,
        out_buf,
        out_row,
        out_col,
        cfg,
        extra0,
        extra1,
        dep[0],
        dep[1],
        pub_id,
    ]


def _dual(
    desc_a: int,
    desc_b0: int,
    desc_b1: int,
    a_row: int,
    b_row: int,
    k_begin: int,
    k_end: int,
    out_buf: int,
    out_row: int,
    out_col: int,
    dual_mode: int,
    norm_sel: int,
    is_ae: int,
    max_r: int = 0,
    dep: tuple[int, int] = (-1, 0),
    pub_id: int = -1,
) -> list[int]:
    mode_flags = (dual_mode & 3) | ((norm_sel & 63) << 2) | ((is_ae & 1) << 8)
    return [
        OP_WGMMA_DUAL_GEMM,
        desc_a,
        desc_b0,
        desc_b1,
        a_row,
        b_row,
        k_begin,
        k_end,
        out_buf,
        out_row,
        out_col,
        mode_flags,
        max_r,
        dep[0],
        dep[1],
        pub_id,
    ]


def _attn(
    attn_mode: int,
    layer: int,
    head_idx: int,
    kv_split: int,
    q_row_start: int,
    kv_blk0: int,
    kv_nblk: int,
    kv_valid_end: int,
    prefix_len: int,
    state_key: int,
    kv_base_row: int,
    direct_out: int,
    max_r: int = 0,
    dep: tuple[int, int] = (-1, 0),
    pub_id: int = -1,
) -> list[int]:
    mode_layer = (
        (attn_mode & 3)
        | ((layer & 63) << 2)
        | ((head_idx & 255) << 8)
        | ((kv_split & 255) << 16)
    )
    return [
        OP_FLASH_ATTN,
        mode_layer,
        q_row_start,
        kv_blk0,
        kv_nblk,
        kv_valid_end,
        prefix_len,
        state_key,
        kv_base_row,
        direct_out,
        max_r,
        0,
        0,
        dep[0],
        dep[1],
        pub_id,
    ]


def _attn_reduce(
    is_ae: int,
    q_row0: int,
    head_idx: int,
    col_start: int,
    col_width: int,
    n_splits: int,
    n_rows: int,
    dep: tuple[int, int] = (-1, 0),
    pub_id: int = -1,
) -> list[int]:
    return [
        OP_ATTN_REDUCE,
        is_ae,
        q_row0,
        head_idx,
        col_start,
        col_width,
        n_splits,
        n_rows,
        0,
        0,
        0,
        0,
        0,
        dep[0],
        dep[1],
        pub_id,
    ]


def _norm_aux(
    sub_op: int,
    token_row: int,
    num_tokens: int,
    param0: int = 0,
    param1: int = 0,
    num_splits: int = 0,
    split_rows: int = 0,
    bias_layer: int = 0,
    dep: tuple[int, int] = (-1, 0),
    pub_id: int = -1,
) -> list[int]:
    return [
        OP_NORM_AUX,
        sub_op,
        token_row,
        num_tokens,
        param0,
        param1,
        num_splits,
        split_rows,
        bias_layer,
        0,
        0,
        0,
        0,
        dep[0],
        dep[1],
        pub_id,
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

    def finalize(self, device: torch.device) -> CompiledSchedule:
        queues: list[list[list[int]]] = [[] for _ in range(self.sm_count)]
        for i, words in enumerate(self.work):
            queues[i % self.sm_count].append(words)
        depth = max((len(q) for q in queues), default=1)
        noop = [0] * UNIFIED_INSTRUCTION_WIDTH
        for q in queues:
            while len(q) < depth:
                q.append(noop)
        tensor = torch.tensor(queues, dtype=torch.int32, device=device).unsqueeze(0).contiguous()
        return CompiledSchedule(instructions=tensor, num_barriers=max(1, self.bar_id))


# ── Phase Emitters (SigLIP, Gemma, Action Expert) ───────────────────────────


def _emit_siglip_patch(b: _UnifiedBuilder, views: int, dep: tuple[int, int]) -> tuple[int, int]:
    seq = C.siglip_seq_for(views)
    m_tiles = seq // 128
    n_tiles = 1280 // 128
    cfg = _pack_cfg(TILE_M128_N128, EPI_BIAS_RESID, aux0=0, aux1=BIAS_SIGLIP_PATCH)
    items = [
        _gemm(
            DESC_SIGLIP_PATCH_IN,
            DESC_SIGLIP_PATCH_W,
            m * 128,
            n * 128,
            0,
            768,
            OUT_SIGLIP_VISION_X,
            m * 128,
            n * 128,
            cfg,
            dep=dep,
        )
        for m in range(m_tiles)
        for n in range(n_tiles)
    ]
    return b.emit_phase(items)


def _emit_siglip_layer(
    b: _UnifiedBuilder,
    layer: int,
    views: int,
    dep: tuple[int, int],
    *,
    fuse_prev_fc2_splits: int = 0,
    prev_fc2_layer: int = 0,
    append_fc2_reduce: bool = False,
) -> tuple[int, int]:
    seq = C.siglip_seq_for(views)
    m_tiles = seq // 128
    qkv_bn = 64 if views == 1 else 128
    qkv_mode = TILE_M128_N64 if views == 1 else TILE_M128_N128
    oproj_bn = 64 if views == 1 else 128
    oproj_mode = TILE_M128_N64 if views == 1 else TILE_M128_N128
    oproj_stats_tiles = 20 if views == 1 else 10
    ln_attn_sr = 2 * oproj_stats_tiles  # 40 for views=1, 20 for views=2,3

    # 1. SigLIP Stats (128 CTAs across SMs; fuses previous layer's FC2 Split-K reduce!)
    ln_step = max(1, seq // 128)
    ln_items = [
        _norm_aux(
            SUBOP_SIGLIP_STATS,
            tok,
            min(ln_step, seq - tok),
            param0=ln_attn_sr,
            param1=ln_attn_sr + 1,
            num_splits=fuse_prev_fc2_splits,
            split_rows=seq,
            bias_layer=prev_fc2_layer,
            dep=dep,
        )
        for tok in range(0, seq, ln_step)
    ]
    dep = b.emit_phase(ln_items)

    # 2. SigLIP QKV (LN-fold)
    qkv_cfg = _pack_cfg(qkv_mode, EPI_SIGLIP_LNFOLD, aux0=layer, aux1=1)
    qkv_items = [
        _gemm(
            DESC_SIGLIP_VISION_X,
            DESC_SIGLIP_QKV_W,
            m * 128,
            layer * 3840 + n * qkv_bn,
            0,
            1280,
            OUT_SIGLIP_QKV_BUF,
            m * 128,
            n * qkv_bn,
            qkv_cfg,
            extra0=ln_attn_sr,
            extra1=n * qkv_bn,
            dep=dep,
        )
        for m in range(m_tiles)
        for n in range(3840 // qkv_bn)
    ]
    dep = b.emit_phase(qkv_items)

    # 3. SigLIP Attention (2 WGs = 128 q-rows, 4 KV blocks of 64 per view, direct out)
    attn_items = [
        _attn(
            ATTN_SIGLIP_MHA,
            layer,
            h,
            0,
            v * 256 + qt * 128,
            0,
            4,
            256,
            0,
            0,
            v * 256,
            1,
            dep=dep,
        )
        for v in range(views)
        for qt in range(2)
        for h in range(C.vision_num_heads)
    ]
    dep = b.emit_phase(attn_items)

    # 4. SigLIP OProj (bias + resid + partial LN stats for FC1)
    oproj_items = [
        _gemm(
            DESC_SIGLIP_ATTN_OUT,
            DESC_SIGLIP_OPROJ_W,
            m * 128,
            layer * 1280 + n * oproj_bn,
            0,
            1280,
            OUT_SIGLIP_VISION_X,
            m * 128,
            n * oproj_bn,
            _pack_cfg(
                oproj_mode,
                EPI_BIAS_RESID_SIGLIP_STATS,
                aux0=layer,
                aux1=BIAS_SIGLIP_OPROJ,
                aux2=n,
            ),
            extra0=oproj_stats_tiles,
            dep=dep,
        )
        for m in range(m_tiles)
        for n in range(1280 // oproj_bn)
    ]
    dep = b.emit_phase(oproj_items)

    # 5. SigLIP FC1 (LN-fold + GeLU -> split-major fc1_buf [6*seq, 768])
    fc1_cfg = _pack_cfg(TILE_M128_N128, EPI_SIGLIP_LNFOLD_GELU, aux0=layer, aux1=oproj_stats_tiles)
    fc1_items = [
        _gemm(
            DESC_SIGLIP_VISION_X,
            DESC_SIGLIP_FC1_W,
            m * 128,
            layer * 4608 + n * 128,
            0,
            1280,
            OUT_SIGLIP_FC1_BUF,
            (n // 6) * seq + m * 128,
            (n % 6) * 128,
            fc1_cfg,
            extra0=0,
            extra1=n * 128,
            dep=dep,
        )
        for m in range(m_tiles)
        for n in range(4608 // 128)
    ]
    dep = b.emit_phase(fc1_items)

    # 6. SigLIP FC2 (6 deterministic FP32 splits -> splitk_fp32)
    fc2_cfg = _pack_cfg(TILE_M128_N128, EPI_SPLITK_FP32)
    fc2_items = [
        _gemm(
            DESC_SIGLIP_FC1_BUF,
            DESC_SIGLIP_FC2_W,
            sp * seq + m * 128,
            (layer * 6 + sp) * 1280 + n * 128,
            0,
            768,
            OUT_SPLITK_FP32,
            sp * seq + m * 128,
            n * 128,
            fc2_cfg,
            extra1=1280,
            dep=dep,
        )
        for sp in range(6)
        for m in range(m_tiles)
        for n in range(1280 // 128)
    ]
    dep = b.emit_phase(fc2_items)

    if append_fc2_reduce:
        red_items = [
            _norm_aux(
                SUBOP_SIGLIP_SPLITK_REDUCE,
                tok,
                min(8, seq - tok),
                num_splits=6,
                split_rows=seq,
                bias_layer=layer,
                dep=dep,
            )
            for tok in range(0, seq, 8)
        ]
        dep = b.emit_phase(red_items)

    return dep


def _emit_siglip_tail(
    b: _UnifiedBuilder,
    views: int,
    dep: tuple[int, int],
    *,
    fuse_prev_fc2_splits: int = 0,
    prev_fc2_layer: int = C.vision_layers - 1,
    direct_to_gemma: bool = False,
) -> tuple[int, int]:
    seq = C.siglip_seq_for(views)
    m_tiles = seq // 128
    # FinalNorm (128 CTAs; fuses last layer FC2 split-K reduce when fuse_prev_fc2_splits > 0)
    fn_step = max(1, seq // 128)
    fn_items = [
        _norm_aux(
            SUBOP_SIGLIP_FINAL_NORM,
            tok,
            min(fn_step, seq - tok),
            param0=2 * C.vision_layers,
            num_splits=fuse_prev_fc2_splits,
            split_rows=seq,
            bias_layer=prev_fc2_layer,
            dep=dep,
        )
        for tok in range(0, seq, fn_step)
    ]
    dep = b.emit_phase(fn_items)

    # Projector (writes directly to gemma_enc_x[:seq] in whole-model mode!)
    out_buf = OUT_GEMMA_ENC_X if direct_to_gemma else OUT_SIGLIP_PROJ_OUT
    proj_cfg = _pack_cfg(TILE_M128_N128, EPI_BIAS, aux0=0, aux1=BIAS_SIGLIP_PROJ)
    proj_items = [
        _gemm(
            DESC_SIGLIP_X_NORMED,
            DESC_SIGLIP_PROJ_W,
            m * 128,
            n * 128,
            0,
            1280,
            out_buf,
            m * 128,
            n * 128,
            proj_cfg,
            dep=dep,
        )
        for m in range(m_tiles)
        for n in range(C.encoder_width // 128)
    ]
    return b.emit_phase(proj_items)


def _emit_gemma_layer(
    b: _UnifiedBuilder,
    layer: int,
    seq_len: int,
    kv_stride: int,
    dep: tuple[int, int],
    *,
    prev_was_fused_down: bool = False,
    prev_was_splitk_down: int = 0,
    kv_only: bool = False,
    append_splitk_reduce: bool = False,
) -> tuple[tuple[int, int], bool, int]:
    seq_pad = C.encoder_seq_pad_for(seq_len)
    m_tiles = seq_pad // 128
    down_splits = scheduler.pick_down_splits(seq_len)

    # 1. RMSN_ATTN (skip if previous layer wrote partial RMS stats in single-split Down!)
    if prev_was_fused_down:
        qkv_norm_sel = 2
    else:
        rmsn_step = max(1, (seq_len + 127) // 128)
        rmsn_items = [
            _norm_aux(
                SUBOP_GEMMA_RMSN,
                tok,
                min(rmsn_step, seq_len - tok),
                param0=0,
                num_splits=prev_was_splitk_down,
                split_rows=seq_pad,
                dep=dep,
            )
            for tok in range(0, seq_len, rmsn_step)
        ]
        dep = b.emit_phase(rmsn_items)
        qkv_norm_sel = 0

    # 2. Gemma QKV + RoPE (+ K/V cache write)
    qkv_bn = 64 if m_tiles <= 3 else 128
    qkv_mode = TILE_M128_N64 if m_tiles <= 3 else TILE_M128_N128
    qkv_cfg = _pack_cfg(qkv_mode, EPI_GEMMA_QKV_ROPE, aux0=layer, aux1=qkv_norm_sel)
    qkv_items = [
        _gemm(
            DESC_GEMMA_ENC_X,
            DESC_GEMMA_QKV_W,
            m * 128,
            layer * C.encoder_qkv_out + n * qkv_bn,
            0,
            C.encoder_width,
            OUT_GEMMA_QKV_BUF,
            m * 128,
            n * qkv_bn,
            qkv_cfg,
            dep=dep,
        )
        for m in range(m_tiles)
        for n in range(C.encoder_qkv_out // qkv_bn)
    ]
    dep = b.emit_phase(qkv_items)

    if kv_only:
        return dep, False, 0

    # 3. Gemma Attention Partial + Reduce
    spans = scheduler.kv_spans(seq_len)
    n_splits = len(spans)
    direct = 1 if n_splits == 1 else 0
    attn_items = [
        _attn(
            ATTN_GEMMA_MQA,
            layer,
            h,
            sp,
            qt * 128,
            b0,
            cnt,
            seq_len,
            0,
            0,
            layer * kv_stride,
            direct,
            dep=dep,
        )
        for qt in range(m_tiles)
        for h in range(C.num_heads)
        for sp, (b0, cnt) in enumerate(spans)
    ]
    dep = b.emit_phase(attn_items)

    if not direct:
        red_items = [
            _attn_reduce(
                0,
                qt * 128,
                h,
                half * 128,
                128,
                n_splits,
                128,
                dep=dep,
            )
            for qt in range(m_tiles)
            for h in range(C.num_heads)
            for half in range(2)
        ]
        dep = b.emit_phase(red_items)

    # 4. Gemma OProj (resid + partial RMS stats for FFN into rows 18..33)
    oproj_bm = 64 if m_tiles <= 3 else 128
    oproj_mode = TILE_M64_N128 if oproj_bm == 64 else TILE_M128_N128
    oproj_m_tiles = (seq_len + oproj_bm - 1) // oproj_bm if oproj_bm == 64 else m_tiles
    oproj_items = [
        _gemm(
            DESC_GEMMA_ATTN_OUT,
            DESC_GEMMA_OPROJ_W,
            m * oproj_bm,
            layer * C.encoder_width + n * 128,
            0,
            C.encoder_width,
            OUT_GEMMA_ENC_X,
            m * oproj_bm,
            n * 128,
            _pack_cfg(oproj_mode, EPI_GEMMA_RESID_STATS, aux2=n),
            extra0=18,
            dep=dep,
        )
        for m in range(oproj_m_tiles)
        for n in range(C.encoder_width // 128)
    ]
    dep = b.emit_phase(oproj_items)

    # 5. Gemma FFN Dual-B (BM=128, BN=128, 2 WGs x m64n128k16 share gate_w & up_w)
    ffn_items = [
        _dual(
            DESC_GEMMA_ENC_X,
            DESC_GEMMA_GATE_W,
            DESC_GEMMA_UP_W,
            m * 128,
            layer * C.encoder_mlp_width + n * 128,
            0,
            C.encoder_width,
            OUT_GEMMA_UP_BUF,
            m * 128,
            n * 128,
            dual_mode=0,
            norm_sel=3,
            is_ae=0,
            dep=dep,
        )
        for n in range(C.encoder_mlp_width // 128)
        for m in range(m_tiles)
    ]
    dep = b.emit_phase(ffn_items)

    # 6. Gemma Down (single-split resid+stats OR 2-split deterministic FP32)
    if down_splits <= 1:
        down_items = [
            _gemm(
                DESC_GEMMA_UP_BUF,
                DESC_GEMMA_DOWN_W,
                m * 128,
                layer * C.encoder_width + n * 128,
                0,
                C.encoder_mlp_width,
                OUT_GEMMA_ENC_X,
                m * 128,
                n * 128,
                _pack_cfg(TILE_M128_N128, EPI_GEMMA_RESID_STATS, aux2=n),
                extra0=2,
                dep=dep,
            )
            for m in range(m_tiles)
            for n in range(C.encoder_width // 128)
        ]
        dep = b.emit_phase(down_items)
        return dep, True, 0
    else:
        k_per_split = C.encoder_mlp_width // down_splits
        down_items = [
            _gemm(
                DESC_GEMMA_UP_BUF,
                DESC_GEMMA_DOWN_W,
                m * 128,
                layer * C.encoder_width + n * 128,
                sp * k_per_split,
                (sp + 1) * k_per_split,
                OUT_SPLITK_FP32,
                sp * seq_pad + m * 128,
                n * 128,
                _pack_cfg(TILE_M128_N128, EPI_SPLITK_FP32),
                extra1=C.encoder_width,
                dep=dep,
            )
            for m in range(m_tiles)
            for n in range(C.encoder_width // 128)
            for sp in range(down_splits)
        ]
        dep = b.emit_phase(down_items)
        if append_splitk_reduce:
            red_items = [
                _norm_aux(
                    SUBOP_GEMMA_SPLITK_REDUCE,
                    tok,
                    min(8, seq_len - tok),
                    num_splits=down_splits,
                    split_rows=seq_pad,
                    dep=dep,
                )
                for tok in range(0, seq_len, 8)
            ]
            dep = b.emit_phase(red_items)
            return dep, False, 0
        return dep, False, down_splits


def _emit_ae_layer(
    b: _UnifiedBuilder,
    layer: int,
    layout: dict[str, int],
    kv_stride: int,
    dep: tuple[int, int],
    *,
    fuse_prev_down_splits: int = 0,
    append_down_reduce: bool = False,
    active_rows: int = 64,
) -> tuple[int, int]:
    # 1. AE RMSN_ATTN (active_rows CTAs x 1 token, 256 threads cooperate = 1 float4/thread!)
    rmsn_a = [
        _norm_aux(
            SUBOP_AE_RMSN,
            tok,
            1,
            param0=0,
            num_splits=fuse_prev_down_splits,
            split_rows=64,
            dep=dep,
        )
        for tok in range(active_rows)
    ]
    dep = b.emit_phase(rmsn_a)

    # 2. AE QKV + RoPE (BM=64, BN=32 -> 80 tiles!)
    qkv_cfg = _pack_cfg(TILE_M64_N32, EPI_AE_QKV_ROPE, aux0=layer, aux1=0)
    qkv_items = [
        _gemm(
            DESC_AE_X,
            DESC_AE_QKV_W_32,
            0,
            layer * C.encoder_qkv_out + n * 32,
            0,
            C.decoder_width,
            OUT_AE_QKV_BUF,
            0,
            n * 32,
            qkv_cfg,
            extra0=layout["state_key"],
            dep=dep,
        )
        for n in range(C.encoder_qkv_out // 32)
    ]
    dep = b.emit_phase(qkv_items)

    # 3. AE Attention Partial (2 KV blocks/CTA, 2 Q-heads packed per CTA) + 128-CTA Reduce
    spans = scheduler.ae_attn_spans(layout["prefix_len"], seq=layout["seq"])
    n_splits = len(spans)
    max_r = active_rows if active_rows < 64 else 0
    attn_items = [
        _attn(
            ATTN_AE_MQA,
            layer,
            h_pair * 2,
            si,
            0,
            b0,
            nblk,
            span_end,
            layout["prefix_len"],
            layout["state_key"],
            layer * kv_stride,
            0,
            max_r=max_r,
            dep=dep,
        )
        for si, (b0, nblk, span_end) in enumerate(spans)
        for h_pair in range(C.num_heads // 2)
    ]
    dep = b.emit_phase(attn_items)

    red_items = [
        _attn_reduce(
            1,
            0,
            h,
            col_blk * 16,
            16,
            n_splits,
            active_rows,
            dep=dep,
        )
        for h in range(C.num_heads)
        for col_blk in range(16)
    ]
    dep = b.emit_phase(red_items)

    # 4. AE OProj (4 paired deterministic FP32 splits, BM=64, BN=64 (2 WGs sum sp 2g & 2g+1) -> 64 tiles!)
    oproj_cfg = _pack_cfg(TILE_M64_N64_PAIR, EPI_SPLITK_FP32)
    oproj_items = [
        _gemm(
            DESC_AE_ATTN_OUT,
            DESC_AE_OPROJ_W,
            (2 * sp) * 64,
            (layer * 8 + 2 * sp) * C.decoder_width + n * 64,
            0,
            256,
            OUT_SPLITK_FP32,
            sp * 64,
            n * 64,
            oproj_cfg,
            extra0=max_r,
            extra1=C.decoder_width,
            dep=dep,
        )
        for sp in range(4)
        for n in range(C.decoder_width // 64)
    ]
    dep = b.emit_phase(oproj_items)

    # 5. AE RMSN_FFN (active_rows CTAs x 1 token, 256 threads cooperate = 1 float4/thread!)
    rmsn_f = [
        _norm_aux(
            SUBOP_AE_RMSN,
            tok,
            1,
            param0=1,
            num_splits=4,
            split_rows=64,
            dep=dep,
        )
        for tok in range(active_rows)
    ]
    dep = b.emit_phase(rmsn_f)

    # 6. AE FFN Dual-B (BM=64, BN=32 -> 128 tiles = 97% SMs!)
    ffn_items = [
        _dual(
            DESC_AE_X,
            DESC_AE_GATE_W_32,
            DESC_AE_UP_W_32,
            0,
            layer * C.decoder_mlp_width + n * 32,
            0,
            C.decoder_width,
            OUT_AE_FFN_BUF,
            (n // 8) * 64,
            (n % 8) * 32,
            dual_mode=1,
            norm_sel=1,
            is_ae=1,
            max_r=max_r,
            dep=dep,
        )
        for n in range(C.decoder_mlp_width // 32)
    ]
    dep = b.emit_phase(ffn_items)

    # 7. AE Down (8 paired deterministic FP32 splits, BM=64, BN=64 (2 WGs sum sp 2g & 2g+1) -> 128 tiles!)
    down_cfg = _pack_cfg(TILE_M64_N64_PAIR, EPI_SPLITK_FP32)
    down_items = [
        _gemm(
            DESC_AE_FFN_BUF,
            DESC_AE_DOWN_W,
            (2 * sp) * 64,
            (layer * 16 + 2 * sp) * C.decoder_width + n * 64,
            0,
            256,
            OUT_SPLITK_FP32,
            sp * 64,
            n * 64,
            down_cfg,
            extra0=max_r,
            extra1=C.decoder_width,
            dep=dep,
        )
        for sp in range(8)
        for n in range(C.decoder_width // 64)
    ]
    dep = b.emit_phase(down_items)

    if append_down_reduce:
        red_down = [
            _norm_aux(
                SUBOP_AE_SPLITK_REDUCE,
                tok,
                min(8, 64 - tok),
                num_splits=8,
                split_rows=64,
                dep=dep,
            )
            for tok in range(0, 64, 8)
        ]
        dep = b.emit_phase(red_down)

    return dep


def _emit_ae_flow(
    b: _UnifiedBuilder,
    layout: dict[str, int],
    kv_stride: int,
    dep: tuple[int, int],
    *,
    num_steps: int = C.num_flow_steps,
) -> tuple[int, int]:
    for step in range(num_steps):
        # ActIn (BM=64, BN=32, K=256)
        act_in_cfg = _pack_cfg(TILE_M64_N32, EPI_AE_ACT_IN, aux0=step)
        act_in_items = [
            _gemm(
                DESC_AE_NOISE,
                DESC_AE_ACT_W_IN_32,
                0,
                n * 32,
                0,
                256,
                OUT_AE_ACT_H,
                0,
                n * 32,
                act_in_cfg,
                dep=dep,
            )
            for n in range(C.decoder_width // 32)
        ]
        dep = b.emit_phase(act_in_items)

        # ActMlp (BM=64, BN=32, K=1024 -> FP32 x_acc with state override)
        act_mlp_cfg = _pack_cfg(TILE_M64_N32, EPI_AE_ACT_MLP, aux0=10, aux1=layout["seq"])
        act_mlp_items = [
            _gemm(
                DESC_AE_ACT_H,
                DESC_AE_ACT_W_MLP_32,
                0,
                n * 32,
                0,
                C.decoder_width,
                OUT_AE_X_ACC,
                0,
                n * 32,
                act_mlp_cfg,
                dep=dep,
            )
            for n in range(C.decoder_width // 32)
        ]
        dep = b.emit_phase(act_mlp_items)

        # 18 AE layers (layer 0 has no prior Down splits; layers 1..17 fuse previous 8 splits!)
        active_rows = layout["seq"]
        for layer in range(C.decoder_layers):
            dep = _emit_ae_layer(
                b,
                layer,
                layout,
                kv_stride,
                dep,
                fuse_prev_down_splits=0 if layer == 0 else 8,
                append_down_reduce=False,
                active_rows=active_rows,
            )

        # RmsnOut (active_rows CTAs x 1 token, 256 threads cooperate = 1 float4/thread!)
        rmsn_out = [
            _norm_aux(
                SUBOP_AE_RMSN,
                tok,
                1,
                param0=2,
                num_splits=8,
                split_rows=64,
                dep=dep,
            )
            for tok in range(active_rows)
        ]
        dep = b.emit_phase(rmsn_out)

        # ActOut (BM=64, BN=32, K=1024 -> BF16 add into noise)
        act_out_cfg = _pack_cfg(TILE_M64_N32, EPI_AE_ACT_OUT, aux0=11, aux1=2)
        act_out_items = [
            _gemm(
                DESC_AE_X,
                DESC_AE_ACT_W_OUT_32,
                0,
                0,
                0,
                C.decoder_width,
                OUT_AE_NOISE,
                0,
                0,
                act_out_cfg,
                dep=dep,
            )
        ]
        dep = b.emit_phase(act_out_items)
    return dep


# ── Public Compilation Entrypoints ──────────────────────────────────────────


def compile_whole_model(
    *,
    num_views: int,
    prompt_len: int,
    chunk: int,
    gemma_kv_stride: int = C.gemma_max_seq_pad,
    ae_kv_stride: int = C.gemma_max_seq_pad,
    device: torch.device,
    sm_count: int = C.sm_count,
) -> CompiledSchedule:
    """Compile one instruction table for SigLIP -> Gemma -> 10-step AE."""
    b = _UnifiedBuilder(sm_count=sm_count)
    seq_enc = C.encoder_seq_for(num_views, prompt_len)
    layout = C.ae_kv_layout_for(num_views, chunk, prompt_len)

    # 1. SigLIP: Patch -> 27 layers -> FinalNorm -> Projector (writes directly to gemma_enc_x!)
    dep = _emit_siglip_patch(b, num_views, (-1, 0))
    for layer in range(C.vision_layers):
        dep = _emit_siglip_layer(
            b,
            layer,
            num_views,
            dep,
            fuse_prev_fc2_splits=0 if layer == 0 else 6,
            prev_fc2_layer=max(0, layer - 1),
            append_fc2_reduce=False,
        )
    dep = _emit_siglip_tail(
        b,
        num_views,
        dep,
        fuse_prev_fc2_splits=6,
        prev_fc2_layer=C.vision_layers - 1,
        direct_to_gemma=True,
    )

    # 2. Gemma: 18 layers (layer 17 is kv_only=True; depends directly on SigLIP Projector!)
    prev_fused = False
    prev_splitk = 0
    for layer in range(C.encoder_layers):
        kv_only = layer == C.encoder_layers - 1
        dep, prev_fused, prev_splitk = _emit_gemma_layer(
            b,
            layer,
            seq_enc,
            gemma_kv_stride,
            dep,
            prev_was_fused_down=prev_fused,
            prev_was_splitk_down=prev_splitk,
            kv_only=kv_only,
            append_splitk_reduce=False,
        )

    # 3. Action Expert: 10 flow steps (depends directly on Gemma layer 17 QKV/KV-cache!)
    _emit_ae_flow(b, layout, ae_kv_stride, dep, num_steps=C.num_flow_steps)
    return b.finalize(device)


def compile_standalone_instructions(
    instructions: Sequence[Instruction],
    *,
    num_views: int,
    prompt_len: int,
    chunk: int,
    gemma_kv_stride: int,
    ae_kv_stride: int,
    device: torch.device,
    sm_count: int = C.sm_count,
) -> CompiledSchedule:
    """Compile a standalone op/layer/module instruction list onto the 5-opcode format."""
    if not instructions:
        return _UnifiedBuilder(sm_count).finalize(device)

    types = {type(inst) for inst in instructions}
    b = _UnifiedBuilder(sm_count=sm_count)
    seq_enc = C.encoder_seq_for(num_views, prompt_len)
    layout = C.ae_kv_layout_for(num_views, chunk, prompt_len)

    # SigLIP standalone routes
    if types == {I.SiglipProjector}:
        seq = C.siglip_seq_for(num_views)
        m_tiles = seq // 128
        proj_cfg = _pack_cfg(TILE_M128_N128, EPI_BIAS, aux0=0, aux1=BIAS_SIGLIP_PROJ)
        b.emit_phase([
            _gemm(
                DESC_SIGLIP_X_NORMED,
                DESC_SIGLIP_PROJ_W,
                m * 128,
                n * 128,
                0,
                1280,
                OUT_SIGLIP_PROJ_OUT,
                m * 128,
                n * 128,
                proj_cfg,
            )
            for m in range(m_tiles)
            for n in range(C.encoder_width // 128)
        ])
        return b.finalize(device)

    if I.SiglipQkv in types:
        layers = sorted({inst.layer_idx for inst in instructions if isinstance(inst, I.SiglipQkv)})
        has_head_tail = I.SiglipPatch in types and I.SiglipProjector in types
        dep = _emit_siglip_patch(b, num_views, (-1, 0)) if has_head_tail else (-1, 0)
        for idx, layer in enumerate(layers):
            is_last = idx == len(layers) - 1
            dep = _emit_siglip_layer(
                b,
                layer,
                num_views,
                dep,
                fuse_prev_fc2_splits=0 if idx == 0 else 6,
                prev_fc2_layer=layers[idx - 1] if idx > 0 else 0,
                append_fc2_reduce=(is_last and not has_head_tail),
            )
        if has_head_tail:
            _emit_siglip_tail(
                b,
                num_views,
                dep,
                fuse_prev_fc2_splits=6,
                prev_fc2_layer=layers[-1],
                direct_to_gemma=False,
            )
        return b.finalize(device)

    # Gemma standalone routes
    if types == {I.GemmaRmsnAttn}:
        b.emit_phase([
            _norm_aux(SUBOP_GEMMA_RMSN, tok, min(8, seq_enc - tok), param0=0)
            for tok in range(0, seq_enc, 8)
        ])
        return b.finalize(device)

    if I.GemmaQkvRope in types:
        layers = sorted({inst.layer_idx for inst in instructions if isinstance(inst, I.GemmaQkvRope)})
        has_last_down = any(
            isinstance(inst, (I.GemmaDown, I.GemmaDownSplitK)) and inst.layer_idx == layers[-1]
            for inst in instructions
        )
        dep = (-1, 0)
        prev_fused = False
        prev_splitk = 0
        for idx, layer in enumerate(layers):
            is_last = idx == len(layers) - 1
            kv_only = is_last and not has_last_down
            dep, prev_fused, prev_splitk = _emit_gemma_layer(
                b,
                layer,
                seq_enc,
                gemma_kv_stride,
                dep,
                prev_was_fused_down=prev_fused,
                prev_was_splitk_down=prev_splitk,
                kv_only=kv_only,
                append_splitk_reduce=is_last,
            )
        return b.finalize(device)

    # AE standalone routes
    if types == {I.AeActIn}:
        bias_row = int(instructions[0].bias_row)  # type: ignore[attr-defined]
        cfg = _pack_cfg(TILE_M64_N32, EPI_AE_ACT_IN, aux0=bias_row)
        b.emit_phase([
            _gemm(
                DESC_AE_NOISE,
                DESC_AE_ACT_W_IN_32,
                0,
                n * 32,
                0,
                256,
                OUT_AE_ACT_H,
                0,
                n * 32,
                cfg,
            )
            for n in range(C.decoder_width // 32)
        ])
        return b.finalize(device)

    if I.AeActIn in types and I.AeActOut in types:
        num_steps = sum(1 for inst in instructions if isinstance(inst, I.AeActOut))
        _emit_ae_flow(b, layout, ae_kv_stride, (-1, 0), num_steps=num_steps)
        return b.finalize(device)

    if I.AeQkvRope in types:
        layers = sorted({inst.layer_idx for inst in instructions if isinstance(inst, I.AeQkvRope)})
        dep = (-1, 0)
        for idx, layer in enumerate(layers):
            is_last = idx == len(layers) - 1
            dep = _emit_ae_layer(
                b,
                layer,
                layout,
                ae_kv_stride,
                dep,
                fuse_prev_down_splits=0 if idx == 0 else 8,
                append_down_reduce=is_last,
            )
        return b.finalize(device)

    raise ValueError(f"unsupported standalone instruction set: {sorted(t.__name__ for t in types)}")


__all__ = [
    "CompiledSchedule",
    "UNIFIED_INSTRUCTION_WIDTH",
    "compile_standalone_instructions",
    "compile_whole_model",
]
