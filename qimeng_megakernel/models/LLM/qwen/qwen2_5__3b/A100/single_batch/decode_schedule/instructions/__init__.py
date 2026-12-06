"""Qwen2.5 3B A100 decode_schedule instructions (full decode)."""
from .instruction_defs import (
    BARRIER_ROW,
    RMS_QKVProj_GEMV_RoPE,
    DecodeAttentionSplitKV,
    DecodeAttentionReduction,
    OProj_GEMV_Residual,
    RMS_UpGateProj_GEMV_SiLU,
    DownProj_GEMV_Residual,
    RMS_LMHead_GEMV,
    TILE_N_GRANULARITY,
    EXPECTED_DOWNPROJ_ARRIVALS,
    DOWNPROJ_BARRIER_COUNT,
    ATTENTION_REDUCTION_WORKSPACE_CAPACITY,
    UPGATE_BLOCKS_PER_SIGNAL_BUCKET,
    SPLIT_K_GRANULARITY,
    NUM_DOWNPROJ_SPLIT_K,
)
from . import scheduler
from . import instruction_defs
from . import python_vm

__all__ = [
    "BARRIER_ROW",
    "RMS_QKVProj_GEMV_RoPE",
    "DecodeAttentionSplitKV",
    "DecodeAttentionReduction",
    "OProj_GEMV_Residual",
    "RMS_UpGateProj_GEMV_SiLU",
    "DownProj_GEMV_Residual",
    "RMS_LMHead_GEMV",
    "TILE_N_GRANULARITY",
    "EXPECTED_DOWNPROJ_ARRIVALS",
    "DOWNPROJ_BARRIER_COUNT",
    "ATTENTION_REDUCTION_WORKSPACE_CAPACITY",
    "UPGATE_BLOCKS_PER_SIGNAL_BUCKET",
    "SPLIT_K_GRANULARITY",
    "NUM_DOWNPROJ_SPLIT_K",
    "scheduler",
    "instruction_defs",
    "python_vm",
]
