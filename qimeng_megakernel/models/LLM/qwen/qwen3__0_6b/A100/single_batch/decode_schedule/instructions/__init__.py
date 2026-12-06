"""Qwen3-0.6B A100 decode_schedule instructions."""
from .instruction_defs import (
    BARRIER_ROW,
    RMS_QKVProj_GEMV,
    DecodeAttentionSplitKV,
    DecodeAttentionReduction,
    OProj_GEMV_Residual,
    RMS_UpGateProj_GEMV_SiLU,
    DownProj_GEMV_Residual,
    RMS_LMHead_GEMV,
    RMS_QKV_BLOCK_SIZE,
    OPROJ_BLOCK_SIZE,
    TILE_N_GRANULARITY,
    DOWNPROJ_BLOCK_SIZE,
    SPLIT_K_GRANULARITY,
    NUM_DOWNPROJ_SPLIT_K,
    ATTENTION_PREPARE_PRODUCER_PARTIAL,
    ATTENTION_REDUCTION_WORKSPACE_CAPACITY,
    UPGATE_BLOCKS_PER_SIGNAL_BUCKET,
)
from . import scheduler
from . import instruction_defs
from . import python_vm

__all__ = [
    "BARRIER_ROW",
    "RMS_QKVProj_GEMV",
    "DecodeAttentionSplitKV",
    "DecodeAttentionReduction",
    "OProj_GEMV_Residual",
    "RMS_UpGateProj_GEMV_SiLU",
    "DownProj_GEMV_Residual",
    "RMS_LMHead_GEMV",
    "RMS_QKV_BLOCK_SIZE",
    "OPROJ_BLOCK_SIZE",
    "TILE_N_GRANULARITY",
    "DOWNPROJ_BLOCK_SIZE",
    "SPLIT_K_GRANULARITY",
    "NUM_DOWNPROJ_SPLIT_K",
    "ATTENTION_PREPARE_PRODUCER_PARTIAL",
    "ATTENTION_REDUCTION_WORKSPACE_CAPACITY",
    "UPGATE_BLOCKS_PER_SIGNAL_BUCKET",
    "scheduler",
    "instruction_defs",
    "python_vm",
]
