"""Instruction definitions for Qwen2.5 3B A100 single-batch decode."""
from qimeng_megakernel.models.instruction import Instruction
from dataclasses import dataclass

from ..model_config import MAX_PARTIALS, Qwen2Config

# Granularity constants shared by instruction_defs and scheduler arithmetic.
TILE_M_GRANULARITY = 1
TILE_N_GRANULARITY = 16
# UpGate publishes five 2048-wide buckets and one 768-wide tail.
UPGATE_BUCKET_WIDTH = 2048
UPGATE_BLOCKS_PER_SIGNAL_BUCKET = tuple(
    min(UPGATE_BUCKET_WIDTH, Qwen2Config.intermediate_size - start) // TILE_N_GRANULARITY
    for start in range(0, Qwen2Config.intermediate_size, UPGATE_BUCKET_WIDTH)
)
EXPECTED_DOWNPROJ_ARRIVALS = Qwen2Config.hidden_size // TILE_N_GRANULARITY

# Compatibility aliases imported by prefill and preprocess.
DOWNPROJ_BARRIER_COUNT = EXPECTED_DOWNPROJ_ARRIVALS
ATTENTION_REDUCTION_WORKSPACE_CAPACITY = MAX_PARTIALS
NUM_DOWNPROJ_SPLIT_K = 1
SPLIT_K_GRANULARITY = Qwen2Config.intermediate_size

# Opcode-to-barrier-row mapping matching decode_kernel/instruction_list.cuh::BARRIER_ROW. Only the
# seven opcodes in this instruction layout may be mapped; keeping the bounds here
# prevents an invalid opcode from silently indexing an unrelated barrier row.
FIRST_OPCODE = 1
LAST_OPCODE = 7


def BARRIER_ROW(opcode: int) -> int:
    if type(opcode) is not int:
        raise TypeError(f"opcode must be int, got {type(opcode).__name__}")
    if not FIRST_OPCODE <= opcode <= LAST_OPCODE:
        raise ValueError(
            f"opcode {opcode} is outside the opcode range "
            f"[{FIRST_OPCODE}, {LAST_OPCODE}]"
        )
    return opcode - FIRST_OPCODE


@dataclass
class RMS_QKVProj_GEMV_RoPE(Instruction):
    """
    rmsnorm + qkv projection gemv + rope on q and k + append k and v to kv cache.
    Qwen: qkv_bias is applied before RoPE (in python_vm).
    """
    layer_idx: int
    tile_M_idx: int
    tile_N_start_idx: int
    tile_N_end_idx: int
    tile_M_granularity: int = TILE_M_GRANULARITY
    tile_N_granularity: int = TILE_N_GRANULARITY

    @classmethod
    def opcode(cls) -> int:
        return 1

    @classmethod
    def prev_opcode(cls) -> tuple[int, ...]:
        return (DownProj_GEMV_Residual.opcode(),)


@dataclass
class DecodeAttentionSplitKV(Instruction):
    """
    Process one KV slice for all query heads mapped to a KV head.
    """
    layer_idx: int
    kv_head_idx: int
    num_partials: int
    partial_idx: int

    @classmethod
    def opcode(cls) -> int:
        return 2

    @classmethod
    def prev_opcode(cls) -> tuple[int, ...]:
        return (RMS_QKVProj_GEMV_RoPE.opcode(),)


@dataclass
class DecodeAttentionReduction(Instruction):
    layer_idx: int
    head_start_idx: int
    num_partials: int
    reduction_list: list[int]
    is_terminal: bool = True
    output_partial_idx: int = 0

    @classmethod
    def opcode(cls) -> int:
        return 3

    @classmethod
    def prev_opcode(cls) -> tuple[int, ...]:
        return (DecodeAttentionSplitKV.opcode(),)


@dataclass
class OProj_GEMV_Residual(Instruction):
    """
    o proj gemv residual
    """
    layer_idx: int
    tile_M_idx: int
    tile_N_start_idx: int
    tile_N_end_idx: int
    reduction_block_idx: int
    tile_M_granularity: int = TILE_M_GRANULARITY
    tile_N_granularity: int = TILE_N_GRANULARITY

    @classmethod
    def opcode(cls) -> int:
        return 4

    @classmethod
    def prev_opcode(cls) -> tuple[int, ...]:
        return (DecodeAttentionReduction.opcode(),)


@dataclass
class RMS_UpGateProj_GEMV_SiLU(Instruction):
    """
    rmsnorm + up gate proj gemv + silu
    """
    layer_idx: int
    tile_M_idx: int
    tile_N_block_idxs: list[int]
    tile_M_granularity: int = TILE_M_GRANULARITY
    tile_N_granularity: int = TILE_N_GRANULARITY

    @classmethod
    def opcode(cls) -> int:
        return 5

    @classmethod
    def prev_opcode(cls) -> tuple[int, ...]:
        return (OProj_GEMV_Residual.opcode(),)


@dataclass
class DownProj_GEMV_Residual(Instruction):
    """One output tile across the full intermediate dimension."""

    layer_idx: int
    tile_N_idx: int

    @classmethod
    def opcode(cls) -> int:
        return 6

    @classmethod
    def prev_opcode(cls) -> tuple[int, ...]:
        return (RMS_UpGateProj_GEMV_SiLU.opcode(),)


@dataclass
class RMS_LMHead_GEMV(Instruction):
    start_output_block_idx: int
    end_output_block_idx: int
    tile_M_granularity: int = TILE_M_GRANULARITY
    tile_N_granularity: int = TILE_N_GRANULARITY

    @classmethod
    def opcode(cls) -> int:
        return 7

    @classmethod
    def prev_opcode(cls) -> tuple[int, ...]:
        return (DownProj_GEMV_Residual.opcode(),)
