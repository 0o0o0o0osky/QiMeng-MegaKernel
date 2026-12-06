"""Scheduler for Qwen3 0.6B H100 decode."""
from dataclasses import dataclass, fields
from functools import lru_cache

import torch

from qimeng_megakernel.models.instruction import Instruction

from ..globs import Globals
from ..model_config import MAX_PARTIALS, Qwen3Config, select_num_partials
from .instruction_defs import (
    RMS_QKVProj_GEMV,
    DecodeAttentionSplitKV,
    DecodeAttentionReduction,
    OProj_GEMV_Residual,
    RMS_UpGateProj_GEMV_SiLU,
    DownProj_GEMV_Residual,
    RMS_LMHead_GEMV,
    OPROJ_BLOCK_SIZE,
    RMS_QKV_BLOCK_SIZE,
    TILE_N_GRANULARITY,
    DOWNPROJ_BLOCK_SIZE,
)

INTS_PER_INSTRUCTION = 32
MAX_TILE_BLOCKS_PER_INSTRUCTION = INTS_PER_INSTRUCTION - 6
MAX_REDUCTION_LIST = INTS_PER_INSTRUCTION - 7


@dataclass
class NoOp(Instruction):
    @classmethod
    def opcode(cls) -> int:
        return 0

    @classmethod
    def prev_opcode(cls) -> tuple[int, ...]:
        return ()


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _get_device(globs: Globals) -> torch.device:
    if isinstance(globs.hidden_states, torch.Tensor):
        return globs.hidden_states.device
    for field in fields(globs):
        value = getattr(globs, field.name)
        if isinstance(value, torch.Tensor):
            return value.device
    return torch.device("cpu")


H100_SM_COUNT = 132


def _get_sm_count(device: torch.device) -> int:
    if device.type != "cuda":
        return 1
    sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    if sm_count < H100_SM_COUNT:
        raise ValueError(
            f"This schedule targets H100 ({H100_SM_COUNT} SMs). "
            f"Device has {sm_count} SMs, which is fewer than required."
        )
    return min(sm_count, H100_SM_COUNT)


def pick_num_partials(sm_count: int, kv_len: int | None = None) -> int:
    cap = min(MAX_PARTIALS, max(1, sm_count // Qwen3Config.num_key_value_heads))
    return cap if kv_len is None or kv_len <= 0 else min(cap, select_num_partials(kv_len))


def _serialize_and_pad(instruction: Instruction) -> list[int]:
    serialized = instruction.serialize()
    num_padding = INTS_PER_INSTRUCTION - len(serialized)
    assert num_padding >= 0
    return serialized + [0] * num_padding


def tensorize_instructions(
    globs: Globals, instruction_queues: list[list[Instruction]]
) -> torch.Tensor:
    globs.instructions = _tensorize_queues(instruction_queues, _get_device(globs))
    return globs.instructions


def _tensorize_queues(
    instruction_queues: list[list[Instruction]], device: torch.device
) -> torch.Tensor:
    num_sms = len(instruction_queues)
    max_queue_len = max((len(queue) for queue in instruction_queues), default=0)
    noop = _serialize_and_pad(NoOp())
    flattened: list[list[int]] = []
    for queue in instruction_queues:
        flattened.extend(_serialize_and_pad(instruction) for instruction in queue)
        flattened.extend(noop for _ in range(max_queue_len - len(queue)))

    return torch.tensor(flattened, dtype=torch.int32, device=device).view(
        num_sms, -1, INTS_PER_INSTRUCTION
    )


def _chunk_list(items: list[int], chunk_size: int) -> list[list[int]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def _split_n_tiles(num_n_tiles: int, sm_count: int) -> list[tuple[int, int]]:
    if num_n_tiles <= 0:
        return []
    groups = min(num_n_tiles, sm_count)
    base = num_n_tiles // groups
    remainder = num_n_tiles % groups
    ranges: list[tuple[int, int]] = []
    start = 0
    for i in range(groups):
        size = base + (1 if i < remainder else 0)
        end = start + size
        if size > 0:
            ranges.append((start, end))
        start = end
    return ranges


def _round_robin_assign_to_sms(
    instructions: list[Instruction], sm_count: int
) -> list[list[Instruction]]:
    sm_queues = [[] for _ in range(sm_count)]
    for i, instruction in enumerate(instructions):
        sm_queues[i % sm_count].append(instruction)
    return sm_queues


def schedule_qkvproj_gemv(layer_idx: int, sm_count: int) -> list[Instruction]:
    """Partition the full QKV output in native 16-element output blocks."""
    instructions: list[Instruction] = []
    num_output_blocks = _ceil_div(
        Qwen3Config.qkv_out_dim,
        RMS_QKV_BLOCK_SIZE,
    )
    for n_start, n_end in _split_n_tiles(num_output_blocks, sm_count):
        instructions.append(
            RMS_QKVProj_GEMV(
                layer_idx=layer_idx,
                tile_M_idx=0,
                tile_N_start_idx=n_start,
                tile_N_end_idx=n_end,
            )
        )
    return instructions


def schedule_attention_split_kv(
    layer_idx: int, num_partials: int
) -> list[Instruction]:
    """One instruction handles both Q heads belonging to a KV head."""
    instructions: list[Instruction] = []
    gqa_ratio = (
        Qwen3Config.num_attention_heads // Qwen3Config.num_key_value_heads
    )
    for kv_head_idx in range(Qwen3Config.num_key_value_heads):
        for partial_idx in range(num_partials):
            instructions.append(
                DecodeAttentionSplitKV(
                    layer_idx=layer_idx,
                    attention_head_idx=kv_head_idx * gqa_ratio,
                    num_partials=num_partials,
                    partial_idx=partial_idx,
                )
            )
    return instructions


def schedule_attention_reduction(
    layer_idx: int,
    num_partials: int,
) -> list[Instruction]:
    """One reduction consumes the active partials of both Q heads in a KV group."""
    heads = Qwen3Config.num_attention_heads // Qwen3Config.num_key_value_heads
    return [
        DecodeAttentionReduction(layer_idx, head, num_partials, list(range(num_partials)))
        for head in range(0, Qwen3Config.num_attention_heads, heads)
    ]


def schedule_oproj_gemv(layer_idx: int, sm_count: int) -> list[Instruction]:
    instructions: list[Instruction] = []
    num_n_tiles = _ceil_div(Qwen3Config.hidden_size, OPROJ_BLOCK_SIZE)
    for n_start, n_end in _split_n_tiles(num_n_tiles, sm_count):
        instructions.append(
            OProj_GEMV_Residual(
                layer_idx=layer_idx,
                tile_M_idx=0,
                tile_N_start_idx=n_start,
                tile_N_end_idx=n_end,
                reduction_block_idx=0,
            )
        )
    return instructions


def schedule_upgate(layer_idx: int, sm_count: int) -> list[Instruction]:
    """Assign a strided list of 16-row UpGate tiles to each participating SM."""
    instructions: list[Instruction] = []
    num_n_tiles = _ceil_div(Qwen3Config.intermediate_size, TILE_N_GRANULARITY)
    groups = min(num_n_tiles, sm_count)
    for sm in range(groups):
        tile_block_idxs = list(range(sm, num_n_tiles, groups))
        for chunk in _chunk_list(tile_block_idxs, MAX_TILE_BLOCKS_PER_INSTRUCTION):
            instructions.append(
                RMS_UpGateProj_GEMV_SiLU(
                    layer_idx=layer_idx,
                    tile_M_idx=0,
                    tile_N_block_idxs=chunk,
                )
            )
    return instructions


def schedule_downproj(layer_idx: int, sm_count: int) -> list[Instruction]:
    """Partition output rows. Each tile consumes the full intermediate vector."""
    tiles = _ceil_div(Qwen3Config.hidden_size, DOWNPROJ_BLOCK_SIZE)
    return [
        DownProj_GEMV_Residual(layer_idx, 0, begin, end, split_K_idx=0)
        for begin, end in _split_n_tiles(tiles, sm_count)
    ]


def schedule_lmhead_gemv(sm_count: int) -> list[Instruction]:
    instructions: list[Instruction] = []
    num_logit_tiles = _ceil_div(Qwen3Config.vocab_size, TILE_N_GRANULARITY)
    for n_start, n_end in _split_n_tiles(num_logit_tiles, sm_count):
        instructions.append(
            RMS_LMHead_GEMV(
                start_output_block_idx=n_start,
                end_output_block_idx=n_end,
            )
        )
    return instructions


def _build_instruction_list(
    sm_count: int, layers: int, num_partials: int
) -> list[Instruction]:
    instructions: list[Instruction] = []
    for layer_idx in range(layers):
        instructions.extend(schedule_qkvproj_gemv(layer_idx, sm_count))
        instructions.extend(schedule_attention_split_kv(layer_idx, num_partials))
        instructions.extend(schedule_attention_reduction(layer_idx, num_partials))
        instructions.extend(schedule_oproj_gemv(layer_idx, sm_count))
        instructions.extend(schedule_upgate(layer_idx, sm_count))
        instructions.extend(schedule_downproj(layer_idx, sm_count))
    if layers == Qwen3Config.num_hidden_layers:
        instructions.extend(schedule_lmhead_gemv(sm_count))
    return instructions


def build_instruction_list(
    globs: Globals, num_layers: int | None = None
) -> list[Instruction]:
    """Build a flat instruction stream in dependency order for PyVM execution."""
    sm_count = _get_sm_count(_get_device(globs))
    layers = num_layers if num_layers is not None else Qwen3Config.num_hidden_layers
    return _build_instruction_list(sm_count, layers, pick_num_partials(sm_count))


def build_instruction_queues(
    globs: Globals, num_layers: int | None = None
) -> list[list[Instruction]]:
    """Construct editable per-SM instruction queues."""
    device = _get_device(globs)
    sm_count = _get_sm_count(device)
    layers = Qwen3Config.num_hidden_layers if num_layers is None else num_layers
    instructions = _build_instruction_list(sm_count, layers, pick_num_partials(sm_count))
    return _round_robin_assign_to_sms(instructions, sm_count)


@lru_cache(maxsize=None)
def _static_instructions(device: torch.device, sm_count: int) -> torch.Tensor:
    instructions = _build_instruction_list(
        sm_count, Qwen3Config.num_hidden_layers, pick_num_partials(sm_count)
    )
    queues = _round_robin_assign_to_sms(instructions, sm_count)
    return _tensorize_queues(queues, device)


def static_instructions(device: torch.device) -> torch.Tensor:
    """Return the shared static program for a device, ready on every stream."""
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return _static_instructions(device, _get_sm_count(device))


def build(globs: Globals, num_layers: int | None = None) -> torch.Tensor:
    """Bind the read-only process-wide table. Explicit slices own their tensors."""
    if num_layers is not None and num_layers != Qwen3Config.num_hidden_layers:
        return tensorize_instructions(globs, build_instruction_queues(globs, num_layers))
    globs.instructions = static_instructions(_get_device(globs))
    return globs.instructions
