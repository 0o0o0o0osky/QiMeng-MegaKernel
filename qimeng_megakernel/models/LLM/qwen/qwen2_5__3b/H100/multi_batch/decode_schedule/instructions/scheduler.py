"""Hopper multi-batch PyVM instructions and packed M16 decode queues."""

from __future__ import annotations

from dataclasses import dataclass, fields
from functools import lru_cache

import torch

from qimeng_megakernel.models.instruction import Instruction
from qimeng_megakernel.models.LLM.decode_state import decode_pos_id, row_active

from ..globs import MAX_BATCH_SIZE, Globals
from ..model_config import Qwen2Config
from .instruction_defs import (
    DOWNPROJ_TILE_N,
    LMHEAD_TILE_N,
    OPROJ_TILE_N,
    QKV_TILE_N,
    UPGATE_TILE_N,
    DecodeAttentionReduction,
    DecodeAttentionSplitKV,
    DownProj_GEMM_Residual,
    OProj_GEMM_Residual,
    RMS_LMHead_GEMM,
    RMS_QKVProj_GEMM_RoPE,
    RMS_UpGateProj_GEMM_SiLU,
)

INTS_PER_INSTRUCTION = 32
ATTN_REDUCTION_SIZE = 4
MAX_TILE_BLOCKS_PER_INSTRUCTION = INTS_PER_INSTRUCTION - 6
MAX_REDUCTION_LIST = INTS_PER_INSTRUCTION - 5

H100_SM_COUNT = 132


@dataclass
class NoOp(Instruction):
    @classmethod
    def opcode(cls) -> int:
        return 0

    @classmethod
    def prev_opcode(cls) -> tuple[int, ...]:
        return ()


@dataclass
class _RangeInstruction(Instruction):
    """Internal CUDA range record; public/Python-VM instructions stay intact."""

    operation: int
    layer: int
    begin: int
    end: int
    stride: int
    dep_layer: int
    dep_row: int
    dep_expected: int
    dep_slot: int
    publish_row: int
    publish_slot: int
    scheduled_parts: int

    def opcode(self) -> int:
        return self.operation

    @classmethod
    def prev_opcode(cls) -> tuple[int, ...]:
        return ()

    def serialize(self) -> list[int]:
        return [
            self.operation,
            self.layer,
            self.begin,
            self.end,
            self.stride,
            self.dep_layer,
            self.dep_row,
            self.dep_expected,
            self.dep_slot,
            self.publish_row,
            self.publish_slot,
            self.scheduled_parts,
        ]


OPCODE_QKV = 1
OPCODE_ATTENTION = 2
OPCODE_OPROJ = 4
OPCODE_UPGATE = 5
OPCODE_DOWN = 6
OPCODE_LMHEAD = 7


BARRIER_ROWS = 10
BARRIER_SLOTS = 48
BAR_NONE = -1
BAR_QKV = 0
BAR_ATTENTION = 1
BAR_OPROJ = 2
BAR_UPGATE = 3
BAR_LAYER_READY = 5
BAR_ATTN_SPLIT = 6
BAR_RMS_ATTN = 7
BAR_RMS_MLP = 8
BAR_RMS_LMHEAD = 9


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _get_device(globs: Globals) -> torch.device:
    for field in fields(globs):
        value = getattr(globs, field.name)
        if isinstance(value, torch.Tensor):
            return value.device
    return torch.device("cpu")


def _get_sm_count(device: torch.device) -> int:
    if device.type != "cuda":
        return 1
    try:
        sm_count = torch.cuda.get_device_properties(device).multi_processor_count
    except Exception:
        return 1
    if sm_count < H100_SM_COUNT:
        raise ValueError(
            f"This multi_batch schedule targets H100 ({H100_SM_COUNT} SMs). "
            f"Device has {sm_count} SMs."
        )
    return min(sm_count, H100_SM_COUNT)


def _serialize_and_pad(instruction: Instruction) -> list[int]:
    serialized = instruction.serialize()
    num_padding = INTS_PER_INSTRUCTION - len(serialized)
    assert num_padding >= 0
    return serialized + [0] * num_padding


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


def tensorize_instructions(
    globs: Globals, instruction_queues: list[list[Instruction]]
) -> torch.Tensor:
    serialized = _tensorize_queues(instruction_queues, _get_device(globs))
    globs.instructions = serialized
    return serialized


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


def _chunk_list(items: list[int], chunk_size: int) -> list[list[int]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    return [items[i : i + chunk_size] for i in range(0, len(items), chunk_size)]


def _round_robin_assign_to_sms(
    instructions: list[Instruction], sm_count: int
) -> list[list[Instruction]]:
    sm_queues = [[] for _ in range(sm_count)]
    for i, instruction in enumerate(instructions):
        sm_queues[i % sm_count].append(instruction)
    return sm_queues


def _assert_batch(batch_size: int) -> None:
    if batch_size < 2 or batch_size > MAX_BATCH_SIZE:
        raise ValueError(
            f"H100 multi_batch expects 2 <= batch_size <= {MAX_BATCH_SIZE}, got {batch_size}"
        )


def schedule_qkvproj_gemm(
    layer_idx: int, batch_size: int, sm_count: int
) -> list[Instruction]:
    _assert_batch(batch_size)
    instructions: list[Instruction] = []
    num_output_blocks = _ceil_div(Qwen2Config.qkv_out_dim, QKV_TILE_N)
    for n_start, n_end in _split_n_tiles(num_output_blocks, sm_count):
        instructions.append(
            RMS_QKVProj_GEMM_RoPE(
                layer_idx=layer_idx,
                batch_size=batch_size,
                tile_M_idx=0,
                tile_N_start_idx=n_start,
                tile_N_end_idx=n_end,
            )
        )
    return instructions


def schedule_attention_split_kv(
    layer_idx: int, batch_size: int, num_partials: int, globs: Globals
) -> list[Instruction]:
    _assert_batch(batch_size)
    instructions: list[Instruction] = []
    kv_bs = Qwen2Config.attn_kv_block_size
    for batch_idx in range(batch_size):
        row_on = row_active(globs, batch_idx)
        seq_len = (
            int(globs.kv_lengths[batch_idx].item())
            if globs.kv_lengths is not None
            else decode_pos_id(globs, batch_idx) + 1
        )
        total_blocks = max(1, _ceil_div(seq_len, kv_bs)) if row_on else 0
        blocks_per_partial = (
            max(1, _ceil_div(total_blocks, num_partials)) if row_on else 1
        )

        for kv_head_idx in range(Qwen2Config.num_key_value_heads):
            for partial_idx in range(num_partials):
                start_block = partial_idx * blocks_per_partial
                end_block = min(start_block + blocks_per_partial, total_blocks)
                start_token = start_block * kv_bs
                end_token = min(end_block * kv_bs, seq_len)
                has_work = row_on and start_token < end_token and end_token > 0
                instructions.append(
                    DecodeAttentionSplitKV(
                        layer_idx=layer_idx,
                        batch_idx=batch_idx,
                        kv_head_idx=kv_head_idx,
                        num_partials=num_partials,
                        partial_idx=partial_idx,
                        seq_len=seq_len,
                        is_active=1 if has_work else 0,
                    )
                )
    return instructions


def schedule_attention_reduction(
    layer_idx: int, batch_size: int, num_partials: int, globs: Globals
) -> list[Instruction]:
    _assert_batch(batch_size)
    instructions: list[Instruction] = []
    for batch_idx in range(batch_size):
        row_on = row_active(globs, batch_idx)
        for head_start_idx in range(
            0, Qwen2Config.num_attention_heads, ATTN_REDUCTION_SIZE
        ):
            instructions.append(
                DecodeAttentionReduction(
                    layer_idx=layer_idx,
                    batch_idx=batch_idx,
                    head_start_idx=head_start_idx,
                    num_partials=num_partials,
                    reduction_list=list(range(num_partials)),
                    valid_partials=num_partials,
                    is_active=1 if row_on else 0,
                )
            )
    return instructions


def schedule_oproj_gemm(
    layer_idx: int, batch_size: int, sm_count: int
) -> list[Instruction]:
    _assert_batch(batch_size)
    instructions: list[Instruction] = []
    num_n_tiles = _ceil_div(Qwen2Config.hidden_size, OPROJ_TILE_N)
    for n_start, n_end in _split_n_tiles(num_n_tiles, sm_count):
        instructions.append(
            OProj_GEMM_Residual(
                layer_idx=layer_idx,
                batch_size=batch_size,
                tile_M_idx=0,
                tile_N_start_idx=n_start,
                tile_N_end_idx=n_end,
                reduction_block_idx=0,
            )
        )
    return instructions


def schedule_upgate(
    layer_idx: int, batch_size: int, sm_count: int
) -> list[Instruction]:
    _assert_batch(batch_size)
    instructions: list[Instruction] = []
    num_n_tiles = _ceil_div(Qwen2Config.intermediate_size, UPGATE_TILE_N)
    for n_start, n_end in _split_n_tiles(num_n_tiles, sm_count):
        tile_block_idxs = list(range(n_start, n_end))
        for chunk in _chunk_list(tile_block_idxs, MAX_TILE_BLOCKS_PER_INSTRUCTION):
            instructions.append(
                RMS_UpGateProj_GEMM_SiLU(
                    layer_idx=layer_idx,
                    batch_size=batch_size,
                    tile_M_idx=0,
                    tile_N_block_idxs=chunk,
                )
            )
    return instructions


def schedule_downproj(
    layer_idx: int, batch_size: int, sm_count: int
) -> list[Instruction]:
    """Same N-tile split as OProj; full K per instruction (no split-K)."""
    _assert_batch(batch_size)
    instructions: list[Instruction] = []
    num_n_tiles = _ceil_div(Qwen2Config.hidden_size, DOWNPROJ_TILE_N)
    for n_start, n_end in _split_n_tiles(num_n_tiles, sm_count):
        instructions.append(
            DownProj_GEMM_Residual(
                layer_idx=layer_idx,
                batch_size=batch_size,
                tile_M_idx=0,
                tile_N_start_idx=n_start,
                tile_N_end_idx=n_end,
            )
        )
    return instructions


def schedule_lmhead_gemm(batch_size: int, sm_count: int) -> list[Instruction]:
    _assert_batch(batch_size)
    instructions: list[Instruction] = []
    num_logit_tiles = _ceil_div(Qwen2Config.vocab_size, LMHEAD_TILE_N)
    del sm_count
    for n_start in range(num_logit_tiles):
        n_end = n_start + 1
        instructions.append(
            RMS_LMHead_GEMM(
                batch_size=batch_size,
                start_output_block_idx=n_start,
                end_output_block_idx=n_end,
            )
        )
    return instructions


def _max_kv_blocks_over_active_rows(globs: Globals, batch_size: int) -> int:
    kv_bs = Qwen2Config.attn_kv_block_size
    mx = 1
    for b in range(batch_size):
        if not row_active(globs, b):
            continue
        seq_len = (
            int(globs.kv_lengths[b].item())
            if globs.kv_lengths is not None
            else decode_pos_id(globs, b) + 1
        )
        mx = max(mx, _ceil_div(seq_len, kv_bs))
    return mx


def _num_partials_for_globs(globs: Globals, batch_size: int, sm_count: int) -> int:
    active_b = sum(1 for b in range(batch_size) if row_active(globs, b))
    if active_b <= 0:
        return 1

    kvh = Qwen2Config.num_key_value_heads
    max_blocks = _max_kv_blocks_over_active_rows(globs, batch_size)
    max_blocks = max(1, max_blocks)

    # Fit a wave of attention work in the available SMs.
    num_partials = max(1, sm_count // (active_b * kvh))

    return min(MAX_REDUCTION_LIST, max(1, min(num_partials, max_blocks)))


def _batch_size_from_globs(globs: Globals) -> int:
    hs = globs.hidden_states
    if hs is None:
        raise ValueError("globs.hidden_states is None")
    if hs.ndim == 1:
        return 1
    return int(hs.shape[0])


def build_instruction_list(
    globs: Globals, num_layers: int | None = None, batch_size: int | None = None
) -> list[Instruction]:
    device = _get_device(globs)
    sm_count = _get_sm_count(device)
    B = batch_size if batch_size is not None else _batch_size_from_globs(globs)
    _assert_batch(B)
    layers = num_layers if num_layers is not None else Qwen2Config.num_hidden_layers
    num_partials = _num_partials_for_globs(globs, B, sm_count)
    instructions: list[Instruction] = []
    for layer_idx in range(layers):
        instructions.extend(schedule_qkvproj_gemm(layer_idx, B, sm_count))
        instructions.extend(
            schedule_attention_split_kv(layer_idx, B, num_partials, globs)
        )
        if num_partials > 1:
            instructions.extend(
                schedule_attention_reduction(layer_idx, B, num_partials, globs)
            )
        instructions.extend(schedule_oproj_gemm(layer_idx, B, sm_count))
        instructions.extend(schedule_upgate(layer_idx, B, sm_count))
        instructions.extend(schedule_downproj(layer_idx, B, sm_count))
    if layers == Qwen2Config.num_hidden_layers:
        instructions.extend(schedule_lmhead_gemm(B, sm_count))
    return instructions


def build_instruction_queues(
    globs: Globals, num_layers: int | None = None, batch_size: int | None = None
):
    return build_runtime_instruction_queues(
        globs, num_layers=num_layers, batch_size=batch_size
    )


def _range_wave(
    operation: int,
    *,
    layer: int,
    count: int,
    scheduled_parts: int = 1,
    sm_count: int,
    dep_layer: int,
    dep_row: int,
    dep_expected: int,
    publish_row: int,
    dep_slot: int = 0,
    publish_slot: int = 0,
) -> list[Instruction]:
    """Emit exactly one range record per SM for a synchronized phase."""
    if count < 0:
        raise ValueError("count must be non-negative")
    wave: list[Instruction] = []
    for sm_id in range(sm_count):
        if sm_id >= count:
            wave.append(NoOp())
            continue
        wave.append(
            _RangeInstruction(
                operation=operation,
                layer=layer,
                begin=sm_id,
                end=count,
                stride=sm_count,
                dep_layer=dep_layer,
                dep_row=dep_row,
                dep_expected=dep_expected,
                dep_slot=dep_slot,
                publish_row=publish_row,
                publish_slot=publish_slot,
                scheduled_parts=scheduled_parts,
            )
        )
    return wave


def _build_runtime_queues_for(
    sm_count: int, layers: int, batch_size: int
) -> list[list[Instruction]]:
    """Build per-SM persistent decode instruction ranges for (sm_count, layers, B)."""
    _assert_batch(batch_size)
    if layers < 1 or layers > Qwen2Config.num_hidden_layers:
        raise ValueError("num_layers is outside the model")

    tile_rows = 16
    qkv_count = Qwen2Config.qkv_out_dim // tile_rows
    oproj_count = Qwen2Config.hidden_size // tile_rows
    upgate_count = Qwen2Config.intermediate_size // tile_rows
    down_count = Qwen2Config.hidden_size // tile_rows
    heads = batch_size * Qwen2Config.num_key_value_heads
    # A (batch, KV head, split) tuple owns one CTA. The device skips
    # unused slots for short or ragged rows.
    parts = max(1, sm_count // heads)
    attention_count = heads * parts

    flat: list[Instruction] = []
    for layer in range(layers):
        operations = (
            (OPCODE_QKV, qkv_count, max(layer - 1, 0), BAR_LAYER_READY,
             down_count if layer else 0, BAR_QKV),
            (OPCODE_ATTENTION, attention_count, layer, BAR_QKV, qkv_count, BAR_ATTENTION),
            (OPCODE_OPROJ, oproj_count, layer, BAR_ATTENTION, heads, BAR_OPROJ),
            (OPCODE_UPGATE, upgate_count, layer, BAR_OPROJ, oproj_count, BAR_UPGATE),
            (OPCODE_DOWN, down_count, layer, BAR_UPGATE, upgate_count, BAR_LAYER_READY),
        )
        for opcode, count, dep_layer, dep_row, expected, publish_row in operations:
            flat.extend(_range_wave(
                opcode, layer=layer, count=count, sm_count=sm_count,
                scheduled_parts=parts if opcode == OPCODE_ATTENTION else 1,
                dep_layer=dep_layer, dep_row=dep_row, dep_expected=expected,
                publish_row=publish_row,
            ))
    if layers == Qwen2Config.num_hidden_layers:
        flat.extend(_range_wave(
            OPCODE_LMHEAD, layer=layers - 1, count=Qwen2Config.vocab_size // tile_rows,
            sm_count=sm_count, dep_layer=layers - 1,
            dep_row=BAR_LAYER_READY, dep_expected=down_count, publish_row=BAR_NONE,
        ))
    return _round_robin_assign_to_sms(flat, sm_count)


def build_runtime_instruction_queues(
    globs: Globals, num_layers: int | None = None, batch_size: int | None = None
):
    """Build the per-SM persistent decode instruction ranges."""
    device = _get_device(globs)
    sm_count = _get_sm_count(device)
    B = batch_size if batch_size is not None else _batch_size_from_globs(globs)
    layers = num_layers if num_layers is not None else Qwen2Config.num_hidden_layers
    return _build_runtime_queues_for(sm_count, layers, B)


@lru_cache(maxsize=None)
def _static_instructions(
    device: torch.device, sm_count: int, batch_size: int
) -> torch.Tensor:
    queues = _build_runtime_queues_for(
        sm_count, Qwen2Config.num_hidden_layers, batch_size
    )
    return _tensorize_queues(queues, device)


def static_instructions(device: torch.device, batch_size: int) -> torch.Tensor:
    """Return the cached static GPU instruction table for (device, sm_count, B)."""
    _assert_batch(batch_size)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return _static_instructions(device, _get_sm_count(device), batch_size)


def build(
    globs: Globals, num_layers: int | None = None, batch_size: int | None = None
) -> torch.Tensor:
    """Bind the cached static table for full decode; explicit slices own tensors."""
    B = batch_size if batch_size is not None else _batch_size_from_globs(globs)
    _assert_batch(B)
    if num_layers is not None and num_layers != Qwen2Config.num_hidden_layers:
        return tensorize_instructions(
            globs,
            build_runtime_instruction_queues(globs, num_layers=num_layers, batch_size=B),
        )
    globs.instructions = static_instructions(_get_device(globs), B)
    return globs.instructions
