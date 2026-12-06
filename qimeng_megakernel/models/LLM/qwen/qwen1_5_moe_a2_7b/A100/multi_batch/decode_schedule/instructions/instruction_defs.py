"""The persistent queue ABI and the serial reference instruction stream."""

from dataclasses import dataclass, fields
from enum import IntEnum

from qimeng_megakernel.models.instruction import Instruction


class Opcode(IntEnum):
    NOP = 0
    QKV = 1
    ATTENTION = 2
    OPROJ = 4
    SHARED_UP = 5
    SHARED_DOWN = 6
    LMHEAD = 7
    ROUTER = 8
    TOPK = 9
    EXPERT_LIST = 10
    ROUTED_UP = 11
    ROUTED_DOWN = 12
    COMBINE = 14


class Barrier(IntEnum):
    NONE = -1
    QKV = 0
    ATTENTION = 1
    OPROJ = 2
    SHARED_UP = 3
    SHARED_DOWN = 4
    LAYER_READY = 5
    ROUTER = 10
    TOPK = 11
    EXPERT_LIST = 12
    ROUTED_UP = 13
    ROUTED_DOWN = 14


@dataclass
class RangeInstruction(Instruction):
    """The first 12 words are read cooperatively by the persistent workers."""

    operation: Opcode
    layer: int
    begin: int
    end: int
    stride: int
    dep_layer: int
    dep_row: Barrier
    expected: int
    dep_slot: int
    publish_row: Barrier
    publish_slot: int
    parts: int = 1

    def opcode(self) -> int:
        return self.operation

    def serialize(self) -> list[int]:
        return [int(getattr(self, f.name)) for f in fields(self)]


@dataclass
class NoOp(Instruction):
    @classmethod
    def opcode(cls) -> int:
        return Opcode.NOP

    @classmethod
    def prev_opcode(cls) -> tuple[int, ...]:
        return ()


@dataclass
class RowInstruction(Instruction):
    """One row-owned semantic instruction in the serial Python VM."""

    operation: Opcode
    layer: int
    batch_idx: int

    def opcode(self) -> int:
        return self.operation

    def serialize(self) -> list[int]:
        return [self.operation, self.layer, self.batch_idx]
