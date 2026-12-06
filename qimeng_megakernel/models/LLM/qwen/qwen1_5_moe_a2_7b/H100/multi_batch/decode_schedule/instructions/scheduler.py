"""Static CTA queues for packed projections, MHA, and grouped routed experts."""

from functools import lru_cache

import torch

from qimeng_megakernel.models.LLM.decode_state import row_active

from ..model_config import ModelConfig
from .instruction_defs import Barrier as Bar
from .instruction_defs import NoOp, Opcode, RangeInstruction, RowInstruction

SM_COUNT = 132
WIDTH = 32
TILE = 16


def _sizes(globs, num_layers, batch_size):
    layers = ModelConfig.num_hidden_layers if num_layers is None else num_layers
    batch = globs.logical_batch_size if batch_size is None else batch_size
    if not 2 <= batch <= 16 or not 1 <= layers <= ModelConfig.num_hidden_layers:
        raise ValueError(f"unsupported batch or layer count: batch={batch}, layers={layers}")
    return layers, batch


def _build_queues(layers, batch):
    qkv = ModelConfig.qkv_out_dim // TILE
    hidden = ModelConfig.hidden_size // TILE
    shared = ModelConfig.intermediate_size // TILE
    heads = batch * ModelConfig.num_key_value_heads
    queues = [[] for _ in range(SM_COUNT)]

    def wave(op, layer, count, dep_layer, dep, expected, publish, *, first_sm=0):
        for sm, queue in enumerate(queues):
            first_tile = (sm - first_sm) % SM_COUNT
            if first_tile < count:
                queue.append(RangeInstruction(
                    op, layer, first_tile, count, SM_COUNT, dep_layer, dep,
                    expected, 0, publish, 0,
                ))
            else:
                queue.append(NoOp())

    for layer in range(layers):
        wave(Opcode.QKV, layer, qkv, max(0, layer - 1), Bar.LAYER_READY,
             hidden if layer else 0, Bar.QKV)
        wave(Opcode.ATTENTION, layer, heads, layer, Bar.QKV, qkv, Bar.ATTENTION)
        wave(Opcode.OPROJ, layer, hidden, layer, Bar.ATTENTION, heads, Bar.OPROJ)
        wave(Opcode.SHARED_UP, layer, shared, layer, Bar.OPROJ, hidden, Bar.SHARED_UP)
        wave(Opcode.SHARED_DOWN, layer, hidden, layer, Bar.SHARED_UP, shared, Bar.SHARED_DOWN)
        # Shared down occupies 128 of 132 workers. Start the four packed
        # router tiles on the remaining workers as soon as shared up completes.
        wave(Opcode.ROUTER, layer, 4, layer, Bar.SHARED_UP, shared, Bar.ROUTER,
             first_sm=hidden)
        wave(Opcode.TOPK, layer, batch, layer, Bar.ROUTER, 4, Bar.TOPK)
        wave(Opcode.EXPERT_LIST, layer, 1, layer, Bar.TOPK, batch, Bar.EXPERT_LIST)
        # Each worker visits every 132nd tile in the active-expert tile list.
        # It publishes once after all its tiles, including workers with no tiles.
        wave(Opcode.ROUTED_UP, layer, SM_COUNT, layer, Bar.EXPERT_LIST, 1, Bar.ROUTED_UP)
        wave(Opcode.ROUTED_DOWN, layer, SM_COUNT, layer, Bar.ROUTED_UP, SM_COUNT, Bar.ROUTED_DOWN)
        # Combine also acquires Bar.SHARED_DOWN inside the op.
        wave(Opcode.COMBINE, layer, hidden, layer, Bar.ROUTED_DOWN, SM_COUNT, Bar.LAYER_READY)
    if layers == ModelConfig.num_hidden_layers:
        wave(Opcode.LMHEAD, layers - 1, ModelConfig.vocab_size // TILE, layers - 1,
             Bar.LAYER_READY, hidden, Bar.NONE)
    return queues


def build_runtime_instruction_queues(globs, num_layers=None, batch_size=None):
    return _build_queues(*_sizes(globs, num_layers, batch_size))


build_instruction_queues = build_runtime_instruction_queues


def _tensorize(queues, device):
    padded = []
    for queue in queues:
        for ins in queue:
            words = ins.serialize()
            padded.append(words + [0] * (WIDTH - len(words)))
    return torch.tensor(padded, dtype=torch.int32, device=device).reshape(SM_COUNT, -1, WIDTH)


def tensorize_instructions(globs, instruction_queues):
    globs.instructions = _tensorize(instruction_queues, globs.hidden_states.device)
    return globs.instructions


@lru_cache(maxsize=None)
def _static_instructions(device, batch_size):
    if not 2 <= batch_size <= 16:
        raise ValueError("multi-batch decode requires B in [2,16]")
    return _tensorize(_build_queues(ModelConfig.num_hidden_layers, batch_size), device)


def static_instructions(device, batch_size):
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return _static_instructions(device, batch_size)


def build(globs, num_layers=None, batch_size=None):
    layers, batch = _sizes(globs, num_layers, batch_size)
    if layers == ModelConfig.num_hidden_layers:
        globs.instructions = static_instructions(globs.hidden_states.device, batch)
        return globs.instructions
    return tensorize_instructions(globs, _build_queues(layers, batch))


def build_instruction_list(globs, num_layers=None, batch_size=None):
    """Serialize independent rows for the PyTorch reference interpreter."""
    layers, batch = _sizes(globs, num_layers, batch_size)
    stream = []
    for b in range(batch):
        if not row_active(globs, b):
            continue
        for layer in range(layers):
            for op in (Opcode.QKV, Opcode.ATTENTION, Opcode.OPROJ, Opcode.COMBINE):
                stream.append(RowInstruction(op, layer, b))
        if layers == ModelConfig.num_hidden_layers:
            stream.append(RowInstruction(Opcode.LMHEAD, layers - 1, b))
    return stream
