"""Single-launch Pi0 H100 inference path using a persistent MegaKernel."""
from __future__ import annotations

from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import dataclass
import math
from pathlib import Path
import threading
from typing import Any

import numpy as np
import torch

from .decode import model_actions
from .preprocess import (
    Pi0H100TensorPack,
    build_checkpoint_tensor_pack,
    materialize_ae_noise,
    materialize_ae_state,
    materialize_ae_time_biases,
    postprocess_actions,
    preprocess_observation,
    unified_launch_arguments,
    unified_tma_tensors,
)
from .schedule.instructions.unified_compiler import CompiledSchedule, compile_whole_model
from .schedule.mk_kernel import load_kernel
from .schedule.pi0_config import Pi0H100Config as C


GraphKey = tuple[int, int, int, str]


@dataclass
class _GraphEntry:
    checkpoint: Path
    pack: Pi0H100TensorPack
    tma_table: torch.Tensor
    schedule: CompiledSchedule
    images: torch.Tensor
    tokens: torch.Tensor
    state: torch.Tensor
    noise: torch.Tensor
    graph: torch.cuda.CUDAGraph


def _rope(positions: torch.Tensor) -> torch.Tensor:
    half = torch.arange(C.head_dim // 2, device=positions.device, dtype=torch.float32)
    inv = C.rope_theta ** (-2.0 * half / C.head_dim)
    angles = positions.float()[:, None] * inv[None]
    result = torch.empty(positions.numel(), C.head_dim, device=positions.device, dtype=torch.bfloat16)
    result[:, 0::2] = angles.cos().bfloat16()
    result[:, 1::2] = angles.sin().bfloat16()
    return result


def _init_static_tables(pack: Pi0H100TensorPack) -> None:
    """Populate request-invariant RoPE and AE flow-step time biases once per shape."""
    device = pack.gemma.tensors["rope"].device
    seq = C.encoder_seq_for(pack.num_views, pack.prompt_len)
    gemma_rope = pack.gemma.tensors["rope"]
    gemma_rope.zero_()
    gemma_rope[0, 0, :seq].copy_(_rope(torch.arange(seq, device=device)))

    ae_rope = pack.ae.tensors["rope"]
    positions = torch.arange(pack.ae_layout["m_pad"], device=device) + pack.ae_layout["prefix_len"]
    ae_rope.copy_(_rope(positions).reshape_as(ae_rope))

    materialize_ae_time_biases(pack)


def _materialize_unified(
    pack: Pi0H100TensorPack,
    images: torch.Tensor,
    prompt_tokens: torch.Tensor,
    state: torch.Tensor,
    noise: torch.Tensor,
) -> None:
    """Prepare all per-request inputs in-place before the persistent kernel launch."""
    # 1. Reset barrier bank (16 KiB)
    pack.runtime_aux["unified_bar"].zero_()

    # 2. SigLIP position embedding + HWC patch packing
    pack.siglip.tensors["vision_x"].copy_(pack.runtime_aux["siglip_position_padded"])
    patch = pack.siglip.tensors["patch_in"]
    grid = images.view(pack.num_views, 16, 14, 16, 14, 3).permute(0, 1, 3, 2, 4, 5)
    destination = patch[0, 0].as_strided(
        (pack.num_views, 16, 16, 14, 14, 3),
        (256 * 768, 16 * 768, 768, 42, 3, 1),
    )
    destination.copy_(grid)

    # 3. Gemma prompt token embeddings (vision rows written directly by SigLIP projector!)
    vision_rows = C.siglip_seq_for(pack.num_views)
    seq = vision_rows + pack.prompt_len
    encoder = pack.gemma.tensors["encoder_x"]
    encoder[0, 0, vision_rows:seq].copy_(
        pack.runtime_aux["encoder_token_embedding"].index_select(0, prompt_tokens)
        * math.sqrt(C.encoder_width)
    )
    if seq < encoder.shape[2]:
        encoder[0, 0, seq:].zero_()

    # 4. AE state embedding + action noise
    materialize_ae_state(pack, state)
    materialize_ae_noise(pack, noise)


class Pi0Inference:
    """Own static buffers and replay a single-launch CUDA graph per shape key."""

    def __init__(
        self,
        *,
        device: str | torch.device = "cuda:0",
        kernel_dir: str | Path | None = None,
        graph_cache_size: int = 1,
    ) -> None:
        target = torch.device(device)
        if target.type != "cuda":
            raise ValueError("Pi0Inference requires an H100 CUDA device")
        if target.index is None:
            target = torch.device("cuda", torch.cuda.current_device())
        props = torch.cuda.get_device_properties(target)
        if props.major != 9 or props.minor != 0 or props.multi_processor_count != C.sm_count:
            raise RuntimeError(
                f"Pi0 H100 kernels require compute 9.0 with {C.sm_count} SMs; "
                f"got {props.name}, {props.major}.{props.minor}, {props.multi_processor_count} SMs"
            )
        if type(graph_cache_size) is not int or graph_cache_size <= 0:
            raise ValueError("graph_cache_size must be a positive integer")
        self._device = target
        self._kernel_dir = kernel_dir
        self._cache_size = graph_cache_size
        self._graphs: OrderedDict[GraphKey, _GraphEntry] = OrderedDict()
        self._kernel = load_kernel(directory=kernel_dir)
        self._lock = threading.Lock()

    def _launch(self, entry: _GraphEntry) -> None:
        _materialize_unified(
            entry.pack, entry.images, entry.tokens, entry.state, entry.noise
        )
        self._kernel.mk(
            *unified_launch_arguments(
                entry.pack, entry.tma_table, entry.schedule.instructions
            )
        )

    def _build_entry(
        self,
        checkpoint: Path,
        *,
        views: int,
        prompt_len: int,
        chunk: int,
    ) -> _GraphEntry:
        pack = build_checkpoint_tensor_pack(
            checkpoint,
            num_views=views,
            prompt_len=prompt_len,
            chunk=chunk,
            flow_steps=10,
            device=self._device,
        )
        _init_static_tables(pack)
        tma_table = self._kernel.build_tma_table(unified_tma_tensors(pack))
        schedule = compile_whole_model(
            num_views=views,
            prompt_len=prompt_len,
            chunk=chunk,
            gemma_kv_stride=int(pack.gemma.tensors["k_cache"].shape[-2]),
            ae_kv_stride=int(pack.ae.tensors["k_cache"].shape[-2]),
            device=self._device,
        )
        if schedule.num_barriers > int(pack.runtime_aux["unified_bar"].numel()):
            pack.runtime_aux["unified_bar"] = torch.zeros(
                (schedule.num_barriers,), dtype=torch.int32, device=self._device
            )

        entry = _GraphEntry(
            checkpoint=checkpoint,
            pack=pack,
            tma_table=tma_table,
            schedule=schedule,
            images=torch.zeros((views, 224, 224, 3), device=self._device),
            tokens=torch.zeros((prompt_len,), dtype=torch.int64, device=self._device),
            state=torch.zeros((C.action_dim,), device=self._device),
            noise=torch.zeros((chunk, C.action_dim), device=self._device),
            graph=torch.cuda.CUDAGraph(),
        )
        warmup = torch.cuda.Stream(device=self._device)
        warmup.wait_stream(torch.cuda.current_stream(self._device))
        with torch.cuda.stream(warmup):
            self._launch(entry)
        torch.cuda.current_stream(self._device).wait_stream(warmup)
        torch.cuda.synchronize(self._device)
        with torch.cuda.graph(entry.graph):
            self._launch(entry)
        return entry

    def infer(
        self,
        checkpoint: str | Path,
        observation: Mapping[str, Any],
        *,
        views: int,
        chunk: int,
        noise: torch.Tensor | np.ndarray,
    ) -> dict[str, np.ndarray]:
        """Run the sole production route and return model and dataset actions."""
        if chunk not in C.INFERENCE_CHUNK_CHOICES:
            raise ValueError(f"chunk must be one of {C.INFERENCE_CHUNK_CHOICES}, got {chunk}")
        resolved = Path(checkpoint).expanduser().resolve()
        inputs = preprocess_observation(resolved, observation, views=views)
        noise_cpu = torch.as_tensor(noise, dtype=torch.float32, device="cpu")
        if tuple(noise_cpu.shape) != (chunk, C.action_dim) or not torch.isfinite(noise_cpu).all():
            raise ValueError(f"noise must be finite [{chunk}, {C.action_dim}]")
        key: GraphKey = (views, inputs.prompt_len, chunk, str(self._device))

        with self._lock, torch.inference_mode(), torch.cuda.device(self._device):
            entry = self._graphs.get(key)
            if entry is None or entry.checkpoint != resolved:
                if entry is not None:
                    del self._graphs[key]
                entry = self._build_entry(
                    resolved, views=views, prompt_len=inputs.prompt_len, chunk=chunk
                )
                self._graphs[key] = entry
                while len(self._graphs) > self._cache_size:
                    self._graphs.popitem(last=False)
            else:
                self._graphs.move_to_end(key)
            entry.images.copy_(inputs.images, non_blocking=True)
            entry.tokens.copy_(inputs.prompt_tokens, non_blocking=True)
            entry.state.copy_(inputs.state, non_blocking=True)
            entry.noise.copy_(noise_cpu, non_blocking=True)
            entry.graph.replay()
            model = model_actions(entry.pack).float().cpu().numpy().copy()
        actions = postprocess_actions(
            resolved, model, dataset=inputs.dataset, raw_state=inputs.raw_state
        )
        return {"model_actions": model, "actions": actions}


__all__ = ["Pi0Inference"]
