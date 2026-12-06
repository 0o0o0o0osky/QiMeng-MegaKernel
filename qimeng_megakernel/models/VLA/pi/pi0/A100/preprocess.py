"""Pi0 A100 checkpoint loading, official observation transforms, and ABI packing."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from qimeng_megakernel.models.VLA.pi.pi0.preprocess_common import (
    AE_ABI_ORDER,
    CheckpointInventory,
    CheckpointTensorSpec,
    MegakernelTensorSet,
    ModelInputs,
    Pi0ArchProfile,
    Pi0TensorPack,
    REQUIRED_CHECKPOINT_TENSORS,
    SIGLIP_ABI_ORDER,
    build_checkpoint_tensor_pack_for_arch,
    canonical_flow_times,
    inspect_checkpoint_inventory,
    materialize_ae_noise,
    materialize_ae_state,
    materialize_ae_time_biases,
    materialize_siglip_position,
    postprocess_actions,
    preprocess_observation,
    repeat_siglip_position_embedding,
    sha256_file,
)
from .schedule.instructions.scheduler import unified_down_splits
from .schedule.pi0_config import Pi0A100Config as C

GEMMA_ABI_ORDER = (
    "encoder_x",
    "rms_factor",
    "qkv_w",
    "qkv_buf",
    "rope",
    "k_cache",
    "v_cache",
    "attn_partial",
    "attn_stats",
    "attn_out",
    "oproj_w",
    "gate_w",
    "up_w",
    "gate_buf",
    "up_buf",
    "down_w",
    "Bar",
)

_A100_PROFILE = Pi0ArchProfile(
    hardware_label="A100",
    config=C,
    gemma_abi_order=GEMMA_ABI_ORDER,
    siglip_fc2_splits=6,
    siglip_adjacent_ln_fold=False,
    gemma_materialized_attn=False,
    ae_pair_prefix_blocks=False,
    include_h100_unified_aux=True,
)


class Pi0A100TensorPack(Pi0TensorPack):
    """A100 checkpoint-backed static weights and ABI storage."""


def build_checkpoint_tensor_pack(
    checkpoint: str | Path,
    *,
    expected_sha256: str | None = None,
    num_views: int = 3,
    prompt_len: int = C.prompt_len,
    chunk: int = C.production_chunk,
    flow_steps: int = 10,
    device: str | torch.device = "cpu",
) -> Pi0A100TensorPack:
    pack = build_checkpoint_tensor_pack_for_arch(
        checkpoint,
        profile=_A100_PROFILE,
        pack_cls=Pi0A100TensorPack,
        expected_sha256=expected_sha256,
        num_views=num_views,
        prompt_len=prompt_len,
        chunk=chunk,
        flow_steps=flow_steps,
        device=device,
    )
    assert isinstance(pack, Pi0A100TensorPack)
    seq = C.encoder_seq_for(num_views, prompt_len)
    required = unified_down_splits(seq) * C.encoder_seq_pad_for(seq) * C.encoder_width
    scratch = pack.runtime_aux["splitk_fp32"]
    if required > scratch.numel():
        pack.runtime_aux["splitk_fp32"] = scratch.new_zeros(required)
    return pack


def unified_desc_tensors(pack: Pi0A100TensorPack) -> list[torch.Tensor]:
    """Return the 38 CUDA BF16 tensors in exact ``TensorDescId`` order for ``build_tensor_table``."""
    s = pack.siglip.tensors
    g = pack.gemma.tensors
    a = pack.ae.tensors
    return [
        # SigLIP (0..10)
        s["patch_in"], s["patch_w"], s["vision_x"], s["siglip_x_normed"],
        s["qkv_w"], s["attn_out"], s["oproj_w"], s["fc1_w"],
        s["fc1_buf"], s["fc2_w"], s["proj_w"],
        # Gemma (11..21)
        g["encoder_x"], g["qkv_w"], g["qkv_buf"], g["k_cache"],
        g["v_cache"], g["attn_out"], g["oproj_w"], g["gate_w"],
        g["up_w"], g["up_buf"], g["down_w"],
        # AE (22..37)
        a["x"], a["qkv_w"], a["qkv_buf"], a["k_cache"],
        a["v_cache"], a["attn_out"], a["oproj_w"], a["gate_w"],
        a["up_w"], a["ffn_buf"], a["down_w"], a["noise"],
        a["act_w_in"], a["act_h"], a["act_w_mlp"], a["act_w_out"],
    ]


def unified_launch_arguments(
    pack: Pi0A100TensorPack,
    desc_table: torch.Tensor,
    instructions: torch.Tensor,
) -> tuple[Any, ...]:
    """Pack ``qimeng_pi0_a100_kernel.mk(...)`` arguments in exact C++ order."""
    s = pack.siglip.tensors
    g = pack.gemma.tensors
    a = pack.ae.tensors
    siglip_seq = C.siglip_seq_for(pack.num_views)
    gemma_seq = C.encoder_seq_for(pack.num_views, pack.prompt_len)
    gemma_seq_pad = C.encoder_seq_pad_for(gemma_seq)
    return (
        desc_table,
        pack.runtime_aux["unified_bar"],
        pack.runtime_aux["splitk_fp32"],
        # SigLIP (15)
        s["vision_x"], s["siglip_x_normed"], s["ln_gamma"], s["ln_beta"],
        s["qkv_buf"], s["attn_out"], s["fc1_buf"], s["proj_out"],
        s["patch_b"], s["oproj_b"], s["fc2_b"], s["proj_b"],
        s["ln_stats"], s["ln_fold_qkv"], s["ln_fold_fc1"],
        # Gemma (10)
        g["encoder_x"], g["rms_factor"], g["qkv_buf"], g["rope"],
        g["k_cache"], g["v_cache"], g["attn_partial"], g["attn_stats"],
        g["attn_out"], g["up_buf"],
        # AE (14)
        a["x"], a["x_acc"], a["rms_factor"], a["qkv_buf"],
        a["rope"], a["k_cache"], a["v_cache"], a["attn_partial"],
        a["attn_stats"], a["attn_out"], a["ffn_buf"], a["noise"],
        a["act_h"], a["act_bias"],
        # Instructions + runtime dims
        instructions,
        siglip_seq,
        gemma_seq,
        gemma_seq_pad,
        int(g["rms_factor"].shape[-1]),
        int(g["k_cache"].shape[-2]),
        int(a["k_cache"].shape[-2]),
    )


__all__ = [
    "AE_ABI_ORDER",
    "GEMMA_ABI_ORDER",
    "REQUIRED_CHECKPOINT_TENSORS",
    "SIGLIP_ABI_ORDER",
    "CheckpointInventory",
    "CheckpointTensorSpec",
    "MegakernelTensorSet",
    "ModelInputs",
    "Pi0A100TensorPack",
    "build_checkpoint_tensor_pack",
    "canonical_flow_times",
    "inspect_checkpoint_inventory",
    "materialize_ae_noise",
    "materialize_ae_state",
    "materialize_ae_time_biases",
    "materialize_siglip_position",
    "postprocess_actions",
    "preprocess_observation",
    "repeat_siglip_position_embedding",
    "sha256_file",
    "unified_desc_tensors",
    "unified_launch_arguments",
]
