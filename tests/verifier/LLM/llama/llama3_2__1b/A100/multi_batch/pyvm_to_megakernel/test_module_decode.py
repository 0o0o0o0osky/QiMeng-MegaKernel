"""S3 module: multi-batch PyVM and megakernel full decode step."""

import pytest
import torch

from qimeng_megakernel.models.instruction import run_pyvm_sequence
from qimeng_megakernel.models.LLM.llama.llama3_2__1b.A100.multi_batch.decode_schedule import (
    mk_kernel,
    python_vm,
    scheduler,
)
from qimeng_megakernel.models.LLM.llama.llama3_2__1b.A100.multi_batch.decode_schedule.globs import (
    MK_BANKED_BARRIER_SHAPE,
    MK_BARRIER_SHAPE,
)
from tests.verifier.common.compare import assert_close
from tests.verifier.common.real_data import backup_all_tensors, restore_globs
from tests.verifier.common.stage_config import CosineGate
from tests.verifier.LLM.llama.llama3_2__1b.A100.real_data_utils import (
    LOCAL_CHECKPOINT_AVAILABLE,
    distinct_prompts_for_batch,
    make_globs_from_real_prefill_multi,
)
from tests.verifier.LLM.llama.llama3_2__1b.A100.verifier_config import (
    MULTI_BATCH_CONFIG as CONFIG,
)

pytestmark = pytest.mark.slow


def _require_a100() -> None:
    if not LOCAL_CHECKPOINT_AVAILABLE:
        pytest.skip("set MODEL_LLAMA3_2_1B to a local checkpoint directory")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if torch.cuda.get_device_properties("cuda:0").multi_processor_count < 108:
        pytest.skip("Llama 3.2 1B A100 megakernel requires 108 SMs")


def _assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    gate = CONFIG.gate("S3", "module")
    assert isinstance(gate, CosineGate)
    assert gate.min_cosine is not None and gate.max_abs is not None
    assert gate.norm_ratio_min is not None and gate.norm_ratio_max is not None
    assert_close(
        actual,
        expected,
        min_cosine=gate.min_cosine,
        max_abs_tol=gate.max_abs,
        norm_ratio_lo=gate.norm_ratio_min,
        norm_ratio_hi=gate.norm_ratio_max,
        enforce_norm_ratio=True,
        name="multi_batch_logits",
    )


@pytest.mark.parametrize("batch_size", (2, 16))
@torch.inference_mode()
def test_module_decode_and_replay(batch_size: int, verifier_kernel) -> None:
    _require_a100()
    globs = make_globs_from_real_prefill_multi(
        distinct_prompts_for_batch(batch_size), max_new_tokens=16
    )
    source = backup_all_tensors(globs)

    run_pyvm_sequence(
        globs,
        scheduler.build_instruction_list(globs),
        python_vm.INSTRUCTION_TO_HANDLER,
    )
    expected = globs.logits.clone()
    expected_tokens = expected.argmax(dim=-1)

    restore_globs(globs, source)
    mk_kernel.call_mk(globs, mk=verifier_kernel)
    actual = globs.logits.clone()
    assert torch.isfinite(actual).all()
    assert torch.equal(actual.argmax(dim=-1), expected_tokens)
    _assert_close(actual, expected)

    restore_globs(globs, source)
    mk_kernel.call_mk(globs, mk=verifier_kernel)
    replay = globs.logits.clone()
    restore_globs(globs, source)
    mk_kernel.call_mk(globs, mk=verifier_kernel)
    assert torch.equal(globs.logits, replay)


@torch.inference_mode()
def test_ragged_inactive_rows(verifier_kernel) -> None:
    _require_a100()
    batch_size = 4
    globs = make_globs_from_real_prefill_multi(
        distinct_prompts_for_batch(batch_size), max_new_tokens=16
    )
    globs.active_mask.copy_(
        torch.tensor([True, False, True, False], device=globs.active_mask.device)
    )
    for name in (
        "hidden_states_backing",
        "q_post_rope_backing",
        "attn_out_backing",
        "silu_out_backing",
        "logits_backing",
        "attn_rms_out_backing",
        "mlp_rms_out_backing",
        "lm_head_rms_out_backing",
    ):
        getattr(globs, name)[batch_size:].fill_(float("nan"))
    source = backup_all_tensors(globs)
    initial_hidden = globs.hidden_states.clone()
    initial_barriers = globs.barriers.clone()

    run_pyvm_sequence(
        globs,
        scheduler.build_instruction_list(globs),
        python_vm.INSTRUCTION_TO_HANDLER,
    )
    expected = globs.logits.clone()

    restore_globs(globs, source)
    mk_kernel.call_mk(globs, mk=verifier_kernel)
    active = globs.active_mask.bool()
    assert torch.isfinite(globs.logits).all()
    _assert_close(globs.logits[active], expected[active])
    assert torch.equal(globs.logits[~active], expected[~active])
    assert torch.equal(globs.hidden_states[~active], initial_hidden[~active])
    assert torch.isnan(globs.hidden_states_backing[batch_size:]).all()
    assert torch.equal(globs.barriers, initial_barriers)


@torch.inference_mode()
def test_module_decode_autonomous_state(verifier_kernel) -> None:
    _require_a100()
    prompts = [" ".join(["alpha"] * 254), "Hello"]
    globs, model = make_globs_from_real_prefill_multi(
        prompts, max_new_tokens=8, return_model=True
    )
    first_positions = globs.position_ids.clone()
    assert int(first_positions[0]) == 255
    source = backup_all_tensors(globs)
    embed = model.model.embed_tokens

    mk_kernel.prepare_decode(globs)
    cached_ptr = globs.instructions.data_ptr()
    original_table = globs.instructions.clone()
    assert globs.mk_barriers.shape == MK_BANKED_BARRIER_SHAPE
    globs.mk_barriers[1].fill_(73)

    snapshots = []
    expected_row0_parts = (1, 3, 3)
    for step in range(len(expected_row0_parts)):
        mk_kernel.call_mk(globs, verifier_kernel)
        tokens = globs.logits.argmax(dim=-1)
        snapshots.append((
            globs.logits.clone(),
            tokens.clone(),
            globs.decode_state.clone(),
            globs.position_ids.clone(),
            globs.mk_barriers[step % 2].clone(),
            int(globs.mk_barriers[(step + 1) % 2].count_nonzero().item()),
        ))
        globs.hidden_states.copy_(embed(tokens).to(globs.hidden_states.dtype))
    device_k = globs.k_cache.clone()
    device_v = globs.v_cache.clone()
    assert torch.equal(globs.instructions, original_table)

    # Compare against legacy 3D barrier + host-positioned MK.
    restore_globs(globs, source)
    globs.mk_barriers = torch.zeros(
        MK_BARRIER_SHAPE, dtype=torch.int32, device=globs.hidden_states.device
    )
    globs.decode_state = None
    scheduler.build(globs)
    assert globs.instructions.data_ptr() == cached_ptr
    for step, parts in enumerate(expected_row0_parts):
        logits, tokens, state, pos_after, active_bank, next_nonzero = snapshots[step]
        assert state.tolist() == [int(first_positions.max()) + step + 1, (step + 1) % 2, 1]
        assert torch.equal(pos_after, first_positions + step + 1)
        assert next_nonzero == 0
        assert torch.all(active_bank[:, scheduler.BAR_ATTN_SPLIT, :8] == (0 if parts == 1 else parts))
        assert torch.all(active_bank[:, scheduler.BAR_ATTN_SPLIT, 8:16] == 0)

        mk_kernel.call_mk(globs, verifier_kernel)
        assert torch.equal(logits, globs.logits)
        globs.position_ids.add_(1)
        globs.hidden_states.copy_(embed(globs.logits.argmax(dim=-1)).to(globs.hidden_states.dtype))
    assert torch.equal(device_k, globs.k_cache)
    assert torch.equal(device_v, globs.v_cache)

    # Compare against PyVM reference across all 3 autonomous steps.
    restore_globs(globs, source)
    for step in range(len(expected_row0_parts)):
        logits, tokens = snapshots[step][:2]
        globs.barriers.zero_()
        run_pyvm_sequence(
            globs,
            scheduler.build_instruction_list(globs),
            python_vm.INSTRUCTION_TO_HANDLER,
        )
        assert torch.equal(tokens, globs.logits.argmax(dim=-1))
        _assert_close(logits, globs.logits)
        globs.position_ids.add_(1)
        torch.add(globs.position_ids, 1, out=globs.kv_lengths)
        globs.hidden_states.copy_(embed(tokens).to(globs.hidden_states.dtype))
