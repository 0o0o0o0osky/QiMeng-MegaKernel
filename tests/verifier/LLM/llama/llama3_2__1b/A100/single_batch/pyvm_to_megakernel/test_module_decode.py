"""S3 module: PyVM and megakernel full decode step."""
from dataclasses import replace

import pytest
import torch

from qimeng_megakernel.models.instruction import run_pyvm_sequence
from qimeng_megakernel.models.LLM.llama.llama3_2__1b.A100.single_batch.decode_schedule import (
    mk_kernel,
    python_vm,
    scheduler,
)
from tests.verifier.common.compare import assert_close
from tests.verifier.common.stage_config import CosineGate
from tests.verifier.LLM.llama.llama3_2__1b.A100.real_data_utils import (
    LOCAL_CHECKPOINT_AVAILABLE,
    backup_globs,
    make_globs_from_real_prefill,
    restore_globs,
)
from tests.verifier.LLM.llama.llama3_2__1b.A100.verifier_config import CONFIG


def test_module_decode(verifier_kernel) -> None:
    if not LOCAL_CHECKPOINT_AVAILABLE:
        pytest.skip("set MODEL_LLAMA3_2_1B to a local checkpoint directory")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if torch.cuda.get_device_properties("cuda:0").multi_processor_count < 108:
        pytest.skip("Llama 3.2 1B A100 megakernel requires 108 SMs")

    globs = make_globs_from_real_prefill("Hello", device="cuda:0", max_new_tokens=256)
    instructions = scheduler.build_instruction_list(globs)
    source = backup_globs(globs)
    run_pyvm_sequence(globs, instructions, python_vm.INSTRUCTION_TO_HANDLER)
    expected = globs.logits.clone()
    expected_barriers = globs.barriers.clone()
    restore_globs(globs, source)
    mk_kernel.run_instructions(globs, instructions, mk=verifier_kernel)

    gate = CONFIG.gate("S3", "module")
    assert isinstance(gate, CosineGate)
    assert gate.min_cosine is not None and gate.max_abs is not None
    assert gate.norm_ratio_min is not None and gate.norm_ratio_max is not None
    assert_close(
        globs.logits,
        expected,
        min_cosine=gate.min_cosine,
        max_abs_tol=gate.max_abs,
        norm_ratio_lo=gate.norm_ratio_min,
        norm_ratio_hi=gate.norm_ratio_max,
        enforce_norm_ratio=True,
        name="logits",
    )
    assert int(globs.logits.argmax().item()) == int(expected.argmax().item())
    assert torch.equal(globs.barriers, expected_barriers)

    # Exercise repeated cross-layer residual publication on the same inputs.
    scheduler.build(globs)
    first_bits = globs.hidden_states.view(torch.int16).clone()
    for trial in range(2, 33):
        restore_globs(globs, source)
        mk_kernel.call_mk(globs, verifier_kernel)
        assert torch.equal(globs.hidden_states.view(torch.int16), first_bits), trial


@pytest.mark.parametrize(
    ("first_position", "active_counts"),
    [(94, (1, 4, 4)), (191, (4, 6, 6)), (255, (6, 8, 8))],
)
@torch.inference_mode()
def test_module_decode_autonomous_state(verifier_kernel, first_position, active_counts) -> None:
    if not LOCAL_CHECKPOINT_AVAILABLE:
        pytest.skip("set MODEL_LLAMA3_2_1B to a local checkpoint directory")
    if not torch.cuda.is_available() or torch.cuda.get_device_properties(0).multi_processor_count < 108:
        pytest.skip("Llama 3.2 1B A100 megakernel requires 108 SMs")

    prompt = " ".join(["alpha"] * (first_position - 1))
    pyvm, model = make_globs_from_real_prefill(
        prompt, device="cuda:0", max_new_tokens=len(active_counts) + 1, return_model=True,
    )
    assert pyvm.position_id == first_position
    host = replace(pyvm, **backup_globs(pyvm))
    device = replace(pyvm, **backup_globs(pyvm))
    mk_kernel.prepare_decode(device, first_position)
    scheduler.build(host)
    assert host.instructions.data_ptr() == device.instructions.data_ptr()
    original_table = device.instructions.clone()
    assert device.barriers.shape == (2, 16, 7, 48)

    device.barriers[1].fill_(73)
    snapshots = []
    for step in range(len(active_counts)):
        mk_kernel.call_mk(device, verifier_kernel)
        token = device.logits.argmax()
        snapshots.append((
            device.logits.clone(), token, device.decode_state.clone(),
            device.barriers[step % 2].clone(),
            device.barriers[(step + 1) % 2].count_nonzero(),
        ))
        device.hidden_states.copy_(model.model.embed_tokens(token))

    pyvm_stream = scheduler.build_instruction_list(pyvm)
    gate = CONFIG.gate("S3", "module")
    assert isinstance(gate, CosineGate)
    for step, parts in enumerate(active_counts):
        logits, token, state, counters, next_bank_nonzero = snapshots[step]
        position = first_position + step
        assert state.tolist() == [position + 1, (step + 1) % 2, 1]
        assert next_bank_nonzero.item() == 0

        host.position_id = position
        host.barriers.zero_()
        mk_kernel.call_mk(host, verifier_kernel)
        assert torch.equal(logits, host.logits)
        host.hidden_states.copy_(model.model.embed_tokens(host.logits.argmax()))

        pyvm.position_id = position
        pyvm.barriers.zero_()
        run_pyvm_sequence(pyvm, pyvm_stream, python_vm.INSTRUCTION_TO_HANDLER)
        assert torch.equal(token, pyvm.logits.argmax())
        assert_close(
            logits, pyvm.logits, min_cosine=gate.min_cosine, max_abs_tol=gate.max_abs,
            norm_ratio_lo=gate.norm_ratio_min, norm_ratio_hi=gate.norm_ratio_max,
            enforce_norm_ratio=True, name=f"position {position} logits",
        )
        pyvm.hidden_states.copy_(model.model.embed_tokens(token))
        assert torch.all(counters[:, 1, :32] == (0 if parts == 1 else parts))
        assert torch.equal(counters, pyvm.barriers[:, :7, :48])
        assert torch.equal(counters, host.barriers[:, :7, :48])

    assert torch.equal(device.instructions, original_table)
    assert torch.equal(device.k_cache, host.k_cache)
    assert torch.equal(device.v_cache, host.v_cache)
