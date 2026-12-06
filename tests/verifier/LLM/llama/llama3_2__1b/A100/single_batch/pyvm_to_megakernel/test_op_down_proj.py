"""S3 op: PyVM and megakernel down projection."""
import pytest
import torch

from qimeng_megakernel.models.instruction import run_pyvm_sequence
from qimeng_megakernel.models.LLM.llama.llama3_2__1b.A100.single_batch.decode_schedule import (
    mk_kernel,
    python_vm,
    scheduler,
)
from tests.verifier.common.compare import assert_max_rel
from tests.verifier.common.stage_config import ElementwiseGate
from tests.verifier.LLM.llama.llama3_2__1b.A100.real_data_utils import (
    LOCAL_CHECKPOINT_AVAILABLE,
    backup_globs,
    make_globs_from_real_prefill,
    restore_globs,
)
from tests.verifier.LLM.llama.llama3_2__1b.A100.verifier_config import CONFIG


def test_op_down_proj(verifier_kernel) -> None:
    if not LOCAL_CHECKPOINT_AVAILABLE:
        pytest.skip("set MODEL_LLAMA3_2_1B to a local checkpoint directory")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if torch.cuda.get_device_properties("cuda:0").multi_processor_count < 108:
        pytest.skip("Llama 3.2 1B A100 megakernel requires 108 SMs")

    globs = make_globs_from_real_prefill("Hello", device="cuda:0", max_new_tokens=256)
    layer = scheduler.build_instruction_list(globs, num_layers=1)
    setup = [instruction for instruction in layer if instruction.opcode() < 6]
    instructions = [instruction for instruction in layer if instruction.opcode() == 6]
    run_pyvm_sequence(globs, setup, python_vm.INSTRUCTION_TO_HANDLER)
    boundary = backup_globs(globs)
    run_pyvm_sequence(globs, instructions, python_vm.INSTRUCTION_TO_HANDLER)
    expected = globs.hidden_states.clone()
    expected_barriers = globs.barriers.clone()
    restore_globs(globs, boundary)
    mk_kernel.run_instructions(globs, instructions, mk=verifier_kernel)

    gate = CONFIG.gate("S3", "op")
    assert isinstance(gate, ElementwiseGate)
    assert (
        gate.max_rel is not None
        and gate.abs_floor is not None
        and gate.atol is not None
    )
    assert_max_rel(
        globs.hidden_states,
        expected,
        max_rel=gate.max_rel,
        abs_floor=gate.abs_floor,
        atol=gate.atol,
        name="hidden_states",
    )
    assert torch.equal(globs.barriers, expected_barriers)

    # Replay the same BF16 inputs and barrier values for 32 total trials.
    sm_count = scheduler._get_sm_count(globs.hidden_states.device)
    scheduler.tensorize_instructions(
        globs, scheduler._round_robin_assign_to_sms(instructions, sm_count)
    )
    first_bits = globs.hidden_states.view(torch.int16).clone()
    for trial in range(2, 33):
        globs.hidden_states.copy_(boundary["hidden_states"])
        globs.barriers.copy_(boundary["barriers"])
        mk_kernel.call_mk(globs, verifier_kernel)
        assert torch.equal(globs.hidden_states.view(torch.int16), first_bits), trial
