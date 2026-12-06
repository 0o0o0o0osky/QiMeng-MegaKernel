"""S2 op: fused and PyVM down projection."""
import pytest
import torch

from qimeng_megakernel.models.instruction import run_pyvm_sequence
from qimeng_megakernel.models.LLM.llama.llama3_2__1b.A100.single_batch.decode_schedule import (
    fused_operations as fused,
    python_vm,
    scheduler,
)
from qimeng_megakernel.models.LLM.llama.llama3_2__1b.A100.single_batch.decode_schedule.instructions import (
    BARRIER_ROW,
    DownProj_GEMV_Residual,
)
from qimeng_megakernel.models.LLM.llama.llama3_2__1b.A100.single_batch.decode_schedule.instructions.instruction_defs import (
    DOWNPROJ_BARRIER_COUNT,
    DOWNPROJ_TILE_N_GRANULARITY,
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

pytestmark = pytest.mark.slow


def test_op_down_proj() -> None:
    if not LOCAL_CHECKPOINT_AVAILABLE:
        pytest.skip("set MODEL_LLAMA3_2_1B to a local checkpoint directory")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    if torch.cuda.get_device_properties("cuda:0").multi_processor_count < 108:
        pytest.skip("Llama 3.2 1B A100 schedule requires 108 SMs")

    globs = make_globs_from_real_prefill("Hello", device="cuda:0", max_new_tokens=256)
    source = backup_globs(globs)
    fused.fused_rms_qkvproj_gemv_rope(globs, 0)
    fused.fused_decode_attention(globs, 0)
    fused.fused_oproj_gemv_residual(globs, 0)
    fused.fused_mlp_upgate(globs, 0)
    fused.fused_mlp_down_residual(globs, 0)
    expected = globs.hidden_states.clone()
    restore_globs(globs, source)
    instructions = scheduler.build_instruction_list(globs, num_layers=1)
    run_pyvm_sequence(globs, instructions, python_vm.INSTRUCTION_TO_HANDLER)

    num_groups = globs.hidden_states.numel() // DOWNPROJ_TILE_N_GRANULARITY
    assert num_groups == DOWNPROJ_BARRIER_COUNT
    spans = [
        (instruction.tile_N_start_idx, instruction.tile_N_end_idx)
        for instruction in instructions
        if isinstance(instruction, DownProj_GEMV_Residual)
    ]
    assert spans and spans[0][0] == 0 and spans[-1][1] == num_groups
    assert all(a[1] == b[0] and a[1] > a[0] for a, b in zip(spans, spans[1:]))
    assert globs.barriers[0, BARRIER_ROW(DownProj_GEMV_Residual.opcode()), 0] == num_groups

    gate = CONFIG.gate("S2", "op")
    assert isinstance(gate, ElementwiseGate)
    assert gate.max_rel is not None and gate.abs_floor is not None and gate.atol is not None
    assert_max_rel(
        globs.hidden_states, expected,
        max_rel=gate.max_rel, abs_floor=gate.abs_floor, atol=gate.atol, name="hidden_states",
    )
