"""Run each active sequence through the established Qwen fused reference."""

from qimeng_megakernel.models.LLM.decode_state import row_active
from ....single_batch.decode_schedule.fused.layer_scheduler import (
    run_fused_decode_step as run_single_row,
)


def run_fused_decode_step(globs, num_layers=None):
    for batch in range(globs.logical_batch_size):
        if row_active(globs, batch):
            run_single_row(globs.single_row(batch), num_layers)
