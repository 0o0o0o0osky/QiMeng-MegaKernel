"""Run the single-row fused Qwen reference on each active logical row."""

from qimeng_megakernel.models.LLM.decode_state import decode_pos_id, row_active

from ....single_batch.decode_schedule.fused import layer_scheduler as single_batch
from ..globs import Globals


def run_fused_decode_step(globs: Globals, num_layers: int | None = None) -> None:
    for row in range(globs.logical_batch_size):
        if not row_active(globs, row):
            globs.logits[row].fill_(-1e9)
            continue
        view = globs.row_view(row)
        view.position_id = decode_pos_id(globs, row)
        single_batch.run_fused_decode_step(view, num_layers)
