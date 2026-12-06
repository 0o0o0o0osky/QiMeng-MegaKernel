"""Apply a row's reference operation to its own activations and KV view."""

from ..fused import operations
from .instruction_defs import Opcode, RowInstruction


_LAYER_OPS = {
    Opcode.QKV: operations.fused_rms_qkvproj_gemv_rope,
    Opcode.ATTENTION: operations.fused_decode_attention,
    Opcode.OPROJ: operations.fused_oproj_gemv_residual,
    Opcode.COMBINE: operations.fused_moe_block,
}


def run_row(globs, ins):
    row = globs.single_row(ins.batch_idx)
    if ins.operation == Opcode.LMHEAD:
        operations.fused_rms_lmhead_gemv(row)
    else:
        _LAYER_OPS[ins.operation](row, ins.layer)


INSTRUCTION_TO_HANDLER = {RowInstruction: run_row}
