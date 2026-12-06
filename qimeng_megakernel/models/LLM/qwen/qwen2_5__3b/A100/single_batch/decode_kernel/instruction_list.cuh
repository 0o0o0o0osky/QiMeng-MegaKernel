#pragma once

#include <megakernel/common/executor.cuh>
#include "globals.cuh"
#include "include/barrier.cuh"

// ============================================================================
// instruction_list.cuh: Opcode enum and BARRIER_ROW mapping.
// ============================================================================

namespace qwen25 {

enum Opcode : int {
    NoOp = 0,
    Qkv = 1,
    Attention = 2,
    Reduction = 3,
    OProj = 4,
    UpGate = 5,
    DownProj = 6,
    LmHead = 7,
};

#define BARRIER_ROW(opcode) ((opcode) - 1)

using megakernel::dispatch_op;
using megakernel::max_scratch_bytes;

}  // namespace qwen25
