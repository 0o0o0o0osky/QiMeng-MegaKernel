#pragma once

#include <megakernel/common/executor.cuh>
#include "globals.cuh"
#include "include/barrier.cuh"

// ============================================================================
// instruction_list.cuh: Opcode enum and barrier helpers for
// Qwen1.5-MoE-A2.7B A100 single-batch decode.
// ============================================================================

namespace qwen_moe {

enum Opcode : int {
    NoOp = 0,
    Qkv = 1,
    Attention = 2,
    Reduction = 3,
    OProj = 4,
    LmHead = 7,
    RouterGemv = 8,
    RouterTopk = 9,
    SharedUpGate = 10,
    SharedDownProj = 11,
    RoutedUpGate = 12,
    RoutedDownProj = 13,
    MoeCombine = 14,
};

#define BARRIER_ROW(opcode) ((opcode) - 1)

__device__ __forceinline__ unsigned *counter(const DecodeStep &g, int layer, int opcode, int slot = 0) {
    return g.counter(layer, BARRIER_ROW(opcode), slot);
}

using megakernel::dispatch_op;
using megakernel::max_scratch_bytes;

}  // namespace qwen_moe
