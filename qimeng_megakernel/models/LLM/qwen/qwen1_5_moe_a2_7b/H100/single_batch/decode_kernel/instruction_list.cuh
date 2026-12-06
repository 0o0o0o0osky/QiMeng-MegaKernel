#pragma once

#include <cstddef>

#include <megakernel/common/executor.cuh>
#include "globals.cuh"
#include "include/barrier.cuh"

// ============================================================================
// instruction_list.cuh: Opcode enum, BARRIER_ROW, compile-time
// scratchpad sizing, and op-agnostic variadic `dispatch_op` for Qwen1.5-MoE.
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

// The single-batch LM head has no downstream op. Reserve its layer-0 slots.
constexpr int BAR_EMBED = 0;
constexpr int BAR_LMHEAD_DONE = 1;

#define BARRIER_ROW(opcode) ((opcode) - 1)

__device__ __forceinline__ unsigned *counter(const DecodeStep &g, int layer, int opcode, int slot = 0) {
    return g.counter(layer, BARRIER_ROW(opcode), slot);
}

using megakernel::dispatch_op;
using megakernel::max_scratch_bytes;

}  // namespace qwen_moe
