#pragma once

#include "globals.cuh"
#include "include/barrier.cuh"

namespace qwen {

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

// The single-batch LM head has no downstream op. Reserve its layer-0 slots.
constexpr int BAR_EMBED = 0;
constexpr int BAR_LMHEAD_DONE = 1;

#define BARRIER_ROW(opcode) ((opcode) - 1)

__device__ __forceinline__ unsigned *counter(const DecodeStep &g, int layer, int opcode, int slot) {
    return g.active_barriers + (layer * g.Bar.rows() + BARRIER_ROW(opcode)) * g.Bar.cols() + slot;
}

__device__ __forceinline__ void acquire_count(unsigned *ptr, unsigned target) {
    megakernel::acquire_count(ptr, target);
}

__device__ __forceinline__ void await_count(unsigned *ptr, unsigned target) {
    megakernel::await_count(ptr, target);
}

__device__ __forceinline__ void publish_count(unsigned *ptr, int count) {
    megakernel::publish_count(ptr, count);
}

} // namespace qwen
