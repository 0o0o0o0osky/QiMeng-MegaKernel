#pragma once

#include <cstddef>

#include "globals.cuh"
#include "include/barrier.cuh"

// ============================================================================
// instruction_list.cuh: 5-opcode whole-model Pi0 H100 dispatch.
//
// Maps SigLIP / Gemma / Action-Expert operations onto 5 parameterized core ops
// to avoid register pressure spikes and keep CONSTANT[0] < 1 KiB.
// ============================================================================

namespace pi0_h100 {

enum Opcode : int {
    NoOp          = 0,
    WgmmaGemm     = 1,
    WgmmaDualGemm = 2,
    FlashAttn     = 3,
    AttnReduce    = 4,
    NormAux       = 5,
};

template <class Config, class Step, template <class, class> class Op,
          template <class, class> class... Rest>
constexpr size_t max_scratch_bytes() {
    constexpr size_t cur = sizeof(typename Op<Config, Step>::scratchpad);
    if constexpr (sizeof...(Rest) == 0) {
        return cur;
    } else {
        constexpr size_t rem = max_scratch_bytes<Config, Step, Rest...>();
        return cur > rem ? cur : rem;
    }
}

template <class Config, class Step, template <class, class> class Op,
          template <class, class> class... Rest>
__device__ __forceinline__ int dispatch_op(
        int opcode, const Step &g, const int *ins, unsigned char *scratch) {
    if (opcode == Op<Config, Step>::opcode) {
        const int completed = Op<Config, Step>::run(g, ins, scratch);
        return Op<Config, Step>::publishes_barrier ? completed : 0;
    }
    if constexpr (sizeof...(Rest) > 0) {
        return dispatch_op<Config, Step, Rest...>(opcode, g, ins, scratch);
    }
    asm volatile("trap;");
    return 0;
}

}  // namespace pi0_h100
