#pragma once

#include <cstddef>
#include <cstdint>

// ============================================================================
// megakernel/common/executor.cuh: Hardware-agnostic persistent executor
// primitives: instruction staging, scratchpad sizing, and opcode dispatch.
// ============================================================================

namespace megakernel {

template <int Width, int Fields, int Threads>
__device__ __forceinline__ void stage_instruction_chunk(
        int *local_queue, const int *chunk_src, int count) {
    if ((reinterpret_cast<uintptr_t>(chunk_src) & 15u) == 0u) {
        static_assert(Width % 4 == 0 && Fields % 4 == 0,
                      "Width and Fields must be 16-byte aligned for cp.async.cg");
        constexpr int kSrcVecsPerSlot = Width / 4;
        constexpr int kDstVecsPerSlot = Fields / 4;
        const int4 *src4 = reinterpret_cast<const int4 *>(chunk_src);
        int4 *dst4 = reinterpret_cast<int4 *>(local_queue);
        const int vec_count = count * kDstVecsPerSlot;
        for (int i = threadIdx.x; i < vec_count; i += Threads) {
            const int src_idx = (kDstVecsPerSlot == kSrcVecsPerSlot)
                ? i
                : (i / kDstVecsPerSlot) * kSrcVecsPerSlot + (i % kDstVecsPerSlot);
            const uint32_t smem_addr =
                static_cast<uint32_t>(__cvta_generic_to_shared(dst4 + i));
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                         :: "r"(smem_addr), "l"(src4 + src_idx) : "memory");
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
    } else if constexpr (Fields == Width) {
        const int total_words = count * Width;
        for (int i = threadIdx.x; i < total_words; i += Threads) {
            local_queue[i] = chunk_src[i];
        }
    } else {
        const int total_words = count * Fields;
        for (int i = threadIdx.x; i < total_words; i += Threads) {
            local_queue[i] = chunk_src[(i / Fields) * Width + (i % Fields)];
        }
    }
}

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

}  // namespace megakernel
