#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>

// ============================================================================
// megakernel/common/barrier.cuh: Cross-SM GPU global-memory barrier primitives
// and double-buffered Bar[2] clearing helpers shared across A100 (SM80) and
// H100 (SM90) persistent MegaKernels.
// ============================================================================

namespace megakernel {

__device__ __forceinline__ unsigned mk_bar_load_relaxed_u32(const unsigned *p) {
    unsigned v;
    asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ unsigned mk_bar_load_acquire_u32(const unsigned *p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p)
                 : "memory");
    return v;
}

// Per-lane or leader acquire on an unsigned scheduler counter with an upfront
// acquire fast path for already-ready counters, relaxed polling with nanosleep
// backoff while waiting, acquire confirmation, and debug timeout trap.
__device__ __forceinline__ void acquire_count(const unsigned *ptr, unsigned target) {
    if (target == 0) {
        return;
    }
    if (mk_bar_load_acquire_u32(ptr) >= target) {
        return;
    }
#if !defined(NDEBUG) || defined(MK_BARRIER_WATCHDOG)
    int polls = 0;
#endif
    while (true) {
        asm volatile("nanosleep.u32 32;");
        unsigned v = mk_bar_load_relaxed_u32(ptr);
        if (v >= target) {
            v = mk_bar_load_acquire_u32(ptr);
            if (v >= target) {
                return;
            }
        }
#if !defined(NDEBUG) || defined(MK_BARRIER_WATCHDOG)
        if (++polls == 20000000) {
            printf("MK barrier timeout on CTA %u (tid %u): expected %u, observed %u at %p\n",
                   blockIdx.x, threadIdx.x, target, v, static_cast<const void *>(ptr));
            asm volatile("trap;");
        }
#endif
    }
}

// CTA-wide wait: thread 0 acquires, then `__syncthreads()` propagates ordering
// to every thread in the CTA.
__device__ __forceinline__ void await_count(const unsigned *ptr, unsigned target) {
    if (target == 0) {
        return;
    }
    if (threadIdx.x == 0) {
        acquire_count(ptr, target);
    }
    __syncthreads();
}

// CTA-wide release publish after generic global stores (`st.global`).
__device__ __forceinline__ void publish_count(unsigned *ptr, int count) {
    if (count <= 0) {
        return;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        asm volatile("red.release.gpu.global.add.u32 [%0], %1;"
                     :: "l"(ptr), "r"(count) : "memory");
    }
}

// Release publish by a single lane without CTA barrier (after the CTA has
// already synchronized its stores).
__device__ __forceinline__ void publish_count_lane(unsigned *ptr, int count) {
    asm volatile("red.release.gpu.global.add.u32 [%0], %1;"
                 :: "l"(ptr), "r"(count) : "memory");
}

// Double-buffered Bar[2] parallel clearing helper.
__device__ __forceinline__ void clear_next_barrier_bank(
        unsigned *bar_base, size_t bank_words, int cur_parity, int sm_count) {
    unsigned *next = bar_base + size_t(cur_parity ^ 1) * bank_words;
    const size_t begin = size_t(blockIdx.x) * bank_words / size_t(sm_count);
    const size_t end = size_t(blockIdx.x + 1) * bank_words / size_t(sm_count);
    for (size_t i = begin + threadIdx.x; i < end; i += blockDim.x) {
        next[i] = 0u;
    }
}

}  // namespace megakernel
