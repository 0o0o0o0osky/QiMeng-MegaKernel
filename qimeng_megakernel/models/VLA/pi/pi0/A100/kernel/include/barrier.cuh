#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>

// SM80 PTX cross-CTA synchronization primitives.
namespace megakernel {

__device__ __forceinline__ unsigned mk_bar_load_acquire_u32(const unsigned *p) {
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ void acquire_count(const unsigned *ptr, unsigned target) {
    if (target == 0) {
        return;
    }
#ifndef NDEBUG
    int polls = 0;
#endif
    while (true) {
        const unsigned v = mk_bar_load_acquire_u32(ptr);
        if (v >= target) {
            return;
        }
#ifndef NDEBUG
        if (++polls == 20000000) {
            printf("MK barrier timeout on CTA %u (tid %u): expected %u, observed %u at %p\n",
                   blockIdx.x, threadIdx.x, target, v, static_cast<const void *>(ptr));
            asm volatile("trap;");
        }
#endif
    }
}

__device__ __forceinline__ void await_count(const unsigned *ptr, unsigned target) {
    if (target == 0) {
        return;
    }
    if (threadIdx.x == 0) {
        acquire_count(ptr, target);
    }
    __syncthreads();
}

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

}  // namespace megakernel
