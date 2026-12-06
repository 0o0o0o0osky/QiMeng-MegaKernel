#pragma once

#include <cstdint>
#include <cstdio>

#include <megakernel/common/barrier.cuh>

// ============================================================================
// megakernel/sm90/mbarrier.cuh: Hopper (SM90) PTX 8.x async proxy fences and
// CTA-local mbarrier lifecycle helpers (with mandatory mbarrier.inval).
// Extends megakernel/common/barrier.cuh.
// ============================================================================

namespace megakernel {

// Proxy fences for Hopper async proxy <-> generic proxy visibility.
__device__ __forceinline__ void fence_proxy_async_shared_cta() {
    asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
}

__device__ __forceinline__ void fence_proxy_async_global() {
    asm volatile("fence.proxy.async.global;" ::: "memory");
}

// CTA-wide release publish after async global stores (TMA store / cp.async.bulk).
__device__ __forceinline__ void publish_count_after_async_store(
        unsigned *ptr, int count) {
    if (count <= 0) {
        return;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        fence_proxy_async_global();
        asm volatile("red.release.gpu.global.add.u32 [%0], %1;"
                     :: "l"(ptr), "r"(count) : "memory");
    }
}

// ----------------------------------------------------------------------------
// CTA-local mbarrier lifecycle helpers (SM90 PTX 8.x)
// ----------------------------------------------------------------------------

__device__ __forceinline__ void mbarrier_init(uint64_t *mbar, int arrive_count = 1) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;"
                 :: "r"(addr), "r"(arrive_count) : "memory");
}

__device__ __forceinline__ void mbarrier_inval(uint64_t *mbar) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.inval.shared::cta.b64 [%0];" :: "r"(addr) : "memory");
}

__device__ __forceinline__ void mbarrier_expect_tx(uint64_t *mbar, uint32_t tx_bytes) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;"
                 :: "r"(addr), "r"(tx_bytes) : "memory");
}

// Non-uniform-safe mbarrier wait using plain `bra` (never `bra.uni`).
__device__ __forceinline__ void mbarrier_wait_nonuniform(uint64_t *mbar, int phase) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(mbar));
#ifndef NDEBUG
    for (int polls = 0;; ++polls) {
        unsigned done;
        asm volatile(
            "{ .reg .pred p; "
            "mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2; "
            "selp.u32 %0, 1, 0, p; }"
            : "=r"(done) : "r"(addr), "r"(phase) : "memory");
        if (done) {
            return;
        }
        if (polls == 20000000) {
            printf("MK mbarrier timeout on CTA %u (tid %u): phase %d at %p\n",
                   blockIdx.x, threadIdx.x, phase, static_cast<const void *>(mbar));
            asm volatile("trap;");
        }
    }
#else
    asm volatile(
        "{\n"
        ".reg .pred ready;\n"
        "wait_again:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 ready, [%0], %1;\n"
        "@!ready bra wait_again;\n"
        "}\n"
        :: "r"(addr), "r"(phase) : "memory");
#endif
}

// Reusable multi-stage CTA-local mbarrier ring with mandatory invalidation.
template <int Stages>
struct MbarrierArray {
    alignas(8) uint64_t bar[Stages];

    // Leader-only init (caller must ensure __syncthreads() before any other
    // thread calls wait() or inval_leader()).
    __device__ __forceinline__ void init_leader(int arrive_count = 1) {
#pragma unroll
        for (int i = 0; i < Stages; ++i) {
            mbarrier_init(&bar[i], arrive_count);
        }
        fence_proxy_async_shared_cta();
    }

    __device__ __forceinline__ void init(int arrive_count = 1) {
        if (threadIdx.x == 0) {
            init_leader(arrive_count);
        }
        __syncthreads();
    }

    // Leader-only invalidation (caller must ensure __syncthreads() both before
    // and after so all waits completed and next op sees invalidated state).
    __device__ __forceinline__ void inval_leader() {
#pragma unroll
        for (int i = 0; i < Stages; ++i) {
            mbarrier_inval(&bar[i]);
        }
    }

    // Invalidate after the caller has already synchronized CTA threads.
    __device__ __forceinline__ void inval_after_sync() {
        if (threadIdx.x == 0) {
            inval_leader();
        }
    }

    __device__ __forceinline__ void inval() {
        __syncthreads();
        if (threadIdx.x == 0) {
            inval_leader();
        }
        __syncthreads();
    }

    __device__ __forceinline__ uint64_t *ptr(int stage) { return &bar[stage]; }

    __device__ __forceinline__ void expect_tx(int stage, uint32_t tx_bytes) {
        mbarrier_expect_tx(&bar[stage], tx_bytes);
    }

    __device__ __forceinline__ void wait(int stage, int phase) {
        mbarrier_wait_nonuniform(&bar[stage], phase);
    }
};

}  // namespace megakernel
