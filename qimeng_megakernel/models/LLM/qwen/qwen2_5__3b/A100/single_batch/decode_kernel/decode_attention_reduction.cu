#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include "include/attention/attention_state.cuh"

// ============================================================================
// decode_attention_reduction.cu: Fixed-order warp-shuffle SplitKV reduction
// for Qwen2.5-3B A100 (4 query heads per instruction, 512 threads = 1 thread/elem).
// ============================================================================

namespace qwen25 {

template <class Config, class Step>
struct DecodeAttentionReductionOp {
    static constexpr int opcode = Reduction;
    static constexpr bool publishes_barrier = false;

    static_assert(kAttnReductionSize * kHeadDim == Config::NUM_THREADS,
                  "4 heads * 128 head_dim == 512 threads");

    struct alignas(16) scratchpad {
        unsigned char dummy[16];
    };

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char * /*scratch*/) {
        using namespace attention;

        // Slot 1: Parse + bounds validation + dynamic P=1 skip
        const int layer = ins[1];
        const int head_start = ins[2];
        const int capacity = ins[3];
        const int list_len = ins[4];
        if (unsigned(layer) >= unsigned(kLayers) ||
            unsigned(head_start) >= unsigned(kQueryHeads) ||
            (head_start % kAttnReductionSize) != 0 ||
            capacity <= 0 || capacity > kMaxPartials ||
            list_len <= 0 || list_len > capacity) {
            asm volatile("trap;");
        }
        const int terminal = ins[5 + list_len];
        const int target = ins[6 + list_len];
        const int lse_cols = g.attn_lse_intermediates.cols();
        if (unsigned(terminal) > 1 || unsigned(target) >= unsigned(lse_cols)) {
            asm volatile("trap;");
        }

        const int parts = min(capacity, select_num_partials(g.pos_id + 1));
        if (parts == 1) {
            return 0;
        }
        const int used = (list_len == capacity) ? parts : list_len;
        if (used <= 0 || used > parts) {
            asm volatile("trap;");
        }

        // Slot 2: Wait for all `parts` partials of the 4 query heads in parallel.
        const int tid = threadIdx.x;
        const int lane = tid & 31;
        const int slot = (lane < used) ? ins[5 + lane] : 0;
        if (lane < used && unsigned(slot) >= unsigned(parts)) {
            asm volatile("trap;");
        }
        if (tid < kAttnReductionSize) {
            megakernel::acquire_count(
                g.counter(layer, BARRIER_ROW(Attention), head_start + tid), unsigned(parts));
        }
        __syncthreads();

        // Slot 4 & 5: Fixed-order warp-shuffle LSE/O merge (1 thread per (h, d)).
        sm80_attn::reduce_partials_1elem<kHeadDim, kAttnReductionSize, Config::NUM_THREADS>(
            head_start, used, lse_cols, ins + 5,
            g.attn_lse_intermediates.raw_ptr, g.attn_lse_intermediates.raw_ptr,
            g.attn_out_intermediates.raw_ptr, g.attn_out_intermediates.raw_ptr,
            g.attn_out.raw_ptr, terminal != 0, target);

        // Slot 6: Publish completed Q heads to downstream OProj barrier.
        megakernel::publish_count(
            g.counter(layer, BARRIER_ROW(opcode), 0), kAttnReductionSize);
        return 0;
    }
};

}  // namespace qwen25
