#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "../globals.cuh"
#include "../include/barrier.cuh"
#include "../include/gemm/mma_cpasync.cuh"

namespace pi0_a100 {

// Gemma and the action expert share the activation tile between gate and up.
template <class Config, class Step>
struct MmaDualGemmOp {
    static constexpr int opcode = Opcode::MmaDualGemm;
    static constexpr bool publishes_barrier = false;
    static constexpr int kStages = 2;

    using scratchpad = qimeng_megakernel::ampere::gemm::MmaDual128Scratch<kStages, 64>;

    static_assert(sizeof(scratchpad) <= size_t(Config::DYNAMIC_SHARED_MEMORY) - 1024,
                  "MmaDualGemmOp scratchpad exceeds DYNAMIC_SHARED_MEMORY");

    static __device__ __forceinline__ float geglu(float gate, float up, float scale) {
        const float x = gate * scale;
        const float z = 1.5957691216f * (x + 0.044715f * x * x * x);
        return (up * scale) * (x / (1.0f + __expf(-z)));
    }

    static __device__ __forceinline__ int run(
            const Step &g, const int *ins, unsigned char *scratch) {
        const int mode = ins[11] & 3;
        const bool packed = g.desc_table.get(ins[2])->register_packed;
        switch (mode) {
            case 0: return run_tile<0>(g, ins, scratch);
            case 1:
                if (!packed) { asm volatile("trap;"); return 0; }
                if (ins[12] <= 32) return run_tile<1, true, 32>(g, ins, scratch);
                return run_tile<1, true, 64>(g, ins, scratch);
            case 2:
                if constexpr (!Config::PACKED_AE_ACTIVATIONS) {
                    if (packed) return run_tile<2, true>(g, ins, scratch);
                }
                asm volatile("trap;");
                return 0;
            default:
                asm volatile("trap;");
                return 0;
        }
    }

    template <int Mode, bool RegisterPacked = false, int Rows = 16>
    static __device__ __noinline__ int run_tile(
            const Step &g, const int *ins, unsigned char *scratch) {
        using qimeng_megakernel::ampere::bf16;
        using qimeng_megakernel::ampere::TensorDesc2D;
        using qimeng_megakernel::ampere::gemm::mma_cpasync_dual_b_unified;

        // Slot 1: Parse
        const int desc_a_id  = ins[1];
        const int desc_b0_id = ins[2];
        const int desc_b1_id = ins[3];
        const int a_row      = ins[4];
        const int b_row      = ins[5];
        const int k_begin    = ins[6];
        const int k_end      = ins[7];
        const int out_buf    = ins[8];
        const int out_row    = ins[9];
        const int out_col    = ins[10];
        const int mode_flags = ins[11];
        const int dep_id     = ins[13];
        const int dep_exp    = ins[14];
        const int pub_id     = ins[15];

        constexpr int dual_mode = Mode;
        const int norm_sel  = (mode_flags >> 2) & 63;
        const int is_ae     = (mode_flags >> 8) & 1;

        const TensorDesc2D *desc_a  = g.desc_table.get(desc_a_id);
        const TensorDesc2D *desc_b0 = g.desc_table.get(desc_b0_id);
        const TensorDesc2D *desc_b1 = g.desc_table.get(desc_b1_id);

        if constexpr (RegisterPacked) {
            qimeng_megakernel::ampere::gemm::prefetch_weight_tile(desc_b0, b_row, 32);
            qimeng_megakernel::ampere::gemm::prefetch_weight_tile(desc_b1, b_row, 32);
        }

        // Slot 2: Wait
        if (dep_exp > 0) {
            megakernel::await_count(g.counter(dep_id), unsigned(dep_exp));
        }

        auto &sp = *reinterpret_cast<scratchpad *>(scratch);
        const int tid = threadIdx.x;
        constexpr bool narrow = dual_mode == 2;
        constexpr int tile_m = RegisterPacked ? Rows : 128;

        // Slot 3: Pre-Fusion (load or reduce RMS row scale into SMEM)
        if (tid < tile_m) {
            if (is_ae) {
                sp.s_scale[tid] = g.ae_rms_factor[size_t(norm_sel) * 64 + a_row + tid];
            } else {
                sp.s_scale[tid] = load_gemma_rms_scale(g, norm_sel, a_row + tid);
            }
        }
        __syncthreads();

        // Slot 4: Dual-B SM80 MMA Core
        float g_acc0[32];
        float g_acc1[32];
        float u_acc0[32];
        float u_acc1[32];
        const int valid_rows = Mode == 0 ? g.gemma_seq - a_row : 128;
        const bool allow_warp_epilogue = Mode == 0 && out_buf == OUT_GEMMA_UP_BUF &&
                                         !is_ae && ins[12] == 0 && valid_rows > 16 && k_end > k_begin &&
            qimeng_megakernel::ampere::gemm::dense_dual_bounds(desc_a, desc_b0, desc_b1, b_row, k_begin, k_end);
        mma_cpasync_dual_b_unified<kStages, RegisterPacked, DenseGemmWarpTile, Rows, Config::PACKED_AE_ACTIVATIONS>(
            sp, desc_a, desc_b0, desc_b1, a_row, b_row, k_begin, k_end, dual_mode,
            g_acc0, g_acc1, u_acc0, u_acc1, valid_rows, allow_warp_epilogue);

        // Slot 5: Fused RMS scale + GeLU(gate) * up -> BF16 store
        const int max_r = (ins[12] > 0) ? ins[12] : 128;
        const int wg_id = tid >> 7;
        const bool active_wg = (dual_mode == 0) ? (wg_id < 2) : (wg_id == 0);
        if (allow_warp_epilogue) {
            using Tile = DenseGemmWarpTile;
            const int warp = tid >> 5;
            const int lane = tid & 31;
            const int row = (warp / Tile::kWarpCols) * Tile::kWarpM + (lane >> 2);
            const int col = (warp % Tile::kWarpCols) * Tile::kWarpN + (lane & 3) * 2;
#pragma unroll
            for (int m = 0; m < Tile::kWarpM / 16; ++m) {
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int r = row + 16 * m + 8 * half;
                    const float sc = sp.s_scale[r];
                    bf16 *dst = g.gemma_up_buf + size_t(out_row + r) * Config::ENC_MLP_WIDTH + out_col + col;
#pragma unroll
                    for (int n = 0; n < Tile::kWarpN / 8; ++n) {
                        const int offset = (m * (Tile::kWarpN / 8) + n) * 4 + 2 * half;
                        const float *gate = (offset < 32 ? g_acc0 : g_acc1) + offset % 32;
                        const float *up = (offset < 32 ? u_acc0 : u_acc1) + offset % 32;
                        const auto result = __floats2bfloat162_rn(
                            geglu(gate[0], up[0], sc), geglu(gate[1], up[1], sc));
                        *reinterpret_cast<__nv_bfloat162 *>(dst + n * 8) = result;
                    }
                }
            }
        } else if (active_wg) {
            const int tid_wg = tid & 127;
            const int warp = tid_wg >> 5;
            const int lane = tid_wg & 31;
            const int lr0 = (dual_mode == 0 ? wg_id * 64 : 0) + (narrow ? 0 : warp * 16) + (lane >> 2);
            const int lr1 = lr0 + 8;
            const bool w0 = (lr0 < max_r);
            const bool w1 = (lr1 < max_r);
            if (w0 || w1) {
                const int r0 = out_row + lr0;
                const int r1 = out_row + lr1;
                const int c_off = (lane & 3) * 2;
                const float sc0 = sp.s_scale[lr0];
                const float sc1 = sp.s_scale[lr1];

                bf16 *base = (out_buf == OUT_GEMMA_UP_BUF) ? g.gemma_up_buf : g.ae_ffn_buf;
                const int out_stride = (out_buf == OUT_GEMMA_UP_BUF) ? Config::ENC_MLP_WIDTH : Config::DEC_K_SPLIT;
                bf16 *dst0 = base + size_t(r0) * out_stride;
                bf16 *dst1 = base + size_t(r1) * out_stride;

                const int n_groups = narrow ? 1 : (dual_mode == 0) ? 8 : 4;
                auto emit_half = [&](const float (&ga)[32], const float (&ua)[32], int col_base) {
#pragma unroll
                    for (int g_i = 0; g_i < 8; ++g_i) {
                        if (g_i >= n_groups) break;
                        const int c = col_base + g_i * 8 + c_off;

                        if (w0) {
                            const float y00 = geglu(ga[4 * g_i + 0], ua[4 * g_i + 0], sc0);
                            const float y01 = geglu(ga[4 * g_i + 1], ua[4 * g_i + 1], sc0);
                            *reinterpret_cast<__nv_bfloat162 *>(dst0 + c) = __floats2bfloat162_rn(y00, y01);
                        }
                        if (w1) {
                            const float y10 = geglu(ga[4 * g_i + 2], ua[4 * g_i + 2], sc1);
                            const float y11 = geglu(ga[4 * g_i + 3], ua[4 * g_i + 3], sc1);
                            *reinterpret_cast<__nv_bfloat162 *>(dst1 + c) = __floats2bfloat162_rn(y10, y11);
                        }
                    }
                };
                emit_half(g_acc0, u_acc0, out_col + (narrow ? warp * 8 : 0));
                if (dual_mode == 0) {
                    emit_half(g_acc1, u_acc1, out_col + 64);
                }
            }
        }

        // Slot 6: Publish (always sync CTA before scratchpad reuse)
        if (pub_id >= 0) {
            megakernel::publish_count(g.counter(pub_id), 1);
        } else {
            __syncthreads();
        }
        return 0;
    }
};

}  // namespace pi0_a100
