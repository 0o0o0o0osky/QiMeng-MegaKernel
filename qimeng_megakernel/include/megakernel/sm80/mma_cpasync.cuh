#pragma once

#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "include/barrier.cuh"
#include "include/tensor_view.cuh"

// ============================================================================
// mma_cpasync.cuh: Ampere SM80 MMA + cp.async.cg GEMM core
// (1024B-aligned, 128B-swizzled 2-stage SMEM ring <= 160 KiB).
//
// Matches the 2-warpgroup (8-warp, 256-thread) accumulator register layout
// of Hopper WGMMA m64n64k16 so epilogues share the same mapping.
// ============================================================================

namespace qimeng_megakernel::ampere::gemm {

using qimeng_megakernel::ampere::bf16;
using qimeng_megakernel::ampere::cp_async_commit_group;
using qimeng_megakernel::ampere::cp_async_load_2d_swizzle128;
using qimeng_megakernel::ampere::cp_async_wait_group;
using qimeng_megakernel::ampere::TensorDesc2D;
using qimeng_megakernel::ampere::TensorDescTable;

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void *smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void *smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
        : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
        : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
        float &d0, float &d1, float &d2, float &d3,
        const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b0), "r"(b1));
}

// Load [16, 16] A fragment for warp `warp` (0..3) at k-step `ks` (0..3) from
// 128B-swizzled [64, 64] SMEM.
__device__ __forceinline__ void load_a_frag_k16(
        uint32_t (&a)[4], const bf16 *smem_a, int warp, int lane, int ks) {
    const int r_a = warp * 16 + (lane & 15);
    const int ch_a = ks * 2 + (lane >> 4);
    const int phys_a = (r_a << 3) | (ch_a ^ (r_a & 7));
    ldmatrix_x4(a, reinterpret_cast<const uint4 *>(smem_a) + phys_a);
}

// Load [16, 16] B^T fragment (rows `n_base .. n_base+15`, cols `ks*16 .. ks*16+15`)
// into `{b[0..1] (n0), b[2..3] (n0+8)}` from 128B-swizzled [N, 64] SMEM.
__device__ __forceinline__ void load_b_frag_n16_k16(
        uint32_t (&b)[4], const bf16 *smem_b, int lane, int n_base, int ks) {
    const int r_b = n_base + ((lane >> 4) << 3) + (lane & 7);
    const int ch_b = ks * 2 + ((lane >> 3) & 1);
    const int phys_b = (r_b << 3) | (ch_b ^ (r_b & 7));
    ldmatrix_x4(b, reinterpret_cast<const uint4 *>(smem_b) + phys_b);
}

// Every cache line in a register-packed projection is consumed by this CTA.
__device__ __forceinline__ void prefetch_weight_tile(const TensorDesc2D *desc, int row, int rows) {
    const bf16 *src = desc->ptr + size_t(row) * desc->cols;
    for (int offset = int(threadIdx.x) * 64; offset < rows * desc->cols; offset += int(blockDim.x) * 64) {
        asm volatile("prefetch.global.L2 [%0];" :: "l"(src + offset));
    }
}

// A register-packed m16k16 tile stores four BF16 pairs per lane.
__device__ __forceinline__ int mma_a_lane_index(int m_tile, int k_tile, int width, int lane) {
    return (m_tile * (width / 16) + k_tile) * 32 + lane;
}

__device__ __forceinline__ void store_mma_a_pairs(bf16 *x, int row, int col, int width, uint2 value) {
    const int lane = (row % 8) * 4 + (col % 8) / 2;
    const int index = mma_a_lane_index(row / 16, col / 16, width, lane);
    const int pair = 2 * ((col % 16) / 8) + (row % 16) / 8;
    auto *dst = reinterpret_cast<uint32_t *>(x) + index * 4 + pair;
    dst[0] = value.x;
    dst[4] = value.y;
}

template <bool Dual, int Width, int Groups, int WarpFragments>
__device__ __forceinline__ void ae_mma_k32(
        float *g, float *u, const uint32_t (&a)[WarpFragments][4],
        const uint4 (&gb)[Groups], const uint4 (&ub)[Groups], int j, int m) {
#pragma unroll
    for (int n = 0; n < Groups; ++n) {
        const int off = m * Width + n * 4;
        mma_m16n8k16_bf16(g[off], g[off + 1], g[off + 2], g[off + 3],
            a[m], j ? gb[n].z : gb[n].x, j ? gb[n].w : gb[n].y);
        if constexpr (Dual)
            mma_m16n8k16_bf16(u[off], u[off + 1], u[off + 2], u[off + 3],
                a[m], j ? ub[n].z : ub[n].x, j ? ub[n].w : ub[n].y);
    }
}

// Register-packed AE weights contain two K16 fragments per 16-byte lane load.
// The second warp group covers the adjacent K64 slice or the paired projection.
template <bool Dual, bool Pair = false, int Rows = 16, int WarpRows = 1, bool PackedA = false>
__device__ __forceinline__ void ae_projection(
        const TensorDesc2D *x, const TensorDesc2D *gate, const TensorDesc2D *up,
        int row, int col, int k_begin, int k_end, float *g, float *u, float *red, bf16 *second_panel) {
    const int lane = threadIdx.x & 31;
    const int warp = (threadIdx.x >> 5) & 3;
    const int wg = threadIdx.x >> 7;
    static_assert(Rows == 16 || Rows == 32 || Rows == 64);
    constexpr int fragments = Rows / 16;
    static_assert(WarpRows <= fragments && fragments % WarpRows == 0);
    constexpr bool split_k = !Pair;
    constexpr int warp_columns = 4 / WarpRows;
    constexpr int groups = (Pair ? 8 : 4) / warp_columns;
    constexpr int width = groups * 4;
    constexpr int warp_fragments = fragments / WarpRows;
    const int first_m = (warp / warp_columns) * warp_fragments;
    const int first_n = (warp % warp_columns) * groups;
    const size_t tile = size_t(col / 8 + (Pair ? wg * 128 : 0) + first_n) * gate->cols * 8;
    const uint4 *bg = reinterpret_cast<const uint4 *>(gate->ptr + tile) + lane;
    const uint4 *bu = nullptr;
    if constexpr (Dual) bu = reinterpret_cast<const uint4 *>(up->ptr + tile) + lane;
    // The shared activation ring has 16K BF16 elements, including both paired planes.
    constexpr int panel_capacity = 16384 / (Rows * (Pair ? 2 : 1));
    constexpr int kPanelK = Pair && panel_capacity > 256 ? 256 : panel_capacity;
    constexpr int kStep = split_k ? 128 : 64;
    // Packed weights bypass shared memory. Stage the next activation panel
    // in the unused B operand ring while Tensor Cores consume the current one.
    auto stage = [&](bf16 *sa, int first) {
        const int panel_k = min(k_end - first, kPanelK);
        const int tiles = panel_k / 64;
        for (int vec = threadIdx.x; vec < tiles * Rows * 8; vec += blockDim.x) {
            const int tile = vec / (Rows * 8);
            const int r = (vec / 8) % Rows;
            const int c = vec % 8;
            const auto src = x->ptr + size_t(row + r) * x->cols + first + tile * 64 + c * 8;
            const auto dst = sa + (vec - c + (c ^ (r & 7))) * 8;
#pragma unroll
            for (int plane = 0; plane < (Pair ? 2 : 1); ++plane) {
                const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(dst + plane * tiles * Rows * 64));
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"
                    :: "r"(addr), "l"(src + plane * 64 * x->cols) : "memory");
            }
        }
        cp_async_commit_group();
    };
    if constexpr (PackedA && !Pair && Rows == 64) {
        if (k_end - k_begin == 1024) {
            uint4 gates[2][groups], ups[2][groups], activation[2][2][warp_fragments];
            auto preload = [&](int st, int step) {
                const int k32 = k_begin + (step >> 1) * 128 + wg * 64 + (step & 1) * 32;
#pragma unroll
                for (int n = 0; n < groups; ++n) {
                    gates[st][n] = __ldcs(bg + n * gate->cols + k32);
                    if constexpr (Dual) ups[st][n] = __ldcs(bu + n * gate->cols + k32);
                }
#pragma unroll
                for (int j = 0; j < 2; ++j) {
#pragma unroll
                    for (int m = 0; m < warp_fragments; ++m) {
                        const int index = mma_a_lane_index(row / 16 + first_m + m, k32 / 16 + j, x->cols, lane);
                        activation[st][j][m] = __ldg(reinterpret_cast<const uint4 *>(x->ptr) + index);
                    }
                }
            };
            preload(0, 0);
#pragma unroll 4
            for (int step = 0; step < 16; ++step) {
                const int st = step & 1;
                if (step + 1 < 16) preload(st ^ 1, step + 1);
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint32_t a[warp_fragments][4];
#pragma unroll
                    for (int m = 0; m < warp_fragments; ++m) {
                        const uint4 v = activation[st][j][m];
                        a[m][0] = v.x; a[m][1] = v.y; a[m][2] = v.z; a[m][3] = v.w;
                        ae_mma_k32<Dual, width, groups, warp_fragments>(g, u, a, gates[st], ups[st], j, m);
                    }
                }
            }
            k_begin = k_end;
        }
    }
    bf16 *sa = reinterpret_cast<bf16 *>(red);
    bf16 *next = second_panel;
    const bool preload_both = Rows > 16 && k_end - k_begin == 2 * kPanelK;
    if constexpr (!PackedA) {
        if (k_begin < k_end) {
            stage(sa, k_begin);
            if (preload_both) stage(next, k_begin + kPanelK);
        }
    }
    for (int first = k_begin; first < k_end; first += kPanelK) {
        const int panel_k = min(k_end - first, kPanelK);
        const int tiles = panel_k / 64;
        if (!PackedA && (!preload_both || first == k_begin)) {
            cp_async_wait_group<0>();
            __syncthreads();
        }
        if (!PackedA && !preload_both && first + kPanelK < k_end) stage(next, first + kPanelK);
        auto project = [&](int steps) {
#pragma unroll 4
            for (int step = 0; step < steps; ++step) {
                const int k = first + (split_k ? wg * 64 : 0) + step * kStep;
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int k32 = k + h * 32;
                    // Each packed weight vector is consumed once per projection. Stream
                    // it through the cache while activation rows are reused across warps.
                    uint4 gb[groups], ub[groups];
#pragma unroll
                    for (int n = 0; n < groups; ++n) {
                        const int weight_k = n * gate->cols + k32;
                        gb[n] = __ldcs(bg + weight_k);
                        if constexpr (Dual) ub[n] = __ldcs(bu + weight_k);
                    }
#pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        uint32_t a[warp_fragments][4];
#pragma unroll
                        for (int m = 0; m < warp_fragments; ++m) {
                            if constexpr (PackedA) {
                                const int index = mma_a_lane_index(row / 16 + first_m + m, k32 / 16 + j, x->cols, lane);
                                const uint4 frag = __ldg(reinterpret_cast<const uint4 *>(x->ptr) + index);
                                a[m][0] = frag.x; a[m][1] = frag.y; a[m][2] = frag.z; a[m][3] = frag.w;
                            } else {
                                const int tile = (Pair ? wg * tiles : 0) + (k - first) / 64;
                                load_a_frag_k16(a[m], sa + tile * Rows * 64, first_m + m, lane, 2 * h + j);
                            }
                            ae_mma_k32<Dual, width, groups, warp_fragments>(g, u, a, gb, ub, j, m);
                        }
                    }
                }
            }
        };
        if (panel_k == kPanelK)
            project(kPanelK / kStep);
        else
            project((panel_k - (split_k ? wg * 64 : 0) + kStep - 1) / kStep);
        bf16 *previous = sa;
        sa = next;
        next = previous;
    }
    __syncthreads();
    if constexpr (Rows == 16) {
        const int t = threadIdx.x & 127;
        if (wg) {
#pragma unroll
            for (int i = 0; i < width * fragments; ++i) {
                red[i * 128 + t] = g[i];
                if constexpr (Dual) red[(width * fragments + i) * 128 + t] = u[i];
            }
        }
        __syncthreads();
        if (!wg) {
#pragma unroll
            for (int i = 0; i < width * fragments; ++i) {
                g[i] += red[i * 128 + t];
                if constexpr (Dual) u[i] += red[(width * fragments + i) * 128 + t];
            }
        }
    } else {
        // Exchange warp tiles into the row-major register order of the epilogue.
        constexpr int columns = Pair ? 8 : 4;
        constexpr int partition = fragments * columns * 32;
        auto store = [&](const float *acc, float4 *vectors) {
#pragma unroll
            for (int m = 0; m < warp_fragments; ++m) {
#pragma unroll
                for (int n = 0; n < groups; ++n) {
                    const int off = m * width + 4 * n;
                    const int index = ((first_m + m) * columns + first_n + n) * 32 + lane;
                    vectors[wg * partition + index] =
                        make_float4(acc[off], acc[off + 1], acc[off + 2], acc[off + 3]);
                }
            }
        };
        auto load = [&](float *acc, const float4 *vectors) {
            if (!wg && warp < fragments) {
#pragma unroll
                for (int n = 0; n < columns; ++n) {
                    const int index = (warp * columns + n) * 32 + lane;
                    float4 v = vectors[index];
                    const float4 hi = vectors[partition + index];
                    v.x += hi.x;
                    v.y += hi.y;
                    v.z += hi.z;
                    v.w += hi.w;
                    acc[4 * n] = v.x;
                    acc[4 * n + 1] = v.y;
                    acc[4 * n + 2] = v.z;
                    acc[4 * n + 3] = v.w;
                }
            }
        };
        auto *vectors = reinterpret_cast<float4 *>(red);
        store(g, vectors);
        if constexpr (Dual) store(u, vectors + 2 * partition);
        __syncthreads();
        load(g, vectors);
        if constexpr (Dual) load(u, vectors + 2 * partition);
    }
}

// Each warp accumulates a WarpM x WarpN tile across all K panels. The
// epilogue can consume this layout directly or exchange fragments in shared memory.
template <int WarpM, int WarpN, int Cols = 128>
struct DenseWarpTile {
    static constexpr int kWarpM = WarpM;
    static constexpr int kWarpN = WarpN;
    static constexpr int kCols = Cols;
    static constexpr int kRows = 8 * WarpM * WarpN / Cols;
    static_assert(Cols == 32 || Cols == 64 || Cols == 128);
    static_assert(WarpM % 16 == 0 && WarpN % 16 == 0 && 64 % WarpM == 0 && 64 % WarpN == 0);
    static_assert(kRows == 64 || (Cols == 128 && (kRows == 16 || kRows == 128)));
    static constexpr int kWarpCols = Cols / WarpN;

    template <bool Partial = false, bool Dual = false>
    __device__ static __forceinline__ void accumulate(
            const bf16 (&a_tile)[2][64 * 64], const bf16 (&b_tile)[2][64 * 64],
            float (&lo)[32], float (&hi)[32], int valid_rows = 128,
            const bf16 (*up_tile)[64 * 64] = nullptr, float *up_lo = nullptr, float *up_hi = nullptr) {
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int row = (warp / kWarpCols) * WarpM;
        const int col = (warp % kWarpCols) * WarpN;
        if constexpr (Partial) {
            if (row >= valid_rows) return;
        }
        const bf16 *a = a_tile[row / 64];
        const bf16 *b = b_tile[col / 64];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            uint32_t af[2][4], bf[WarpN / 16][4], uf[WarpN / 16][4];
#pragma unroll
            for (int n = 0; n < WarpN / 16; ++n)
                load_b_frag_n16_k16(bf[n], b, lane, col % 64 + n * 16, k);
            if constexpr (Dual) {
#pragma unroll
                for (int n = 0; n < WarpN / 16; ++n)
                    load_b_frag_n16_k16(uf[n], up_tile[col / 64], lane, col % 64 + n * 16, k);
            }
            load_a_frag_k16(af[0], a, (row % 64) / 16, lane, k);
#pragma unroll
            for (int m = 0; m < WarpM / 16; ++m) {
                if constexpr (Partial) {
                    if (row + m * 16 >= valid_rows) break;
                }
                if (m + 1 < WarpM / 16)
                    load_a_frag_k16(af[(m + 1) & 1], a, (row % 64) / 16 + m + 1, lane, k);
#pragma unroll
                for (int n = 0; n < WarpN / 16; ++n) {
                    constexpr int groups = WarpN / 16;
                    const int offset = (m * groups + n) * 8;
                    float *v = (offset < 32 ? lo : hi) + offset % 32;
                    const auto &frag = af[m & 1];
                    mma_m16n8k16_bf16(v[0], v[1], v[2], v[3], frag, bf[n][0], bf[n][1]);
                    mma_m16n8k16_bf16(v[4], v[5], v[6], v[7], frag, bf[n][2], bf[n][3]);
                    if constexpr (Dual) {
                        float *u = (offset < 32 ? up_lo : up_hi) + offset % 32;
                        mma_m16n8k16_bf16(u[0], u[1], u[2], u[3], frag, uf[n][0], uf[n][1]);
                        mma_m16n8k16_bf16(u[4], u[5], u[6], u[7], frag, uf[n][2], uf[n][3]);
                    }
                }
            }
        }
    }

    __device__ static __forceinline__ void to_epilogue(
            float4 *scratch, float (&lo)[32], float (&hi)[32]) {
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        // Each shared vector holds one lane of one m16n8 accumulator.
        // The caller synchronizes before reusing operand storage.
#pragma unroll
        for (int m = 0; m < WarpM / 16; ++m) {
#pragma unroll
            for (int n = 0; n < WarpN / 8; ++n) {
                const int offset = (m * (WarpN / 8) + n) * 4;
                const float *v = (offset < 32 ? lo : hi) + offset % 32;
                const int row = (warp / kWarpCols) * (WarpM / 16) + m;
                const int col = (warp % kWarpCols) * (WarpN / 8) + n;
                scratch[(row * (Cols / 8) + col) * 32 + lane] = make_float4(v[0], v[1], v[2], v[3]);
            }
        }
        __syncthreads();
        constexpr int n_load = (kRows == 64 && Cols == 128) ? 8 : Cols / 8;
#pragma unroll
        for (int n = 0; n < n_load; ++n) {
            const int row = kRows == 64 && Cols == 128 ? warp % 4 : warp;
            const int col = kRows == 64 && Cols == 128 ? (warp / 4) * 8 + n : n;
            const float4 v = row < kRows / 16
                ? scratch[(row * (Cols / 8) + col) * 32 + lane] : make_float4(0, 0, 0, 0);
            float *dst = (n < 8 ? lo : hi) + (n % 8) * 4;
            dst[0] = v.x;
            dst[1] = v.y;
            dst[2] = v.z;
            dst[3] = v.w;
        }
    }
};

// Stage the activation panel in stripes of up to 32 rows. K bounds are checked
// once by the caller. Each lane advances its source by 64 bf16 per step.
template <int Rows = 128>
struct DenseTileSource {
    static constexpr int kStripes = (Rows + 31) / 32;
    const bf16 *src[kStripes];
    int bytes[kStripes];
    int dst_vec;

    __device__ __forceinline__ DenseTileSource(const TensorDesc2D *d, int row, int k) {
        const int r = threadIdx.x >> 3;
        const int c = threadIdx.x & 7;
        dst_vec = r * 8 + (c ^ (r & 7));
#pragma unroll
        for (int i = 0; i < kStripes; ++i) {
            const int gr = row + r + i * 32;
            const bool valid = unsigned(gr) < unsigned(d->rows);
            src[i] = d->ptr + (valid ? size_t(gr) * d->cols : 0) + k + c * 8;
            bytes[i] = valid ? 16 : 0;
        }
    }

    __device__ __forceinline__ void copy(bf16 (&dst)[2][64 * 64], int offset) const {
        if constexpr (Rows < 32) {
            if (threadIdx.x >= Rows * 8) return;
        }
#pragma unroll
        for (int i = 0; i < kStripes; ++i) {
            const bf16 *segment = dst[i / 2] + (dst_vec + (i % 2) * 256) * 8;
            const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(segment));
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16, %2;"
                :: "r"(addr), "l"(src[i] + offset), "r"(bytes[i]) : "memory");
        }
    }
};

// Packed B uses [N/128, K/64, 128, 64]. Each 64- or 128-column
// projection fits within one 128-column block and starts on a K64 boundary.
template <int Cols = 128>
struct DenseWeightSource {
    const bf16 *src;
    int row_stride, k_stride, dst_vec;

    __device__ __forceinline__ DenseWeightSource(const TensorDesc2D *d, int row, int k) {
        const int r = threadIdx.x >> 3;
        const int c = threadIdx.x & 7;
        const bool tiled = d->tile_packed;
        row_stride = tiled ? 64 : d->cols;
        k_stride = tiled ? 128 : 1;
        const size_t row_offset = tiled
            ? size_t(row / 128 * 128) * d->cols + (row % 128) * 64
            : size_t(row) * d->cols;
        src = d->ptr + row_offset + k * k_stride + r * row_stride + c * 8;
        dst_vec = r * 8 + (c ^ (r & 7));
    }

    __device__ __forceinline__ void copy(bf16 (&dst)[2][64 * 64], int offset) const {
#pragma unroll
        for (int i = 0; i < Cols / 32; ++i) {
            auto ptr = dst[i / 2] + (dst_vec + (i % 2) * 256) * 8;
            const unsigned addr = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
            asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;"
                :: "r"(addr), "l"(src + i * 32 * row_stride + offset * k_stride) : "memory");
        }
    }
};

template <class Copy, class Compute>
__device__ __forceinline__ void run_dense_k64(int tiles, Copy copy, Compute compute) {
    copy(0, 0);
    for (int i = 0; i < tiles; ++i) {
        const int stage = i & 1;
        cp_async_wait_group<0>();
        __syncthreads();
        if (i + 1 < tiles) copy(stage ^ 1, (i + 1) * 64);
        compute(stage);
    }
    __syncthreads();
}

template <int Stages = 2, int TileK = 64>
struct alignas(1024) MmaUnifiedScratch {
    static_assert(Stages == 2, "SM80 ring uses 2 stages to fit <= 160 KiB");
    static_assert(TileK == 64, "128B swizzle MMA core expects TileK == 64 bf16");

    static constexpr int kTileK = TileK;

    alignas(1024) bf16 smem_a[Stages][2][64 * TileK];  // 32 KiB
    alignas(1024) bf16 smem_b[Stages][2][64 * TileK];  // 32 KiB
    alignas(128) float s_scale[128];
    alignas(128) float s_mu[128];
    alignas(128) float s_vec0[128];
    alignas(128) float s_vec1[128];
};

__device__ __forceinline__ bool dense_bounds(
        const TensorDesc2D *a, const TensorDesc2D *b0, const TensorDesc2D *b1,
        int b_row, int begin, int end, int cols) {
    return ((end - begin) & 63) == 0 && end <= a->cols && end <= b0->cols &&
           b_row + cols <= b0->rows &&
           (b1 == nullptr || (end <= b1->cols && b_row + cols <= b1->rows));
}

template <class WarpTile, bool Dual = false>
__device__ __forceinline__ void run_dense_gemm(
        bf16 (&smem_a)[2][2][64 * 64], bf16 (&smem_b0)[2][2][64 * 64],
        bf16 (*smem_b1)[2][64 * 64],
        const TensorDesc2D *desc_a, const TensorDesc2D *desc_b0,
        const TensorDesc2D *desc_b1, int a_row, int b_row, int k_begin, int k_iters,
        float (&g0)[32], float (&g1)[32], float *u0, float *u1,
        int valid_rows, bool allow_warp_epilogue) {
    DenseTileSource<WarpTile::kRows> a(desc_a, a_row, k_begin);
    DenseWeightSource<WarpTile::kCols> b0(desc_b0, b_row, k_begin);
    DenseWeightSource<WarpTile::kCols> b1(Dual ? desc_b1 : desc_b0, b_row, k_begin);
    auto copy = [&](int st, int offset) {
        a.copy(smem_a[st], offset);
        b0.copy(smem_b0[st], offset);
        if constexpr (Dual) b1.copy(smem_b1[st], offset);
        cp_async_commit_group();
    };
    auto project = [&]<bool Partial>() {
        run_dense_k64(k_iters, copy, [&](int st) {
            if constexpr (Dual) {
                WarpTile::template accumulate<Partial, true>(
                    smem_a[st], smem_b0[st], g0, g1, valid_rows, smem_b1[st], u0, u1);
            } else {
                WarpTile::template accumulate<Partial>(
                    smem_a[st], smem_b0[st], g0, g1, valid_rows);
            }
        });
    };
    if ((WarpTile::kRows > 16 || !Dual) && valid_rows < WarpTile::kRows) {
        project.template operator()<true>();
    } else {
        project.template operator()<false>();
    }
    if (allow_warp_epilogue) return;
    auto *exchange = reinterpret_cast<float4 *>(&smem_a[0][0][0]);
    WarpTile::to_epilogue(exchange, g0, g1);
    if constexpr (Dual) {
        __syncthreads();  // All gate fragments must be read before the up exchange.
        float (&u0_ref)[32] = *reinterpret_cast<float (*)[32]>(u0);
        float (&u1_ref)[32] = *reinterpret_cast<float (*)[32]>(u1);
        WarpTile::to_epilogue(exchange, u0_ref, u1_ref);
    }
}

template <int Stages = 2, bool RegisterPacked = false, class Tile = DenseWarpTile<64, 32>,
          int Rows = 16, bool PackedA = false>
__device__ __forceinline__ void mma_cpasync_gemm_unified(
        MmaUnifiedScratch<Stages, 64> &s,
        const TensorDesc2D *desc_a,
        const TensorDesc2D *desc_b,
        int a_row, int b_row, int k_begin, int k_end,
        int tile_mode,
        float (&acc0)[32], float (&acc1)[32], int valid_rows = 128) {
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        acc0[i] = 0.0f;
        acc1[i] = 0.0f;
    }

    if constexpr (RegisterPacked) {
        if (tile_mode == 5 || tile_mode == 7) {
            ae_projection<false, true, Rows>(desc_a, desc_b, nullptr, a_row, b_row, k_begin, k_end, acc0, nullptr,
                reinterpret_cast<float *>(s.smem_a[0][0]), s.smem_b[0][0]);
        } else {
            ae_projection<false, false, Rows, 1, PackedA && Rows >= 32>(desc_a, desc_b, nullptr, a_row, b_row, k_begin, k_end, acc0, nullptr,
                reinterpret_cast<float *>(s.smem_a[0][0]), s.smem_b[0][0]);
        }
        return;
    } else {
        const int k_iters = (k_end - k_begin + 63) / 64;
        if (k_iters <= 0) return;

        const int dense_columns = tile_mode == 4 ? 32 : 128;
        if (!dense_bounds(desc_a, desc_b, nullptr, b_row, k_begin, k_end, dense_columns)) {
            asm volatile("trap;");
            return;
        }
        static_assert(sizeof(s.smem_a) + sizeof(s.smem_b) >= 128 * 128 * sizeof(float));
        if (tile_mode == 0 && valid_rows <= 16)
            run_dense_gemm<DenseWarpTile<16, 16>>(s.smem_a, s.smem_b, nullptr, desc_a, desc_b, nullptr, a_row, b_row, k_begin, k_iters, acc0, acc1, nullptr, nullptr, valid_rows, false);
        else if (tile_mode == 0)
            run_dense_gemm<Tile>(s.smem_a, s.smem_b, nullptr, desc_a, desc_b, nullptr, a_row, b_row, k_begin, k_iters, acc0, acc1, nullptr, nullptr, valid_rows, false);
        else if (tile_mode == 2)
            run_dense_gemm<DenseWarpTile<32, 32>>(s.smem_a, s.smem_b, nullptr, desc_a, desc_b, nullptr, a_row, b_row, k_begin, k_iters, acc0, acc1, nullptr, nullptr, valid_rows, false);
        else
            run_dense_gemm<DenseWarpTile<16, 16, 32>>(s.smem_a, s.smem_b, nullptr, desc_a, desc_b, nullptr, a_row, b_row, k_begin, k_iters, acc0, acc1, nullptr, nullptr, valid_rows, false);
    }
}

template <int Stages = 2, int TileK = 64>
struct alignas(1024) MmaDual128Scratch {
    static_assert(Stages == 2, "SM80 dual-B ring uses 2 stages to fit <= 160 KiB");
    static_assert(TileK == 64, "128B swizzle MMA core expects TileK == 64 bf16");

    static constexpr int kTileK = TileK;

    alignas(1024) bf16 smem_a[Stages][2][64 * TileK];   // 32 KiB
    alignas(1024) bf16 smem_b0[Stages][2][64 * TileK];  // 32 KiB
    alignas(1024) bf16 smem_b1[Stages][2][64 * TileK];  // 32 KiB
    alignas(128) float s_scale[128];
};

__device__ __forceinline__ bool dense_dual_bounds(const TensorDesc2D *a, const TensorDesc2D *gate,
        const TensorDesc2D *up, int row, int begin, int end) {
    return dense_bounds(a, gate, up, row, begin, end, 128);
}

template <int Stages = 2, bool RegisterPacked = false, class Tile = DenseWarpTile<64, 32>,
          int Rows = 16, bool PackedA = false>
__device__ __forceinline__ void mma_cpasync_dual_b_unified(
        MmaDual128Scratch<Stages, 64> &s,
        const TensorDesc2D *desc_a,
        const TensorDesc2D *desc_b0,
        const TensorDesc2D *desc_b1,
        int a_row, int b_row, int k_begin, int k_end,
        int dual_mode,
        float (&g0)[32], float (&g1)[32],
        float (&u0)[32], float (&u1)[32], int valid_rows = 128, bool allow_warp_epilogue = false) {
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        g0[i] = 0.0f;
        g1[i] = 0.0f;
        u0[i] = 0.0f;
        u1[i] = 0.0f;
    }

    if constexpr (RegisterPacked) {
        ae_projection<true, false, Rows, 1, PackedA && Rows >= 32>(desc_a, desc_b0, desc_b1, a_row, b_row, k_begin, k_end, g0, u0,
            reinterpret_cast<float *>(s.smem_a[0][0]), s.smem_b0[0][0]);
        return;
    } else {
        const int k_iters = (k_end - k_begin + 63) / 64;
        if (k_iters <= 0) return;

        if (dual_mode != 0 || !dense_dual_bounds(desc_a, desc_b0, desc_b1, b_row, k_begin, k_end)) {
            asm volatile("trap;");
            return;
        }
        static_assert(sizeof(s.smem_a) + sizeof(s.smem_b0) >= 128 * 128 * sizeof(float));
        if (valid_rows <= 16)
            run_dense_gemm<DenseWarpTile<16, 16>, true>(s.smem_a, s.smem_b0, s.smem_b1, desc_a, desc_b0, desc_b1, a_row, b_row, k_begin, k_iters, g0, g1, u0, u1, valid_rows, allow_warp_epilogue);
        else
            run_dense_gemm<Tile, true>(s.smem_a, s.smem_b0, s.smem_b1, desc_a, desc_b0, desc_b1, a_row, b_row, k_begin, k_iters, g0, g1, u0, u1, valid_rows, allow_warp_epilogue);
    }
}

}  // namespace qimeng_megakernel::ampere::gemm
