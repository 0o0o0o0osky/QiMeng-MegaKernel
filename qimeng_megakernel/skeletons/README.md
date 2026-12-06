# Optimization Skeletons

Hardware-agnostic optimization skeletons defining the structured slot workflow for each fusion instruction family and the persistent MegaKernel executor.

## Files

| File | Description |
|---|---|
| `gemv.cuh` | Fused GEMV skeleton (`Y = PostOp(GEMV(PreOp(X), W))`) |
| `gemm.cuh` | Fused GEMM skeleton (`Y = PostOp(GEMM(PreOp(X), W))`) |
| `attention.cuh` | Split-KV decode attention and log-sum-exp reduction skeletons |
| `executor.cuh` | Persistent instruction-queue executor shell |

## Hardware Lowering

When instantiating a model for a target GPU, the hardware-agnostic data-movement, synchronization, and compute slots lower to architecture-specific primitives in `qimeng_megakernel/include/megakernel/`:

| Skeleton | A100 (SM80) | H100 (SM90a) |
|---|---|---|
| `gemv.cuh` | `sm80/gemv.cuh` (`cp.async` + warp dot) | `sm90/bulk_gemv.cuh` (`cp.async.bulk` + `mbarrier` + warp dot) |
| `gemm.cuh` | `common/warp_projection.cuh` (small batch) / `sm80/mma_cpasync.cuh` (`cp.async` + warp `mma.sync`) | `common/warp_projection.cuh` (small batch) / `sm90/wgmma_tma.cuh` (`WGMMA` + 2D TMA) |
| `attention.cuh` | `sm80/attention.cuh`, `common/mb_attention.cuh` | `sm90/attention.cuh`, `common/mb_attention.cuh` |
| `executor.cuh` | `common/executor.cuh`, `common/barrier.cuh` | `common/executor.cuh`, `common/barrier.cuh` |
