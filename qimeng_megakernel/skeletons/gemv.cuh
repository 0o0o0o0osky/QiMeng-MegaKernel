#pragma once

// Hardware-agnostic optimization skeleton for a fused GEMV instruction.
//
// Instruction abstraction:
//   Y = PostOp( GEMV( PreOp(X), W ) )
//
// Structured slots:
//   1. Parse instruction and bounds
//   2. Prefetch dependency-free first weight tile
//   3. Wait on global inter-SM dependency counter
//   4. Pre-fusion on activation X (e.g., RMSNorm)
//   5. Double-buffered GEMV pipeline across output tiles
//   6. Post-fusion and store (e.g., RoPE, SiLU, residual add, KV-cache write)
//   7. Publish completion through global counter
//
// Concrete builds lower async_load / async_wait and GEMV to target-GPU
// primitives (e.g., cp.async on SM80 or cp.async.bulk + mbarrier on SM90).

template <class Globals, class SmemLayout>
__device__ __forceinline__ void fused_gemv_skeleton(
    Globals &g,
    SmemLayout &smem) {
    // 1. Parse instruction.
    // Decode layer id, output tile range, operand offsets, and global-counter
    // slots from the statically scheduled instruction stream.
    ParsedInstruction inst = parse_instruction(smem.instruction);
    const int num_tiles = inst.tile_end - inst.tile_begin;

    // 2. Prefetch the first weight tile.
    // W_tile_0 does not depend on the upstream activation value, so it can be
    // staged into shared memory before waiting on the global dependency counter.
    if (num_tiles > 0) {
        async_load(g.W, inst.tile_begin, smem.W_stage[0]);
        async_fence();
    }
    __syncthreads();

    // 3. Wait on global inter-SM dependency counter.
    // Enforces that the upstream activation consumed by this instruction is
    // visible in global memory.
    wait_global_counter(
        g.global_counters,
        inst.wait_counter,
        inst.expected_count);
    __threadfence();
    __syncthreads();

    // 4. Pre-fusion on activation X.
    // Example: X_pre = RMSNorm(X), kept in shared memory or registers.
    PreOp(g.X, inst, smem.X_pre);
    __syncthreads();

    // 5. Double-buffered GEMV pipeline (zero-based local stage indexing).
    for (int step = 0; step < num_tiles; ++step) {
        const int tile = inst.tile_begin + step;
        const int curr = step & 1;
        const int next = (step + 1) & 1;

        // Issue next weight tile while computing the current tile.
        if (step + 1 < num_tiles) {
            async_load(g.W, tile + 1, smem.W_stage[next]);
            async_fence();
        }

        // Wait for the current weight tile before reading shared memory.
        async_wait_stage(curr);
        __syncthreads();

        // Core GEMV in FP32 accumulators:
        //   acc[row] = sum_k X_pre[k] * W_stage[curr][row, k]
        GEMV(smem.X_pre, smem.W_stage[curr], smem.acc);
        __syncthreads();

        // 6. Post-fusion and store.
        // Examples: RoPE, activation, residual add, KV-cache append, or
        // intermediate buffer write.
        PostOpAndStore(smem.acc, g, inst, tile);

        // 7. Publish completion through global counter.
        __threadfence();
        __syncthreads();
        publish_global_counter(
            g.global_counters,
            inst.publish_counter(tile),
            inst.publish_delta(tile));
    }
}
