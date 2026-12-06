#pragma once

// Hardware-agnostic optimization skeleton for a fused GEMM instruction.
//
// Instruction abstraction:
//   Y = PostOp( GEMM( PreOp(X), W ) )
//
// Structured slots:
//   1. Parse instruction and tile coordinates
//   2. Plan shared-memory staging and Tensor Core tile layout
//   3. Prefetch dependency-free weight tiles W
//   4. Wait on global inter-SM dependency counter
//   5. Pre-fusion and activation residency (ResidentX vs. StreamingX)
//   6. Multi-stage K-dimension Tensor Core pipeline
//   7. Post-fusion and store
//   8. Publish completion through global counter
//
// Concrete builds lower async_load_X/W and tensor_core_mma to target-GPU
// primitives (e.g., warp mma.sync with register/cp.async loads on SM80 and
// small-batch SM90, or 2D TMA + WGMMA on SM90 large-M).

template <class Globals, class SmemLayout>
__device__ __forceinline__ void fused_gemm_skeleton(
    Globals &g,
    SmemLayout &smem) {
    // 1. Parse instruction.
    // Decode layer id, M/N/K tile coordinates, operand offsets, and counter slots.
    ParsedInstruction inst = parse_instruction(smem.instruction);
    const int num_ktiles = inst.k_end - inst.k_begin;

    // 2. Plan shared-memory layout and Tensor Core tiling.
    // Selects stage buffers for X/W (num_stages >= 2), optional resident-X buffer,
    // and MMA tile shape. Pre-filling (num_stages - 1) stages leaves one free slot
    // for issuing the next tile while consuming the current stage.
    GemmSmemPlan plan = select_smem_layout(inst, smem.workspace);
    MmaConfig mma_cfg = select_mma_config(inst, plan);
    const int prefetch = plan.num_stages - 1;

    // 3. Prefetch dependency-free weight tiles W.
    // Weight tiles do not depend on upstream activations and can be staged
    // before waiting on the inter-SM dependency counter.
    for (int s = 0; s < prefetch && s < num_ktiles; ++s) {
        async_load_W(g, inst, inst.k_begin + s, plan.smem_W_stage[s]);
    }
    if (num_ktiles > 0 && prefetch > 0) {
        async_fence();
    }

    // 4. Wait on global inter-SM dependency counter.
    wait_global_counter(
        g.global_counters,
        inst.wait_counter,
        inst.expected_count);
    __threadfence();
    __syncthreads();

    // 5. Pre-fusion and activation residency.
    // ResidentX keeps the pre-fused activation tile in shared memory across K;
    // StreamingX stages both X and W tiles through the pipeline ring.
    if (plan.X_policy == ResidentX) {
        PreOp_and_store_resident(g, inst, plan.smem_X_resident, plan.smem_reduce);
    } else {
        for (int s = 0; s < prefetch && s < num_ktiles; ++s) {
            async_load_X(g, inst, inst.k_begin + s, plan.smem_X_stage[s]);
        }
        if (num_ktiles > 0 && prefetch > 0) {
            async_fence();
        }
    }
    __syncthreads();

    // 6. Multi-stage K-dimension Tensor Core pipeline (zero-based stage indexing).
    MmaAccumulator acc;
    clear(acc);

    for (int step = 0; step < num_ktiles; ++step) {
        const int ktile = inst.k_begin + step;
        const int curr = step % plan.num_stages;
        const int next_step = step + prefetch;
        const int next = next_step % plan.num_stages;

        // Issue next global-to-shared stage into the free ring slot (next != curr).
        if (next_step < num_ktiles) {
            if (plan.X_policy == StreamingX) {
                async_load_X(g, inst, inst.k_begin + next_step, plan.smem_X_stage[next]);
            }
            async_load_W(g, inst, inst.k_begin + next_step, plan.smem_W_stage[next]);
            async_fence();
        }

        // Wait for current stage before issuing Tensor Core MMA.
        async_wait_stage(curr);
        __syncthreads();

        SmemTile X_tile = (plan.X_policy == ResidentX)
            ? slice_resident_X(plan.smem_X_resident, ktile)
            : plan.smem_X_stage[curr];
        SmemTile W_tile = plan.smem_W_stage[curr];

        // Core Tensor Core MMA accumulation in FP32 registers.
        tensor_core_mma(acc, X_tile, W_tile, mma_cfg);
        __syncthreads();
    }

    // 7. Post-fusion and store.
    // Examples: RoPE, SiLU/GeLU gating, residual add, KV-cache append, or cast.
    PostOpAndStore(acc, g, inst, plan.smem_epilogue);

    // 8. Publish completion through global counter.
    __threadfence();
    __syncthreads();
    publish_global_counter(
        g.global_counters,
        inst.publish_counter(),
        inst.publish_delta());
}
