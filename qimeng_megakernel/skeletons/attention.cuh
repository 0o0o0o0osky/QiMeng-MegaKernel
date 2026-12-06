#pragma once

// Hardware-agnostic optimization skeletons for fused decode attention and
// Split-KV reduction.
//
// Instruction abstraction:
//   O = Attention( Q, K_cache, V_cache )
//
// Structured slots (Split-KV partial):
//   1. Parse instruction and compute KV block range [begin, end)
//   2. Preload historical KV entries (kv_pos < current_pos) before barrier wait
//   3. Wait on global inter-SM dependency counter (Q and current-step K/V ready)
//   4. Online-softmax attention loop (FP32 QK^T, exp2f rescale, PV accumulation)
//   5. Store partial (O_part, LSE_part) or final output O
//   6. Publish completion through global counter

template <class Globals, class SmemLayout>
__device__ __forceinline__ void fused_attention_splitkv_skeleton(
    Globals &g,
    SmemLayout &smem) {
    // 1. Parse instruction and compute Split-KV partition range.
    ParsedInstruction inst = parse_instruction(smem.instruction);
    const int parts = min(inst.max_partials, select_num_partials(g.kv_len));
    if (inst.part_idx >= parts) {
        return;  // Unused static split slot.
    }
    const auto [begin, end] = split_kv_range(g.kv_len, parts, inst.part_idx);
    const int block_sz = smem.kv_block_size;

    // 2. Preload historical KV entries in the first tile before barrier wait.
    // Positions < g.kv_len - 1 are already visible from earlier steps and do not
    // depend on the current step's QKV projection.
    const int first_tile_end = min(begin + block_sz, end);
    const int first_hist_end = min(first_tile_end, g.kv_len - 1);
    const bool first_needs_current = (first_tile_end == g.kv_len);
    if (begin < first_hist_end) {
        async_load_kv_range(g, inst, begin, first_hist_end, smem.kv_stage[0]);
        async_fence();
    }

    // 3. Wait on global inter-SM dependency counter.
    // Ensures Q (and current-step K/V at position g.kv_len - 1) has been
    // published by the upstream QKV instruction.
    wait_global_counter(
        g.global_counters,
        inst.wait_counter,
        inst.expected_count);
    __threadfence();
    __syncthreads();

    // Load Q heads belonging to this KV head group into shared memory / registers,
    // and load the current-step KV entry if the first tile covers g.kv_len - 1
    // (including the single-token case g.kv_len == 1).
    load_q_group(g.Q, inst, smem.q_buf);
    if (first_needs_current) {
        async_load_kv_range(g, inst, g.kv_len - 1, g.kv_len, smem.kv_stage[0]);
        async_fence();
    }
    __syncthreads();

    // 4. Online-softmax attention loop over [begin, end) with zero-based stage cycling.
    OnlineSoftmaxState state;
    init_online_softmax(state);

    const int num_blocks = (end - begin + block_sz - 1) / block_sz;
    for (int step = 0; step < num_blocks; ++step) {
        const int curr = step & 1;
        const int next = (step + 1) & 1;
        const int tile_begin = begin + step * block_sz;
        const int tile_end = min(tile_begin + block_sz, end);

        if (step + 1 < num_blocks) {
            const int next_begin = tile_begin + block_sz;
            const int next_end = min(next_begin + block_sz, end);
            async_load_kv_range(g, inst, next_begin, next_end, smem.kv_stage[next]);
            async_fence();
        }
        async_wait_stage(curr);
        __syncthreads();

        // Compute QK^T scores in FP32, update running max / sum-exp, and
        // accumulate rescaled PV into FP32 output registers.
        online_softmax_update(
            smem.q_buf, smem.kv_stage[curr], tile_end - tile_begin, state, g.attn_scale);
        __syncthreads();
    }

    // 5. Store partial (O_part, LSE_part) or final O (when parts == 1).
    store_attention_partial_or_output(state, g, inst, parts);

    // 6. Publish completion through global counter.
    __threadfence();
    __syncthreads();
    publish_global_counter(
        g.global_counters,
        inst.publish_counter(),
        inst.publish_delta());
}

// Companion skeleton for reducing Split-KV partials into final attention output.
template <class Globals, class SmemLayout>
__device__ __forceinline__ void attention_reduction_skeleton(
    Globals &g,
    SmemLayout &smem) {
    // 1. Parse instruction and active split count.
    ParsedInstruction inst = parse_instruction(smem.instruction);
    const int parts = min(inst.max_partials, select_num_partials(g.kv_len));

    // 2. Wait until all Split-KV partials for this KV head have published.
    wait_global_counter(
        g.global_counters,
        inst.wait_counter,
        parts);
    __threadfence();
    __syncthreads();

    // 3. Log-sum-exp reduction over partials and store final attention output O.
    reduce_splitkv_partials(g.attn_out_partials, g.attn_lse_partials, g.attn_out, inst, parts);

    // 4. Publish completion through global counter.
    __threadfence();
    __syncthreads();
    publish_global_counter(
        g.global_counters,
        inst.publish_counter(),
        inst.publish_delta());
}
