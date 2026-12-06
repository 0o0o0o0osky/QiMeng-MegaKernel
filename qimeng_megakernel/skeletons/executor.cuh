#pragma once

// Hardware-agnostic skeleton for the persistent MegaKernel executor.
//
// Each SM executes its statically assigned instruction stream inside a single
// persistent __global__ launch:
//   1. Partition dynamic shared memory into an instruction-staging buffer and
//      a unified aligned scratchpad sized to max_scratch_bytes<Ops...>().
//   2. Stage instruction chunks from global memory into shared memory.
//   3. Dispatch each instruction by opcode to the corresponding fused op.
//   4. Flip double-banked inter-SM barrier counters between decode steps.

template <class Config, class Globals, class... Ops>
__global__ void persistent_megakernel_executor(Globals g) {
    extern __shared__ unsigned char dynamic_smem[];

    // 1. Partition dynamic shared memory: instruction staging + op scratchpad.
    int *inst_smem = reinterpret_cast<int *>(dynamic_smem);
    unsigned char *op_scratch = align_ptr<Config::SCRATCH_ALIGN>(
        dynamic_smem + Config::INST_STAGE_BYTES);

    const int sm_id = blockIdx.x;

    // 2. Outer multi-step loop (single step or GPU-resident greedy decode loop).
    for (int step = 0; step < g.num_steps; ++step) {
        g.set_step(step);
        const int *sm_stream = g.instructions_for_sm(sm_id);
        const int num_insts = g.instruction_count(sm_id);

        // 3. Stage instruction chunks and dispatch each fused instruction.
        for (int base = 0; base < num_insts; base += Config::INST_CHUNK) {
            const int chunk_len = min(Config::INST_CHUNK, num_insts - base);
            stage_instruction_chunk(inst_smem, sm_stream + base * Config::INST_WORDS, chunk_len);
            __syncthreads();

            for (int i = 0; i < chunk_len; ++i) {
                const int *ins = inst_smem + i * Config::INST_WORDS;
                const int opcode = ins[0];
                dispatch_op<Config, Globals, Ops...>(opcode, g, ins, op_scratch);
                __syncthreads();
            }
        }

        // 4. Advance double-banked inter-SM barriers for the next decode step.
        g.flip_barrier_bank();
    }
}
