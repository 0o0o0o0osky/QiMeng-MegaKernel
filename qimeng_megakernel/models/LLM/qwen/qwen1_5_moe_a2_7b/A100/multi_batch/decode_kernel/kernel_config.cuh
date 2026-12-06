#pragma once

namespace qwen_moe_mb {

struct a100_mb16_config {
    static constexpr int INSTRUCTION_WIDTH = 32;
    static constexpr int NUM_THREADS = 256;
    // One resident worker per SM. The scratch region is shared across all ops.
    static constexpr int DYNAMIC_SHARED_MEMORY = 128 * 1024;
};

}  // namespace qwen_moe_mb
