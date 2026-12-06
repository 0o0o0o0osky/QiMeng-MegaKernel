#pragma once

namespace qwen_moe_mb {

static constexpr int NUM_LAYERS = 24;
static constexpr int HIDDEN_DIM = 2048;
static constexpr int INTERMEDIATE_DIM = 5632;
static constexpr int HEAD_DIM = 128;
static constexpr int NUM_Q_HEADS = 16;
static constexpr int NUM_KV_HEADS = 16;
static constexpr int GQA_RATIO = NUM_Q_HEADS / NUM_KV_HEADS;
static constexpr int QKV_OUT_DIM =
    (NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM;
static constexpr int VOCAB_SIZE = 151936;

static constexpr int BATCH_CAPACITY = 16;
static constexpr int A100_SM_COUNT = 108;
static constexpr int DOWN_SPLIT_K = 4;  // Physical scratch shape in the launch ABI.

constexpr int EXPERT_DIM = 1408;
constexpr int NUM_EXPERTS = 60;
constexpr int TOP_K = 4;
static_assert(HIDDEN_DIM % 128 == 0 && INTERMEDIATE_DIM % 128 == 0 && EXPERT_DIM % 128 == 0);
static_assert(GQA_RATIO == 1);
static_assert(HIDDEN_DIM % 16 == 0 && QKV_OUT_DIM % 16 == 0);
static_assert(INTERMEDIATE_DIM % 16 == 0 && VOCAB_SIZE % 16 == 0);

}  // namespace qwen_moe_mb
