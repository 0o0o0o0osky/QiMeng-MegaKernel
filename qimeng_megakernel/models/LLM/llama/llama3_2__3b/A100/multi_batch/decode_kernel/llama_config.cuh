#pragma once

namespace llama_mb {

static constexpr int NUM_LAYERS = 28;
static constexpr int HIDDEN_DIM = 3072;
static constexpr int INTERMEDIATE_DIM = 8192;
static constexpr int HEAD_DIM = 128;
static constexpr int NUM_Q_HEADS = 24;
static constexpr int NUM_KV_HEADS = 8;
static constexpr int GQA_RATIO = NUM_Q_HEADS / NUM_KV_HEADS;
static constexpr int QKV_OUT_DIM =
    (NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM;
static constexpr int VOCAB_SIZE = 128256;

static constexpr int BATCH_CAPACITY = 16;
static constexpr int A100_SM_COUNT = 108;
static constexpr int DOWN_SPLIT_K = 4;  // Physical scratch shape in the launch ABI.

static_assert(NUM_Q_HEADS == 3 * NUM_KV_HEADS);
static_assert(HIDDEN_DIM == NUM_Q_HEADS * HEAD_DIM);
static_assert(HIDDEN_DIM % 16 == 0 && QKV_OUT_DIM % 16 == 0);
static_assert(INTERMEDIATE_DIM % 16 == 0 && VOCAB_SIZE % 16 == 0);

}  // namespace llama_mb
