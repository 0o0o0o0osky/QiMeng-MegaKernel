#pragma once

namespace qwen_mb {

static constexpr int NUM_LAYERS = 36;
static constexpr int HIDDEN_DIM = 2048;
static constexpr int INTERMEDIATE_DIM = 11008;
static constexpr int HEAD_DIM = 128;
static constexpr int NUM_Q_HEADS = 16;
static constexpr int NUM_KV_HEADS = 2;
static constexpr int GQA_RATIO = NUM_Q_HEADS / NUM_KV_HEADS;
static constexpr int QKV_OUT_DIM =
    (NUM_Q_HEADS + 2 * NUM_KV_HEADS) * HEAD_DIM;
static constexpr int VOCAB_SIZE = 151936;

static constexpr int BATCH_CAPACITY = 16;
static constexpr int H100_SM_COUNT = 132;
static constexpr int PACKED_ROW_WIDTH = HIDDEN_DIM + INTERMEDIATE_DIM;
static constexpr int ATTN_PARTIAL_FLOATS = GQA_RATIO * (HEAD_DIM + 2);

static_assert(GQA_RATIO == 8);
static_assert(QKV_OUT_DIM == 2560);
static_assert(HIDDEN_DIM % 128 == 0 && INTERMEDIATE_DIM % 128 == 0);
static_assert(HIDDEN_DIM % 16 == 0 && QKV_OUT_DIM % 16 == 0);
static_assert(INTERMEDIATE_DIM % 16 == 0 && VOCAB_SIZE % 16 == 0);

}  // namespace qwen_mb
