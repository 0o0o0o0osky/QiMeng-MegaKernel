#pragma once

namespace llama_mb {

constexpr int OPCODE_QKV = 1;
constexpr int OPCODE_ATTENTION = 2;
constexpr int OPCODE_OPROJ = 4;
constexpr int OPCODE_UPGATE = 5;
constexpr int OPCODE_DOWN = 6;
constexpr int OPCODE_LMHEAD = 7;

constexpr int BARRIER_ROWS = 10;
constexpr int BARRIER_SLOTS = 48;
constexpr int BAR_NONE = -1;
constexpr int BAR_QKV = 0;
constexpr int BAR_ATTENTION = 1;
constexpr int BAR_OPROJ = 2;
constexpr int BAR_UPGATE = 3;
constexpr int BAR_LAYER_READY = 5;
constexpr int BAR_ATTN_SPLIT = 6;
constexpr int BAR_RMS_ATTN = 7;
constexpr int BAR_RMS_MLP = 8;
constexpr int BAR_RMS_LMHEAD = 9;

}  // namespace llama_mb
