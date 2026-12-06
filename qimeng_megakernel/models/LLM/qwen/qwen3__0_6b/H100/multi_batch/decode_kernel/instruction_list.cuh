#pragma once

namespace qwen_mb {

constexpr int OPCODE_QKV = 1;
constexpr int OPCODE_ATTENTION = 2;
constexpr int OPCODE_OPROJ = 4;
constexpr int OPCODE_UPGATE = 5;
constexpr int OPCODE_DOWN = 6;
constexpr int OPCODE_LMHEAD = 7;

constexpr int BARRIER_ROWS = 10;
constexpr int BARRIER_SLOTS = 64;
constexpr int BAR_NONE = -1;
constexpr int BAR_QKV = 0;
constexpr int BAR_ATTENTION = 1;
constexpr int BAR_OPROJ = 2;
constexpr int BAR_UPGATE = 3;
constexpr int BAR_QK_READY = 4;  // Only split heads (at most 64) need a slot.
constexpr int BAR_LAYER_READY = 5;
constexpr int BAR_ATTN_SPLIT = 6;
constexpr int BAR_RMS_ATTN = 7;
constexpr int BAR_RMS_MLP = 8;
constexpr int BAR_RMS_LMHEAD = 9;
// Slot zero belongs to final RMS. Reserve two other slots of this row at layer 0.
constexpr int BAR_EMBED = 1;
constexpr int BAR_LMHEAD_DONE = 2;
static_assert(BAR_RMS_LMHEAD < BARRIER_ROWS && BAR_LMHEAD_DONE < BARRIER_SLOTS);

}  // namespace qwen_mb
