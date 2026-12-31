// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <cstdlib>
#include <string_view>

#include "common/common_types.h"

/// What the autopilot (core/debugger/nx2_autopilot.h) shares with the rest of Lichii.
namespace Common::Autopilot {

/// EDEN_NX2_AUTOPILOT, the recording to play, or an empty text.
[[nodiscard]] inline std::string_view PlayFile() {
    static const char* const value = std::getenv("EDEN_NX2_AUTOPILOT");
    return value != nullptr ? std::string_view{value} : std::string_view{};
}

/// EDEN_NX2_AUTOPILOT_RECORD, the recording to make, or an empty text. It wins over PlayFile.
[[nodiscard]] inline std::string_view RecordFile() {
    static const char* const value = std::getenv("EDEN_NX2_AUTOPILOT_RECORD");
    return value != nullptr ? std::string_view{value} : std::string_view{};
}

[[nodiscard]] inline bool On() {
    static const bool on = !PlayFile().empty() || !RecordFile().empty();
    return on;
}

/// The guest draws so far while Counting(), from whichever graphics path runs the game.
inline std::atomic<u64> g_draws{};

/// Something wants the draws a frame: an autopilot run or EDEN_NX2_TIMED_TEST.
[[nodiscard]] inline bool Counting() {
    static const bool counting = On() || std::getenv("EDEN_NX2_TIMED_TEST") != nullptr;
    return counting;
}

inline void NoteDraw() {
    if (Counting()) {
        g_draws.fetch_add(1, std::memory_order_relaxed);
    }
}

/// Playback stands at the recorded spot. Until then no timed test or A/B cycle sees a frame.
inline std::atomic<bool> g_arrived{};

/// Test build: which NVN changes are on. 1 and 2: draws, 4: owed landings, 8: hot pages, 16: no
/// landings by the GPU at all, 32: clear new colour targets, 256: look for refused pools only among
/// those with owed landings, 512: submit fences of the guest without waiting for the present.
inline std::atomic<u32> g_nvn_mode{15};

} // namespace Common::Autopilot
