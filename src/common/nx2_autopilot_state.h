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

/// The guest draws so far, stored once a frame while On().
inline std::atomic<u64> g_draws{};

/// Playback stands at the recorded spot. Until then no timed test or A/B cycle sees a frame.
inline std::atomic<bool> g_arrived{};

} // namespace Common::Autopilot
