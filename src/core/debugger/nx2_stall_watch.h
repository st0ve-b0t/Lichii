// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <stop_token>
#include <string>
#include <thread>

#include "common/common_types.h"

namespace Core {
class System;
}

/// Looks at every thread while a running game shows no frame for a second and keeps that for the
/// next bug report (docs/nx2/bug-bundle.md). A stall of a few seconds is over by the time the
/// player asks for one.
namespace Core::Nx2Debug {

/// Times are Common::Nx2Activity::NowNs.
struct StallReading {
    s64 now_ns{};
    s64 last_present_ns{};
    /// The game runs, had its first frame, and nothing holds the picture
    bool shows_frames{};
};

/// Decides when to look, without a clock or a thread of its own.
class StallDetector {
public:
    /// True once in a stall, and at most every 30 s.
    [[nodiscard]] bool Update(const StallReading& reading);

private:
    s64 last_reading_ns{};
    /// No wait counts from before this
    s64 from_ns{};
    s64 looked_ns{};
    s64 looked_present_ns{};
};

/// The last stalls of this session, or nothing without one.
[[nodiscard]] std::string StallsReport(s64 now_ns);

class StallWatch {
public:
    explicit StallWatch(System& system);
    ~StallWatch();

private:
    void Run(std::stop_token stop);

    System& system;
    std::jthread thread;
};

} // namespace Core::Nx2Debug
