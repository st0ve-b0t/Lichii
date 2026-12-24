// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <map>
#include <unordered_map>
#include <utility>

#include "common/common_types.h"

// Part of EDEN_NX2_BACK_IDLE_TRACE=1: whose host GPU work each fenced semaphore release waited for.
// A release lands behind every fence made before it that waits for the host GPU, whichever channel
// made the reports that fence waits for.
namespace VideoCommon::ReleaseTrace {

struct Totals {
    u64 count{};
    u64 ns{};           ///< From its fence made to its value written
    u64 unsubmitted_ns{}; ///< Of ns: until the driver had the last work it waited for
    /// Of count and ns: after the reports of its own channel were done, for other channels' alone.
    /// At most what an order by channel would save: the channel may have acquired one of theirs.
    u64 others_count{};
    u64 others_ns{};
};

/// Not thread safe. Ticks are the scheduler's, times any clock's nanoseconds.
class Tracker {
public:
    /// GPURender: the reports and releases that follow are of this channel.
    void BindChannel(s32 id) {
        channel = id;
    }
    /// The channel recorded a report whose value the host GPU makes.
    void Report() {
        reported[channel] = true;
    }
    /// A fence that waits for `tick` was made: it takes every report so far along.
    void Fence(u64 tick);
    /// A release to `address` is about to make its fence, and has made it.
    void Release(u64 address, u64 now);
    void ReleaseFenced(u64 address);
    void Submitted(u64 tick, u64 now);
    void Done(u64 tick, u64 now);
    void Landed(u64 address, u64 now);

    [[nodiscard]] const std::map<u64, Totals>& Words() const {
        return words;
    }
    void Clear() {
        words.clear();
    }

private:
    struct Open {
        u64 made;
        s32 channel;
        u64 need; ///< The last tick it waits for
        u64 own;  ///< The last one with reports of its channel
    };
    /// When the driver got `tick` and when the host GPU was known to be past it; 0 if unknown.
    struct Tick {
        u64 tick{};
        u64 submitted{};
        u64 done{};
    };
    Tick& At(u64 tick);

    s32 channel{-1};
    std::unordered_map<s32, bool> reported;
    std::unordered_map<s32, u64> channel_ticks;
    u64 last_fence{};
    u64 last_done{};
    std::unordered_map<u64, Open> open;
    std::array<Tick, 1024> ticks{};
    std::map<u64, Totals> words;
};

void BindChannel(s32 id);
void NoteReport();
void NoteFence(u64 tick);
void NoteRelease(u64 address);
void NoteReleaseFenced(u64 address);
void NoteSubmitted(u64 tick);
void NoteDone(u64 tick);
void NoteLanded(u64 address);
/// Logs the words that waited longest and starts over.
void Log(u64 frames);

} // namespace VideoCommon::ReleaseTrace
