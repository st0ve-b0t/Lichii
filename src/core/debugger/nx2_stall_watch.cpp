// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <new>
#include <optional>
#include <utility>

#include <fmt/format.h>

#include "common/memory_detect.h"
#include "common/nx2_activity.h"
#include "common/nx2_sampler.h"
#include "common/polyfill_thread.h"
#include "common/thread.h"
#include "core/debugger/nx2_report_parts.h"
#include "core/debugger/nx2_session_use.h"
#include "core/debugger/nx2_stall_watch.h"
#include "core/debugger/nx2_timed_part.h"

namespace Core::Nx2Debug {
namespace {

using namespace std::chrono_literals;
using namespace Common::Nx2Activity;

constexpr s64 Second = 1'000'000'000;
constexpr s64 StallTime = Second;
constexpr s64 BetweenLooks = 30 * Second;
/// A reading that comes this late: the PC slept or did not get to it.
constexpr s64 LateReading = 2 * Second;
constexpr size_t StallsKept = 3;
/// The game is still running, so a PC with every CPU busy gets a shorter record instead of a longer
/// stall.
constexpr unsigned PauseLimitMs = 100;

struct Stall {
    s64 last_frame_ns{};
    /// The first frame after it, 0 for none yet
    s64 next_frame_ns{};
    s64 begin_ns{};
    s64 host_done_ns{};
    s64 guest_done_ns{};
    std::optional<u64> commit_room;
    std::optional<u64> available;
    Movement before;
    Movement after;
    std::string host_threads;
    std::string guest_threads;
};

std::mutex stalls_mutex;
std::deque<Stall> stalls;

Stall Look(System& system, s64 last_frame_ns, const TimedPart<Stall>::Early& early) {
    Stall stall{.last_frame_ns = last_frame_ns,
                .begin_ns = NowNs(),
                .commit_room = Common::GetProcessCommitRoom(),
                .available = Common::GetAvailablePhysicalMemory(),
                .before = CurrentMovement()};
    // The game's threads come second: reading them takes the scheduler lock, and letting it go can
    // wake a core.
    std::string named = Nx2Sampler::StackSnapshot(
        3, 250,
        [&](const std::string& unnamed) {
            stall.after = CurrentMovement();
            stall.host_done_ns = NowNs();
            stall.host_threads = unnamed;
            early(stall);
            stall.guest_threads = GuestThreadsReport(system, [&](std::string without_stacks) {
                stall.guest_done_ns = NowNs();
                stall.guest_threads = std::move(without_stacks);
                early(stall);
            });
        },
        PauseLimitMs);
    stall.host_threads = std::move(named);
    return stall;
}

std::string Describe(const Stall& stall, s64 now_ns) {
    const auto seconds = [](s64 ns) { return static_cast<double>(ns) / Second; };
    const auto after_frame = [&](s64 ns) {
        return ns == 0 ? std::string{"never"}
                       : fmt::format("{:.3f} s", seconds(ns - stall.last_frame_ns));
    };
    const auto mib = [](const std::optional<u64>& bytes) {
        return bytes ? fmt::format("{} MiB", *bytes >> 20) : std::string{"not available"};
    };
    return fmt::format(
        "\n=== Last frame {:.1f} s {} the report ===\n"
        "After that frame: threads of Lichii read from {} to {}, threads of the game at {}, next "
        "frame at {}\n"
        "Memory at the first look: commit left {}, RAM available {}\n"
        "While Lichii's threads were read: {} entries into the game's code, {} KiB read, {} "
        "pipelines built, {} GPU ticks, {} GPU commands\n\n{}\n{}",
        seconds(std::abs(now_ns - stall.last_frame_ns)),
        now_ns < stall.last_frame_ns ? "after" : "before", after_frame(stall.begin_ns),
        after_frame(stall.host_done_ns), after_frame(stall.guest_done_ns),
        after_frame(stall.next_frame_ns), mib(stall.commit_room), mib(stall.available),
        stall.after.guest_runs - stall.before.guest_runs,
        (stall.after.guest_read_bytes - stall.before.guest_read_bytes) / 1024,
        stall.after.pipelines_built - stall.before.pipelines_built,
        stall.after.gpu_ticks - stall.before.gpu_ticks,
        stall.after.gpu_commands - stall.before.gpu_commands, stall.host_threads,
        stall.guest_threads);
}

} // Anonymous namespace

bool StallDetector::Update(const StallReading& reading) {
    const bool late = reading.now_ns - last_reading_ns > LateReading;
    last_reading_ns = reading.now_ns;
    if (late || !reading.shows_frames) {
        from_ns = reading.now_ns;
        return false;
    }
    if (reading.now_ns - (std::max)(reading.last_present_ns, from_ns) < StallTime ||
        reading.last_present_ns == looked_present_ns ||
        (looked_ns != 0 && reading.now_ns - looked_ns < BetweenLooks)) {
        return false;
    }
    looked_ns = reading.now_ns;
    looked_present_ns = reading.last_present_ns;
    return true;
}

std::string StallsReport(s64 now_ns) {
    std::scoped_lock lock{stalls_mutex};
    if (stalls.empty()) {
        return {};
    }
    std::string text =
        fmt::format("What every thread did while the game showed no frame for over a "
                    "second: the last {} times, at most one in 30 s.\n",
                    StallsKept);
    for (const Stall& stall : stalls) {
        text += Describe(stall, now_ns);
    }
    return text;
}

StallWatch::StallWatch(System& system_)
    : system{system_}, thread{[this](std::stop_token stop) { Run(std::move(stop)); }} {}

StallWatch::~StallWatch() = default;

void StallWatch::Run(std::stop_token stop) {
    Common::SetCurrentThreadName("StallWatch");
    StallDetector detector;
    std::optional<TimedPart<Stall>> look;
    s64 session = 0;
    s64 look_session = 0;
    while (!stop.stop_requested()) {
        try {
            if (const s64 now_session = SessionStartNs(); now_session != session) {
                session = now_session;
                std::scoped_lock lock{stalls_mutex};
                stalls.clear();
            }
            const s64 last_present_ns = LastGuestPresentNs();
            if (look && look->Ended()) {
                auto outcome = look->Take(std::atomic<bool>{true});
                look.reset();
                if (outcome.value && look_session == session) {
                    std::scoped_lock lock{stalls_mutex};
                    stalls.push_back(std::move(*outcome.value));
                    if (stalls.size() > StallsKept) {
                        stalls.pop_front();
                    }
                }
            }
            {
                std::scoped_lock lock{stalls_mutex};
                for (Stall& stall : stalls) {
                    if (stall.next_frame_ns == 0 && last_present_ns > stall.last_frame_ns) {
                        const auto frames = GuestPresentsSince(stall.last_frame_ns + 1);
                        stall.next_frame_ns = frames.empty() ? 0 : frames.front();
                    }
                }
            }
            const StallReading reading{.now_ns = NowNs(),
                                       .last_present_ns = last_present_ns,
                                       .shows_frames = CurrentPhase() == Phase::Running &&
                                                       !PictureHeld() &&
                                                       last_present_ns > CurrentLoadStage().ns};
            if (detector.Update(reading) && !look) {
                if (auto use = SessionUse::Begin(); use && CurrentPhase() == Phase::Running) {
                    look_session = session;
                    look.emplace(10s, [use = std::move(use), &game_system = system,
                                       last_present_ns](const TimedPart<Stall>::Early& early) {
                        return Look(game_system, last_present_ns, early);
                    });
                }
            }
        } catch (const std::bad_alloc&) {
            // A stall can come from a PC that is out of memory: it must not end the emulator.
        }
        Common::StoppableTimedWait(stop, 250ms);
    }
}

} // namespace Core::Nx2Debug
