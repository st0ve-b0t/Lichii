// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <chrono>
#include <string>
#include <string_view>
#include <utility>

#include <fmt/format.h>

#include "common/logging.h"
#include "common/nx2_sampler.h"
#include "common/polyfill_thread.h"
#include "common/thread.h"
#include "core/debugger/nx2_freeze_watch.h"
#include "core/debugger/nx2_timed_part.h"

namespace Core::Nx2Debug {
namespace {

using namespace std::chrono_literals;
using namespace Common::Nx2Activity;

constexpr s64 Second = 1'000'000'000;

// Starting values. The log lines of nightlies show how often they are wrong.
constexpr s64 FreezeStill = 20 * Second;
constexpr s64 FreezeBusy = 120 * Second;
constexpr s64 FirstFrameStill = 60 * Second;
constexpr s64 FirstFrameBusy = 180 * Second;
constexpr s64 UiStill = 15 * Second;
/// A pipeline build counts as progress for this long.
constexpr s64 LongestBuild = 300 * Second;
/// A reading that comes this late: the PC slept or did not get to it.
constexpr s64 LateReading = 6 * Second;
/// Shorter waits that end by themselves are not worth a line.
constexpr s64 LongWait = 5 * Second;
/// Stacks are long, so only for the first ones in a session.
constexpr u32 StacksPerSession = 2;

Movement Since(const Movement& now, const Movement& before) {
    // A new renderer counts its ticks from the start again.
    const auto grown = [](u64 to, u64 from) { return to >= from ? to - from : to; };
    return {grown(now.guest_runs, before.guest_runs),
            grown(now.guest_read_bytes, before.guest_read_bytes),
            grown(now.pipelines_built, before.pipelines_built),
            grown(now.gpu_ticks, before.gpu_ticks), grown(now.gpu_commands, before.gpu_commands)};
}

FreezeReading Read(s64 ui_beat_ns) {
    FreezeReading reading{.now_ns = NowNs(),
                          .session_start_ns = SessionStartNs(),
                          .phase = CurrentPhase(),
                          .picture_held = PictureHeld(),
                          .last_present_ns = LastGuestPresentNs(),
                          .last_load_step_ns = CurrentLoadStage().ns,
                          .ui_beat_ns = ui_beat_ns,
                          .in_guest_code = InGuestCode(),
                          .movement = CurrentMovement()};
    for (const RunningWork& work : RunningWorkNow()) {
        if (work.work == Work::GraphicsBuild || work.work == Work::ComputeBuild) {
            reading.build_since_ns = work.since_ns;
            break;
        }
    }
    return reading;
}

/// Whether the game showed a picture since the last loading step.
bool HasPicture(const FreezeReading& reading) {
    return reading.last_present_ns > reading.last_load_step_ns;
}

std::string_view Name(FreezeKind kind) {
    switch (kind) {
    case FreezeKind::Freeze:
        return "freeze";
    case FreezeKind::NoFirstFrame:
        return "no_first_frame";
    case FreezeKind::UiFreeze:
        return "ui_freeze";
    }
    return "";
}

std::string Describe(const FreezeEvent& event) {
    if (event.kind == FreezeKind::UiFreeze) {
        return fmt::format("{} after {} s", Name(event.kind), event.waited_ns / Second);
    }
    return fmt::format("{} after {} s, {} s of it with nothing moving; since then {} entries "
                       "into the game's code, {} KiB read, {} pipelines built, {} GPU ticks, "
                       "{} GPU commands",
                       Name(event.kind), event.waited_ns / Second, event.still_ns / Second,
                       event.moved.guest_runs, event.moved.guest_read_bytes / 1024,
                       event.moved.pipelines_built, event.moved.gpu_ticks,
                       event.moved.gpu_commands);
}

std::string RunningNow(s64 now_ns) {
    std::string text;
    for (const RunningWork& work : RunningWorkNow()) {
        text += fmt::format("{}{} for {:.1f} s (thread {})", text.empty() ? "" : ", ",
                            WorkName(work.work),
                            static_cast<double>(now_ns - work.since_ns) / Second, work.thread);
    }
    return text.empty() ? "nothing" : text;
}

void Log(const FreezeEvent& event, s64 now_ns) {
    switch (event.what) {
    case FreezeEvent::What::Began: {
        const LoadStage load = CurrentLoadStage();
        LOG_WARNING(Core, "Freeze check: would report {}", Describe(event));
        LOG_WARNING(Core,
                    "Freeze check: loading stage \"{}\" {}/{}, in the game's code: {}, busy now: {}",
                    load.stage, load.value, load.total, InGuestCode() ? "yes" : "no",
                    RunningNow(now_ns));
        break;
    }
    case FreezeEvent::What::Recovered:
        LOG_INFO(Core, "Freeze check: {}{}", Describe(event),
                 event.reported ? ", then it went on by itself: no report" : ", then it went on");
        break;
    case FreezeEvent::What::Ended:
        LOG_INFO(Core, "Freeze check: {}, then the game was paused or closed", Describe(event));
        break;
    }
}

} // Anonymous namespace

void FreezeDetector::Restart(const FreezeReading& reading) {
    picture = {.since_ns = reading.now_ns};
    ui = {.since_ns = reading.now_ns};
    moved_ns = reading.now_ns;
    at_start = reading.movement;
}

std::vector<FreezeEvent> FreezeDetector::Update(const FreezeReading& reading) {
    std::vector<FreezeEvent> events;
    const bool plays = reading.phase == Phase::Loading || reading.phase == Phase::Running;
    const bool same_session = last && last->session_start_ns == reading.session_start_ns;
    if (!plays || !same_session) {
        const auto end = [&](const Wait& wait, FreezeKind kind) {
            if (wait.reported) {
                events.push_back({FreezeEvent::What::Ended, kind, reading.now_ns - wait.since_ns,
                                  wait.longest_still_ns, true,
                                  Since(reading.movement, at_start)});
            }
        };
        if (last) {
            end(picture, HasPicture(*last) ? FreezeKind::Freeze : FreezeKind::NoFirstFrame);
            end(ui, FreezeKind::UiFreeze);
        }
        Restart(reading);
    } else {
        // What was reported stays so until it ends.
        if (reading.now_ns - last->now_ns > LateReading) {
            const Wait old_picture = picture;
            const Wait old_ui = ui;
            const Movement old_start = at_start;
            Restart(reading);
            if (old_picture.reported) {
                picture = old_picture;
                at_start = old_start;
            }
            if (old_ui.reported) {
                ui = old_ui;
            }
        }
        UpdatePicture(reading, events);
        UpdateUi(reading, events);
    }
    last = reading;
    return events;
}

void FreezeDetector::UpdatePicture(const FreezeReading& reading,
                                   std::vector<FreezeEvent>& events) {
    const bool shown = HasPicture(*last);
    const FreezeKind kind = shown ? FreezeKind::Freeze : FreezeKind::NoFirstFrame;
    const bool moved = reading.in_guest_code || reading.movement != last->movement;
    picture.longest_still_ns = (std::max)(
        picture.longest_still_ns, (moved ? last->now_ns : reading.now_ns) - moved_ns);
    if (moved) {
        moved_ns = reading.now_ns;
    }
    const auto event = [&](FreezeEvent::What what) {
        events.push_back({what, kind, reading.now_ns - picture.since_ns, picture.longest_still_ns,
                          picture.reported, Since(reading.movement, at_start)});
    };
    const auto restart = [&] {
        picture = {.since_ns = reading.now_ns};
        moved_ns = reading.now_ns;
        at_start = reading.movement;
    };
    if (reading.last_present_ns != last->last_present_ns ||
        reading.last_load_step_ns != last->last_load_step_ns) {
        if (picture.reported || reading.now_ns - picture.since_ns >= LongWait) {
            event(FreezeEvent::What::Recovered);
        }
        restart();
        return;
    }
    if (picture.reported) {
        return;
    }
    const bool building = reading.build_since_ns != 0 &&
                          reading.now_ns - reading.build_since_ns < LongestBuild;
    if (reading.picture_held || building ||
        reading.movement.pipelines_built != last->movement.pipelines_built) {
        restart();
        return;
    }
    const s64 still = reading.now_ns - moved_ns;
    const s64 waited = reading.now_ns - picture.since_ns;
    if (still >= (shown ? FreezeStill : FirstFrameStill) ||
        waited >= (shown ? FreezeBusy : FirstFrameBusy)) {
        event(FreezeEvent::What::Began);
        picture.reported = true;
    }
}

void FreezeDetector::UpdateUi(const FreezeReading& reading, std::vector<FreezeEvent>& events) {
    const s64 waited = reading.now_ns - ui.since_ns;
    const auto event = [&](FreezeEvent::What what) {
        events.push_back({what, FreezeKind::UiFreeze, waited, waited, ui.reported, {}});
    };
    if (reading.ui_beat_ns != last->ui_beat_ns) {
        if (ui.reported || waited >= LongWait) {
            event(FreezeEvent::What::Recovered);
        }
        ui = {.since_ns = reading.now_ns};
    } else if (!ui.reported && waited >= UiStill) {
        event(FreezeEvent::What::Began);
        ui.reported = true;
    }
}

FreezeWatch::FreezeWatch(std::function<void(const Notice&)> notify_)
    : notify{std::move(notify_)}, ui_beat_ns{NowNs()},
      thread{[this](std::stop_token stop) { Run(std::move(stop)); }} {}

FreezeWatch::~FreezeWatch() = default;

void FreezeWatch::Beat() noexcept {
    ui_beat_ns.store(NowNs(), std::memory_order_relaxed);
}

void FreezeWatch::Run(std::stop_token stop) {
    Common::SetCurrentThreadName("FreezeWatch");
    Common::SetCurrentThreadPriority(Common::ThreadPriority::Low);
    FreezeDetector detector;
    std::optional<TimedPart<std::string>> stacks;
    s64 session = 0;
    u32 stacks_left = StacksPerSession;
    while (!stop.stop_requested()) {
        const FreezeReading reading = Read(ui_beat_ns.load(std::memory_order_relaxed));
        if (reading.session_start_ns != session) {
            session = reading.session_start_ns;
            stacks_left = StacksPerSession;
        }
        for (const FreezeEvent& event : detector.Update(reading)) {
            Log(event, reading.now_ns);
            if (event.what == FreezeEvent::What::Began && !stacks && stacks_left != 0) {
                --stacks_left;
                // A stack that is the same twice belongs to a stuck thread.
                stacks.emplace(30s, [](const TimedPart<std::string>::Early& early) {
                    return Nx2Sampler::StackSnapshot(2, 5000, early);
                });
            }
            notify({event, session});
        }
        if (stacks && stacks->Ended()) {
            const auto outcome = stacks->Take(std::atomic<bool>{true});
            stacks.reset();
            LOG_INFO(Core, "Freeze check: host threads, twice in 5 s{}{}\n{}",
                     outcome.error.empty() ? "" : ", ", outcome.error,
                     outcome.value.value_or(std::string{}));
        }
        Common::StoppableTimedWait(stop, 1s);
    }
}

} // namespace Core::Nx2Debug
