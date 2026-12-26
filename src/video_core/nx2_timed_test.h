// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <functional>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"

// EDEN_NX2_TIMED_TEST=<seconds>: tells a player who measures something when it starts and when the
// time is up, in log lines a script can follow (STARTED, PAUSED, FRAMES, FINISHED). The time runs while the
// picture is steady: about the same draws every frame. A picture that never gets there is measured
// all the same after some minutes, and until then the player hears why nothing happens (WAITING).
// EDEN_NX2_CRITICAL_PATH records only while the time runs.
namespace VideoCommon {

class Nx2TimedTest {
public:
    static constexpr double MaxSeconds = 3600.0;

    /// Seconds to measure, 0 when it is off.
    [[nodiscard]] static double Asked() {
        const char* const value = std::getenv("EDEN_NX2_TIMED_TEST");
        const double seconds = value != nullptr ? std::strtod(value, nullptr) : 0.0;
        return seconds > 0.0 ? std::min(seconds, MaxSeconds) : 0.0;
    }

    /// `measuring` is told when the time starts and stops, `settled` answers whether everything
    /// measured so far is written: it finishes only then.
    Nx2TimedTest(double seconds_, std::function<void(const std::string&)> log_,
                 std::function<void(bool)> measuring_ = {}, std::function<bool()> settled_ = {})
        : seconds{seconds_}, log{std::move(log_)}, measuring{std::move(measuring_)},
          settled{std::move(settled_)} {
        Measure(false);
        log(fmt::format("WAITING until the picture is steady: go to the test spot and stand still. "
                        "It then measures for {:.0f} s",
                        seconds));
    }

    /// Once a frame, with the draws counted so far.
    void Frame(u64 present_ns, u64 draws) {
        if (state == State::Done) {
            return;
        }
        if (state == State::Finishing) {
            if (!settled || settled()) {
                state = State::Done;
                LogFrames();
                log("FINISHED: the time is up. You can close the game now");
            }
            return;
        }
        if (stretch_ns == 0) {
            Begin(present_ns, draws);
            return;
        }
        ++stretch_frames;
        if (state == State::Running) {
            stretch_ms.push_back(static_cast<float>(present_ns - last_ns) / 1e6f);
        }
        last_ns = present_ns;
        const double length = static_cast<double>(present_ns - stretch_ns) / 1e9;
        if (length < StretchSeconds) {
            return;
        }
        const double per_frame = static_cast<double>(draws - stretch_draws) / stretch_frames;
        Begin(present_ns, draws);
        if (state == State::Waiting) {
            stretches.push_back(per_frame);
            if (stretches.size() > SteadyStretches) {
                stretches.pop_front();
            }
            const auto [low, high] = std::ranges::minmax(stretches);
            waited += length;
            in_game = per_frame < MinDraws ? 0.0 : in_game + length;
            const bool full = stretches.size() == SteadyStretches && low >= MinDraws;
            const bool steady = full && high - low <= 0.05 * low;
            anyway = full && !steady &&
                     in_game >= (high - low <= 0.3 * low ? RoughSeconds : AnywaySeconds);
            if (!steady && !anyway) {
                if (waited >= next_reminder) {
                    next_reminder += ReminderSeconds;
                    Remind(per_frame);
                }
                return;
            }
            scene_draws = per_frame;
            state = State::Running;
            log(fmt::format("STARTED at {:.0f} draws a frame{}: stand still for {:.0f} s", per_frame,
                            anyway ? ", although the picture never got steady" : "",
                            seconds - measured));
            Measure(true);
            return;
        }
        // One that never was steady only stops for a menu or a loading screen.
        if (anyway ? per_frame < MinDraws
                   : std::abs(per_frame - scene_draws) > 0.15 * scene_draws) {
            Measure(false);
            stretches.clear();
            stretch_ms.clear();
            waited = in_game = 0.0;
            next_reminder = ReminderSeconds;
            state = State::Waiting;
            log("PAUSED: the picture changed. Go back to the spot and stand still");
            return;
        }
        measured += length;
        frame_ms.insert(frame_ms.end(), stretch_ms.begin(), stretch_ms.end());
        stretch_ms.clear();
        if (measured >= seconds) {
            Measure(false);
            state = State::Finishing;
        }
    }

private:
    enum class State : u8 { Waiting, Running, Finishing, Done };

    static constexpr double StretchSeconds = 2.0;
    static constexpr size_t SteadyStretches = 5;
    static constexpr double MinDraws = 1000.0; ///< Fewer are a menu or a loading screen
    static constexpr double ReminderSeconds = 60.0;
    static constexpr double RoughSeconds = 120.0;  ///< In the game, before a rough picture will do
    static constexpr double AnywaySeconds = 240.0; ///< ...and any picture

    void Remind(double draws) {
        if (draws < MinDraws) {
            log(fmt::format("WAITING for the game: only {:.0f} draws a frame, so this looks like a "
                            "menu or a loading screen. Load the save and go to the test spot",
                            draws));
        } else {
            log("WAITING for a steady picture: go to the test spot, stand still and leave the "
                "camera alone. If it stays like this, it measures anyway in a few minutes");
        }
    }
    /// All frames of the measured time, hitches included.
    void LogFrames() {
        if (frame_ms.empty()) {
            return;
        }
        std::ranges::sort(frame_ms);
        const double mean = std::accumulate(frame_ms.begin(), frame_ms.end(), 0.0) /
                            static_cast<double>(frame_ms.size());
        const auto at = [this](size_t percent) {
            return frame_ms[(std::min)(frame_ms.size() * percent / 100, frame_ms.size() - 1)];
        };
        log(fmt::format("FRAMES: {:.1f} fps, frame ms: mean {:.2f} p50 {:.2f} p95 {:.2f} p99 "
                        "{:.2f} longest {:.2f}, over {} frames",
                        1000.0 / mean, mean, at(50), at(95), at(99), frame_ms.back(),
                        frame_ms.size()));
    }
    void Begin(u64 present_ns, u64 draws) {
        last_ns = present_ns;
        stretch_ns = present_ns;
        stretch_draws = draws;
        stretch_frames = 0;
    }
    void Measure(bool on) {
        if (measuring) {
            measuring(on);
        }
    }

    const double seconds;
    std::function<void(const std::string&)> log;
    std::function<void(bool)> measuring;
    std::function<bool()> settled;
    State state{State::Waiting};
    std::deque<double> stretches; ///< Draws a frame over the last ones
    u64 stretch_ns{};
    u64 stretch_draws{};
    u32 stretch_frames{};
    u64 last_ns{};
    std::vector<float> stretch_ms; ///< Of the stretch that may still be thrown away
    std::vector<float> frame_ms;
    double scene_draws{};
    double measured{};
    double waited{};  ///< Since the start or the last pause
    double in_game{}; ///< Of it, without menus: since the last one
    double next_reminder{ReminderSeconds};
    bool anyway{}; ///< Started without a steady picture
};

} // namespace VideoCommon
