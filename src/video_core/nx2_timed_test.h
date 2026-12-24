// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <deque>
#include <functional>
#include <string>
#include <utility>

#include <fmt/format.h>

#include "common/common_types.h"

// EDEN_NX2_TIMED_TEST=<seconds>: tells a player who measures something when it starts and when the
// time is up, in log lines a script can follow (STARTED, PAUSED, FINISHED). The time runs while the
// picture is steady: about the same draws every frame. EDEN_NX2_CRITICAL_PATH records only then.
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
                log("FINISHED: the time is up. You can close the game now");
            }
            return;
        }
        if (stretch_ns == 0) {
            Begin(present_ns, draws);
            return;
        }
        ++stretch_frames;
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
            if (stretches.size() < SteadyStretches || low < MinDraws || high - low > 0.05 * low) {
                return;
            }
            scene_draws = per_frame;
            state = State::Running;
            log(fmt::format("STARTED at {:.0f} draws a frame: stand still for {:.0f} s", per_frame,
                            seconds - measured));
            Measure(true);
            return;
        }
        if (std::abs(per_frame - scene_draws) > 0.15 * scene_draws) {
            Measure(false);
            stretches.clear();
            state = State::Waiting;
            log("PAUSED: the picture changed. Go back to the spot and stand still");
            return;
        }
        measured += length;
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

    void Begin(u64 present_ns, u64 draws) {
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
    double scene_draws{};
    double measured{};
};

} // namespace VideoCommon
