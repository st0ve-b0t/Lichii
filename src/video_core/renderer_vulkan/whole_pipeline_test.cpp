// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <numeric>
#include <optional>
#include <vector>

#include "common/common_types.h"
#include "common/logging.h"
#include "video_core/renderer_vulkan/whole_pipeline_test.h"

namespace Vulkan::WholePipelineTest {
namespace {

using Clock = std::chrono::steady_clock;

/// Left out at the start of each turn: frames in flight and GPU samples of the turn before.
constexpr std::chrono::seconds SETTLE{1};
constexpr u32 SAMPLE_EVERY = 4;

std::atomic<bool> g_use_whole{};
std::atomic<u32> g_built{};

/// Seconds of a turn, 0 to only log, nothing when the test is off.
std::optional<u32> Period() {
    static const std::optional<u32> period = []() -> std::optional<u32> {
        const char* const value = std::getenv("EDEN_NX2_WHOLE_PIPELINES");
        if (value == nullptr || value[0] < '0' || value[0] > '9') {
            return std::nullopt;
        }
        const auto seconds = static_cast<u32>(std::min(std::strtoul(value, nullptr, 10), 600UL));
        return seconds == 0 ? 0 : std::max(seconds, 3U);
    }();
    return period;
}

double Mean(const std::vector<double>& values) {
    return values.empty() ? 0.0
                          : std::accumulate(values.begin(), values.end(), 0.0) /
                                static_cast<double>(values.size());
}

double Median(std::vector<double>& values) {
    if (values.empty()) {
        return 0.0;
    }
    const auto middle = values.begin() + static_cast<std::ptrdiff_t>(values.size() / 2);
    std::nth_element(values.begin(), middle, values.end());
    return *middle;
}

/// GPU thread only.
struct Turn {
    Clock::time_point begin{};
    Clock::time_point last_present{};
    Clock::time_point last_sample{};
    std::vector<double> frames;
    std::vector<double> gpu;
    u32 presents{};
};

} // Anonymous namespace

bool Enabled() {
    return Period().has_value();
}

bool BuildsWhole() {
    return Period().value_or(0) != 0;
}

bool UsesWhole() noexcept {
    return g_use_whole.load(std::memory_order_relaxed);
}

void NoteBuilt() noexcept {
    g_built.fetch_add(1, std::memory_order_relaxed);
}

bool NotePresent(const std::optional<GpuSample>& sample) {
    const u32 period = Period().value_or(0);
    static Turn turn;
    const auto now = Clock::now();
    if (turn.begin == Clock::time_point{}) {
        turn.begin = now;
        turn.last_present = now;
    }
    if (now - turn.begin >= SETTLE) {
        turn.frames.push_back(
            std::chrono::duration<double, std::milli>(now - turn.last_present).count());
        if (sample && sample->taken > turn.last_sample && sample->taken - turn.begin >= SETTLE) {
            turn.last_sample = sample->taken;
            turn.gpu.push_back(sample->ms);
        }
    }
    turn.last_present = now;
    if (now - turn.begin >= std::chrono::seconds{period == 0 ? 10U : period}) {
        const bool whole = UsesWhole();
        LOG_INFO(Render_Vulkan,
                 "Whole pipelines test | {} | frame ms: mean {:.2f} p50 {:.2f} over {} frames | "
                 "GPU busy ms: mean {:.2f} p50 {:.2f} over {} frames | {} built whole",
                 whole ? "WHOLE" : "LINKED", Mean(turn.frames), Median(turn.frames),
                 turn.frames.size(), Mean(turn.gpu), Median(turn.gpu), turn.gpu.size(),
                 g_built.load(std::memory_order_relaxed));
        if (period != 0) {
            g_use_whole.store(!whole, std::memory_order_relaxed);
        }
        turn.begin = now;
        turn.frames.clear();
        turn.gpu.clear();
    }
    return ++turn.presents % SAMPLE_EVERY == 0;
}

} // namespace Vulkan::WholePipelineTest
