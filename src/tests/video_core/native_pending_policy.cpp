// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/async_draw_policy.h"
#include "video_core/renderer_vulkan/pipeline_build.h"
#include "video_core/shader_jobs.h"

using Vulkan::DecideNativePending;
using Vulkan::NativeDrawAction;
using Vulkan::NativePendingMode;
using Vulkan::WaitWithinBudget;

TEST_CASE("Wait mode never skips or times out", "[video_core][native_pending]") {
    REQUIRE(DecideNativePending(NativePendingMode::Wait, true, 8000) == NativeDrawAction::Wait);
    REQUIRE(DecideNativePending(NativePendingMode::Wait, false, 0) == NativeDrawAction::Wait);
}

TEST_CASE("Skip mode skips what the heuristic allows", "[video_core][native_pending]") {
    REQUIRE(DecideNativePending(NativePendingMode::Skip, true, 8000) == NativeDrawAction::Skip);
    REQUIRE(DecideNativePending(NativePendingMode::Skip, false, 8000) == NativeDrawAction::Wait);
}

TEST_CASE("Bounded mode waits while budget remains, then skips", "[video_core][native_pending]") {
    REQUIRE(DecideNativePending(NativePendingMode::Bounded, true, 1) ==
            NativeDrawAction::WaitTimed);
    REQUIRE(DecideNativePending(NativePendingMode::Bounded, true, 0) == NativeDrawAction::Skip);
    REQUIRE(DecideNativePending(NativePendingMode::Bounded, true, -500) == NativeDrawAction::Skip);
}

TEST_CASE("Bounded mode still waits fully for draws that cannot be skipped",
          "[video_core][native_pending]") {
    REQUIRE(DecideNativePending(NativePendingMode::Bounded, false, 8000) ==
            NativeDrawAction::Wait);
    REQUIRE(DecideNativePending(NativePendingMode::Bounded, false, 0) == NativeDrawAction::Wait);
}

TEST_CASE("A slow build costs each frame at most its Bounded budget",
          "[video_core][native_pending]") {
    using namespace std::chrono_literals;
    // A driver compile that outlasts every frame below, like the multi-second ones in player logs.
    // The deadline ends it for a frame that waits for all of it. Declared before the scheduler,
    // whose worker reads it.
    std::atomic<bool> finish{};
    VideoCommon::ShaderJobScheduler scheduler{
        {.cpu_threads = 1, .driver_threads = 1, .name = "PendingTest"}};
    const Vulkan::PipelineBuildQueue queue{.jobs = &scheduler};
    Vulkan::PipelineBuild build{queue, [&finish] {
        const auto deadline = std::chrono::steady_clock::now() + 10s;
        while (!finish && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(1ms);
        }
    }};
    constexpr s64 budget_us = 8000;
    constexpr int frames = 40;
    s64 used_us{};
    std::vector<std::chrono::steady_clock::duration> frame_times;
    for (int frame = 0; frame < frames; ++frame) {
        const auto frame_begin = std::chrono::steady_clock::now();
        s64 budget_left_us = budget_us;
        s64 asked_us{};
        // Each frame's draws and dispatches of the pipeline: the first waits out the budget, the
        // rest are skipped.
        for (int lookup = 0; lookup < 4; ++lookup) {
            REQUIRE_FALSE(build.IsBuilt());
            const auto action =
                DecideNativePending(NativePendingMode::Bounded, true, budget_left_us);
            if (action == NativeDrawAction::Skip) {
                continue;
            }
            REQUIRE(action == NativeDrawAction::WaitTimed);
            WaitWithinBudget(budget_left_us, used_us, [&](std::chrono::microseconds timeout) {
                asked_us += timeout.count();
                return build.WaitFor(timeout);
            });
        }
        // A wait may end a little early, and the next one then asks for the rest.
        REQUIRE(asked_us < 2 * budget_us);
        frame_times.push_back(std::chrono::steady_clock::now() - frame_begin);
        std::this_thread::sleep_for(8ms);
    }
    finish = true;
    build.Wait();
    REQUIRE(build.IsBuilt());
    // The median: a busy machine can stall any single frame.
    std::ranges::nth_element(frame_times, frame_times.begin() + frames / 2);
    REQUIRE(frame_times[frames / 2] < 8ms + 50ms);
    REQUIRE(used_us <= frames * (budget_us + 50000));
}
