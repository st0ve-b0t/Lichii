// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <limits>
#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/async_draw_policy.h"

namespace {
struct BudgetClock {
    inline static std::chrono::steady_clock::time_point current{};
    static auto now() {
        return current;
    }
};
} // namespace

TEST_CASE("Translation and driver waits share the remaining native frame budget",
          "[video_core][async_draw][native_pending]") {
    using namespace std::chrono_literals;
    BudgetClock::current = {};
    s64 remaining = 8000;
    s64 used = 0;
    const bool in_time = Vulkan::WaitWithinBudget<BudgetClock>(remaining, used, [&](auto timeout) {
        CHECK(timeout == 8ms);
        BudgetClock::current += 3ms;
        return true;
    });
    CHECK(in_time);
    const bool over_budget =
        Vulkan::WaitWithinBudget<BudgetClock>(remaining, used, [&](auto timeout) {
            CHECK(timeout == 5ms);
            BudgetClock::current += 6ms;
            return false;
        });
    CHECK_FALSE(over_budget);
    CHECK(remaining == -1000);
    CHECK(used == 9000);
    bool called = false;
    CHECK_FALSE(Vulkan::WaitWithinBudget<BudgetClock>(remaining, used, [&](auto) {
        called = true;
        return true;
    }));
    CHECK_FALSE(called);
    CHECK(Vulkan::DecideNativePending(Vulkan::NativePendingMode::Bounded, true, remaining) ==
          Vulkan::NativeDrawAction::Skip);
}

TEST_CASE("A pending translation uses a renewed frame budget and rounds partial microseconds up",
          "[video_core][async_draw][native_pending]") {
    using namespace std::chrono_literals;
    BudgetClock::current = {};
    s64 remaining = 0;
    s64 used = 100;
    CHECK(Vulkan::DecideNativePending(Vulkan::NativePendingMode::Bounded, true, remaining) ==
          Vulkan::NativeDrawAction::Skip);
    remaining = 8000; // TickFrame renews the budget while the same translation remains pending.
    CHECK(Vulkan::DecideNativePending(Vulkan::NativePendingMode::Bounded, true, remaining) ==
          Vulkan::NativeDrawAction::WaitTimed);
    const bool ready = Vulkan::WaitWithinBudget<BudgetClock>(remaining, used, [&](auto timeout) {
        CHECK(timeout == 8ms);
        BudgetClock::current += 2500ns;
        return false;
    });
    CHECK_FALSE(ready);
    CHECK(remaining == 7997);
    CHECK(used == 103);
}

TEST_CASE("Native pending draws are never discarded", "[video_core][async_draw]") {
    constexpr std::array<u32, 6> counts{0, 1, 6, 7, 4096, std::numeric_limits<u32>::max()};
    for (const bool depth : {false, true}) {
        for (const u32 indices : counts) {
            for (const u32 vertices : counts) {
                REQUIRE_FALSE(Vulkan::CanDiscardPendingDraw(true, depth, indices, vertices));
            }
        }
    }
}

TEST_CASE("Native pending draws with depth can be discarded when opted in",
          "[video_core][async_draw]") {
    REQUIRE(Vulkan::CanDiscardPendingDraw(true, true, 0, 0, true));
    REQUIRE_FALSE(Vulkan::CanDiscardPendingDraw(true, false, 7, 7, true));
    REQUIRE_FALSE(Vulkan::CanDiscardPendingDraw(true, false, 6, 100, true));
    REQUIRE_FALSE(Vulkan::CanDiscardPendingDraw(true, false, 0, 0, true));
    // The opt-in never changes non-native draws.
    REQUIRE(Vulkan::CanDiscardPendingDraw(false, true, 0, 0, true) ==
            Vulkan::CanDiscardPendingDraw(false, true, 0, 0));
    REQUIRE_FALSE(Vulkan::CanDiscardPendingDraw(false, false, 0, 0, true));
}

TEST_CASE("Star Fox font atlas draws wait even when the native wait budget is exhausted",
          "[video_core][async_draw][native_pending]") {
    constexpr std::array<u32, 4> glyph_counts{30, 96, 384, 672};
    for (const u32 count : glyph_counts) {
        const bool can_discard = Vulkan::CanDiscardPendingDraw(true, false, count, count, true);
        for (const auto mode : {Vulkan::NativePendingMode::Wait, Vulkan::NativePendingMode::Bounded,
                                Vulkan::NativePendingMode::Skip}) {
            for (const s64 budget : {8000, 0, -500}) {
                REQUIRE(Vulkan::DecideNativePending(mode, can_discard, budget) ==
                        Vulkan::NativeDrawAction::Wait);
            }
        }
    }
}

TEST_CASE("Legacy pending draws retain the async heuristic", "[video_core][async_draw]") {
    REQUIRE(Vulkan::CanDiscardPendingDraw(false, true, 0, 0));
    REQUIRE(Vulkan::CanDiscardPendingDraw(false, false, 7, 7));
    REQUIRE_FALSE(Vulkan::CanDiscardPendingDraw(false, false, 6, 100));
    REQUIRE_FALSE(Vulkan::CanDiscardPendingDraw(false, false, 100, 6));
    REQUIRE_FALSE(Vulkan::CanDiscardPendingDraw(false, false, 0, 0));
}

TEST_CASE("Pending draws that exist for their data wait for their pipeline",
          "[video_core][async_draw]") {
    REQUIRE_FALSE(Vulkan::CanDiscardPendingDraw(false, true, 0, 0, false, true));
    REQUIRE_FALSE(Vulkan::CanDiscardPendingDraw(false, false, 1024, 1024, false, true));
    REQUIRE(Vulkan::CanDiscardPendingDraw(false, false, 1024, 1024, false, false));
    REQUIRE_FALSE(Vulkan::CanDiscardPendingDraw(true, true, 0, 0, true, true));
    REQUIRE(Vulkan::CanDiscardPendingDraw(true, true, 0, 0, true, false));
}

TEST_CASE("A native draw with the Z-pass counter always on keeps bounded pending waits",
          "[video_core][async_draw][native_pending]") {
    // Ocarina of Time enables the Z-pass counter for every draw. Counting samples is not a
    // reason to wait, so its depth-tested native draws still use the bounded wait.
    const bool data_draw = Vulkan::DrawExistsForItsData(true, false);
    REQUIRE_FALSE(data_draw);
    REQUIRE(Vulkan::DrawExistsForItsData(false, false));
    REQUIRE(Vulkan::DrawExistsForItsData(true, true));
    const bool can_discard =
        Vulkan::CanDiscardPendingDraw(true, true, 4096, 4096, true, data_draw);
    REQUIRE(can_discard);
    REQUIRE(Vulkan::DecideNativePending(Vulkan::NativePendingMode::Bounded, can_discard, 8000) ==
            Vulkan::NativeDrawAction::WaitTimed);
    REQUIRE(Vulkan::DecideNativePending(Vulkan::NativePendingMode::Bounded, can_discard, 0) ==
            Vulkan::NativeDrawAction::Skip);
}

TEST_CASE("Pending mesh draws keep storage writes and occlusion counts",
          "[video_core][async_draw][native_pending]") {
    REQUIRE(Vulkan::NativeMeshAllowsSkip(false, false));
    REQUIRE_FALSE(Vulkan::NativeMeshAllowsSkip(true, false));
    REQUIRE_FALSE(Vulkan::NativeMeshAllowsSkip(false, true));
    REQUIRE_FALSE(Vulkan::NativeMeshAllowsSkip(true, true));
}

TEST_CASE("A native draw needs history on every render target it writes, through the RT map",
          "[video_core][async_draw]") {
    const auto identity = [](u32 i) { return i; };
    const auto to_rt1 = [](u32) { return 1u; };
    const auto writes_all = [](u32) { return true; };
    const auto rt0_only = [](u32 rt) { return rt == 0; };
    const auto none = [](u32) { return false; };
    // Output 0 maps to RT1: RT0's history must not let a first write into RT1 be skipped.
    REQUIRE_FALSE(Vulkan::ColorWritesHaveHistory(1, to_rt1, writes_all, rt0_only));
    REQUIRE(Vulkan::ColorWritesHaveHistory(1, to_rt1, writes_all, writes_all));
    REQUIRE(Vulkan::ColorWritesHaveHistory(1, identity, writes_all, rt0_only));
    // Two outputs, one into a target first written this frame.
    REQUIRE_FALSE(Vulkan::ColorWritesHaveHistory(2, identity, writes_all, rt0_only));
    // A masked output needs no history; a draw that writes no color is not skippable.
    REQUIRE(Vulkan::ColorWritesHaveHistory(2, identity, rt0_only, rt0_only));
    REQUIRE_FALSE(Vulkan::ColorWritesHaveHistory(2, identity, none, writes_all));
    REQUIRE_FALSE(Vulkan::ColorWritesHaveHistory(0, identity, writes_all, writes_all));
}

TEST_CASE("Kirby Air Riders always waits for the program that empties a particle emitter",
          "[video_core][async_draw][native_pending]") {
    constexpr u64 Reset = 0x7d63fb0c018396d9ULL;
    constexpr u64 Return = 0xc7f20531bb0ce7ccULL;
    using namespace Common::GameIds;
    CHECK(Vulkan::DispatchMustRun(KirbyAirRidersProgramId, Reset));
    CHECK_FALSE(Vulkan::DispatchMustRun(KirbyAirRidersProgramId, Return));
    CHECK_FALSE(Vulkan::DispatchMustRun(MarioKartWorldProgramId, Reset));
    CHECK_FALSE(Vulkan::DispatchMustRun(0, Reset));
}

TEST_CASE("WaitWithinCappedBudget caps a single pipeline wait below the remaining frame budget",
          "[video_core][async_draw][native_pending]") {
    using namespace std::chrono_literals;
    BudgetClock::current = {};
    s64 remaining = 8000;
    s64 used = 0;
    const bool capped_wait = Vulkan::WaitWithinCappedBudget<BudgetClock>(
        remaining, used, Vulkan::MaxSinglePipelineWaitUs, [&](auto timeout) {
            CHECK(timeout == 500us);
            BudgetClock::current += 500us;
            return false;
        });
    CHECK_FALSE(capped_wait);
    CHECK(remaining == 7500);
    CHECK(used == 500);

    // When remaining budget is smaller than the per-pipeline cap, use remaining budget.
    remaining = 300;
    const bool short_wait = Vulkan::WaitWithinCappedBudget<BudgetClock>(
        remaining, used, Vulkan::MaxSinglePipelineWaitUs, [&](auto timeout) {
            CHECK(timeout == 300us);
            BudgetClock::current += 200us;
            return true;
        });
    CHECK(short_wait);
    CHECK(remaining == 100);
    CHECK(used == 700);
}
