// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <chrono>
#include <stdexcept>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "common/scope_exit.h"
#include "video_core/nx2_lend_stats.h"
#include "video_core/nx2_render_follower.h"

using namespace VideoCommon::Nx2LendStats;
using VideoCommon::Nx2RenderFollower;

namespace {
const char* const FileA = "vk_rasterizer.cpp";
const char* const FileB = "gpu_split.cpp";
const char* const FnA = "FlushQueryResults";
const char* const FnB = "WaitRender";

/// Runs measure(hold, sample), where the render thread is busy for "hold", until the sample shows
/// a wait that slept. A busy machine can delay the engine side past a short hold, so the hold
/// grows. Without a working sample every attempt fails and the last one is returned.
template <typename Measure>
Nx2RenderFollower::WaitSample SampleOfASleep(Measure&& measure) {
    Nx2RenderFollower::WaitSample sample;
    for (std::chrono::milliseconds hold{5}; hold < std::chrono::seconds{3}; hold *= 4) {
        measure(hold, sample);
        if (sample.waited && sample.called_atomic_wait && sample.ns > 0) {
            break;
        }
    }
    return sample;
}

void PlayAll(Nx2RenderFollower& follower) {
    while (follower.PlayNext() != Nx2RenderFollower::Kind::Stop) {
    }
}
} // namespace

TEST_CASE("Lend stats: a measured wait fills its sample", "[video_core][nx2_lend_stats]") {
    Nx2RenderFollower follower{std::chrono::nanoseconds{0}};
    std::jthread render{[&] { PlayAll(follower); }};
    SCOPE_EXIT {
        follower.Stop();
    };
    auto sample = SampleOfASleep([&](std::chrono::milliseconds hold, auto& out) {
        follower.Post(0, [hold] { std::this_thread::sleep_for(hold); });
        follower.Wait(out);
    });
    CHECK(sample.waited);
    CHECK(sample.called_atomic_wait);
    CHECK(sample.ns > 0);

    // Nothing is pending now: the used sample is cleared and stays empty.
    CHECK_FALSE(follower.Wait(sample));
    CHECK_FALSE(sample.waited);
    CHECK_FALSE(sample.called_atomic_wait);
    CHECK(sample.ns == 0);
}

TEST_CASE("Lend stats: a measured lend fills its sample when the call throws",
          "[video_core][nx2_lend_stats]") {
    Nx2RenderFollower follower{std::chrono::nanoseconds{0}};
    std::jthread render{[&] { PlayAll(follower); }};
    SCOPE_EXIT {
        follower.Stop();
    };
    const auto hold_then_throw = [](void* hold) {
        std::this_thread::sleep_for(*static_cast<std::chrono::milliseconds*>(hold));
        throw std::runtime_error{"lent call"};
    };
    auto sample = SampleOfASleep([&](std::chrono::milliseconds hold, auto& out) {
        CHECK_THROWS_AS(follower.Lend(0, hold_then_throw, &hold, out), std::runtime_error);
    });
    CHECK(sample.waited);
    CHECK(sample.called_atomic_wait);
    CHECK(sample.ns > 0);

    // The error was handed over once: the next lend runs normally.
    bool ran = false;
    follower.Lend(0, [](void* argument) { *static_cast<bool*>(argument) = true; }, &ran, sample);
    CHECK(ran);
}

TEST_CASE("Lend stats: waits are kept per site and kind", "[video_core][nx2_lend_stats]") {
    WaitTable table;
    table.Note(FileA, FnA, 10, WaitKind::Lend, 1000, false);
    table.Note(FileA, FnA, 10, WaitKind::Lend, 3000, true);
    table.Note(FileA, FnA, 11, WaitKind::Lend, 10, false); // another line is another row
    table.Note(FileB, FnB, 20, WaitKind::Join, 500, true);
    table.Note(FileB, "GuardPools", 30, WaitKind::Guard, 7, false);

    WaitTable::Deltas deltas;
    const std::size_t taken = table.Take(deltas);
    REQUIRE(taken == 4);
    WaitTable::SortByTime(deltas, taken);
    CHECK(deltas[0].row->function.load() == FnA);
    CHECK(deltas[0].row->line.load() == 10);
    CHECK(deltas[0].count == 2);
    CHECK(deltas[0].called_atomic_wait == 1);
    CHECK(deltas[0].ns == 4000);
    CHECK(deltas[0].longest_ns == 3000);
    // The log line uses these wait totals and the tick count. It has no wall-clock seconds.
    CHECK(deltas[1].row->function.load() == FnB);
    CHECK(deltas[1].ns == 500);
    CHECK(deltas[1].called_atomic_wait == 1);
    CHECK(deltas[2].row->line.load() == 11);
    CHECK(deltas[3].row->kind.load() == static_cast<u8>(WaitKind::Guard));
    CHECK(deltas[3].count == 1);
    for (std::size_t i = 0; i < taken; ++i) {
        CHECK_FALSE(table.IsRest(deltas[i].row));
    }
}

TEST_CASE("Lend stats: a line reports only what came since the last one",
          "[video_core][nx2_lend_stats]") {
    WaitTable table;
    WaitTable::Deltas deltas;
    CHECK(table.Take(deltas) == 0);
    table.Note(FileA, FnA, 1, WaitKind::Lend, 100, true);
    REQUIRE(table.Take(deltas) == 1);
    CHECK(deltas[0].count == 1);
    CHECK(table.Take(deltas) == 0);
    table.Note(FileA, FnA, 1, WaitKind::Lend, 40, false);
    table.Note(FileA, FnA, 1, WaitKind::Lend, 60, false);
    REQUIRE(table.Take(deltas) == 1);
    CHECK(deltas[0].count == 2);
    CHECK(deltas[0].called_atomic_wait == 0);
    CHECK(deltas[0].ns == 100);
    CHECK(deltas[0].longest_ns == 60);
    CHECK(deltas[0].row->count.load() == 3);
    CHECK(deltas[0].row->ns.load() == 200);
}

TEST_CASE("Lend stats: sites beyond the table are counted together",
          "[video_core][nx2_lend_stats]") {
    WaitTable table;
    for (u32 i = 0; i < MaxWaitRows + 8; ++i) {
        table.Note(FileA, FnA, i, WaitKind::Lend, 10 + i, false);
    }
    WaitTable::Deltas deltas;
    const std::size_t taken = table.Take(deltas);
    REQUIRE(taken == MaxWaitRows + 1);
    WaitTable::SortByTime(deltas, taken);
    std::size_t rest_rows = 0;
    u64 count = 0;
    for (std::size_t i = 0; i < taken; ++i) {
        count += deltas[i].count;
        if (table.IsRest(deltas[i].row)) {
            ++rest_rows;
            CHECK(deltas[i].count == 8);
        }
    }
    CHECK(rest_rows == 1);
    CHECK(count == MaxWaitRows + 8);
    for (std::size_t i = 1; i < taken; ++i) {
        CHECK(deltas[i - 1].ns >= deltas[i].ns);
    }
}

TEST_CASE("Lend stats: reset clears every row", "[video_core][nx2_lend_stats]") {
    WaitTable table;
    table.Note(FileA, FnA, 1, WaitKind::Lend, 50, true);
    table.Reset();
    WaitTable::Deltas deltas;
    CHECK(table.Take(deltas) == 0);
    table.Note(FileB, FnB, 2, WaitKind::Join, 9, false);
    REQUIRE(table.Take(deltas) == 1);
    CHECK(deltas[0].row->function.load() == FnB);
    CHECK(deltas[0].ns == 9);
}

TEST_CASE("Lend stats: the same source coordinate can have two wait kinds",
          "[video_core][nx2_lend_stats]") {
    WaitTable table;
    table.Note(FileA, FnA, 10, WaitKind::Join, 100, false);
    table.Note(FileA, FnA, 10, WaitKind::Guard, 200, true);
    WaitTable::Deltas deltas;
    const auto taken = table.Take(deltas);
    REQUIRE(taken == 2);
    WaitTable::SortByTime(deltas, taken);
    CHECK(deltas[0].row->kind.load() == static_cast<u8>(WaitKind::Guard));
    CHECK(deltas[1].row->kind.load() == static_cast<u8>(WaitKind::Join));
}

TEST_CASE("Lend stats: a row with any changed field is reported", "[video_core][nx2_lend_stats]") {
    WaitTable table;
    table.Note(FileA, FnA, 1, WaitKind::Lend, 50, false);
    WaitTable::Deltas deltas;
    REQUIRE(table.Take(deltas) == 1);
    auto& row = const_cast<WaitRow&>(*deltas[0].row);

    row.called_atomic_wait.fetch_add(1, std::memory_order_relaxed);
    REQUIRE(table.Take(deltas) == 1);
    CHECK(deltas[0].count == 0);
    CHECK(deltas[0].called_atomic_wait == 1);

    row.ns.fetch_add(25, std::memory_order_relaxed);
    REQUIRE(table.Take(deltas) == 1);
    CHECK(deltas[0].count == 0);
    CHECK(deltas[0].ns == 25);

    row.longest_ns.store(25, std::memory_order_relaxed);
    REQUIRE(table.Take(deltas) == 1);
    CHECK(deltas[0].count == 0);
    CHECK(deltas[0].longest_ns == 25);
    CHECK(table.Take(deltas) == 0);
}

TEST_CASE("Lend stats: a snapshot carries wait totals and no wall-clock duration",
          "[video_core][nx2_lend_stats]") {
    WaitTable table;
    table.Note(FileA, FnA, 1, WaitKind::Lend, 1500, true);
    WaitTable::Deltas deltas;
    REQUIRE(table.Take(deltas) == 1);
    CHECK(deltas[0].count == 1);
    CHECK(deltas[0].called_atomic_wait == 1);
    CHECK(deltas[0].ns == 1500);
    CHECK(deltas[0].longest_ns == 1500);
}
