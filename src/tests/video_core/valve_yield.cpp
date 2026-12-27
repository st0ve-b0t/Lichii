// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <atomic>
#include <chrono>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "video_core/front_sleep.h"
#include "video_core/nx2.h"
#include "video_core/nx2_release_times.h"

using Tegra::Nx2SemaphoreWaiters;
using VideoCommon::FrontSleep;
namespace ReleaseTimes = VideoCommon::ReleaseTimes;

TEST_CASE("A waiter is ready from its latch until it goes on", "[video_core][valve_yield]") {
    Nx2SemaphoreWaiters waiters;
    int a{}, b{};
    REQUIRE(waiters.Add(&a, 0x1000, 5, Nx2SemaphoreWaiters::AcquireGequal));
    REQUIRE(waiters.Add(&b, 0x1000, 6, Nx2SemaphoreWaiters::AcquireGequal));
    CHECK_FALSE(waiters.AnyReady());
    waiters.OnWrite(0x1000, 5);
    waiters.OnWrite(0x1000, 5);
    CHECK(waiters.AnyReady());
    waiters.OnWrite(0x1000, 6);
    waiters.Remove(&a);
    CHECK(waiters.AnyReady());
    // Waiting again takes the slot's latch away.
    REQUIRE(waiters.Add(&b, 0x1000, 7, Nx2SemaphoreWaiters::AcquireGequal));
    CHECK_FALSE(waiters.AnyReady());
    waiters.OnWrite(0x1000, 7);
    waiters.Remove(&b);
    waiters.Remove(&b);
    CHECK_FALSE(waiters.AnyReady());
}

TEST_CASE("A stored word that meets a waiter is seen and left to WordStored",
          "[video_core][valve_yield]") {
    Nx2SemaphoreWaiters waiters;
    int owner{};
    alignas(4) u32 word = 1;
    REQUIRE(waiters.Add(&owner, 0x1000, 5, Nx2SemaphoreWaiters::AcquireGequal, &word));
    CHECK_FALSE(waiters.WordMet());
    word = 3;
    CHECK_FALSE(waiters.WordMet());
    word = 5;
    CHECK(waiters.WordMet());
    CHECK(waiters.WordMet());
    CHECK(waiters.WordStored());
    CHECK_FALSE(waiters.WordMet());
    waiters.Remove(&owner);
}

TEST_CASE("A release ends the sleep of a drain that may yield", "[video_core][valve_yield]") {
    // Nothing else wakes the front here: a lost wake-up hangs the test.
    Nx2SemaphoreWaiters waiters;
    FrontSleep sleep;
    int owner{};
    std::atomic<u32> turn{};
    constexpr u32 Rounds = 20000;
    std::thread releaser{[&] {
        for (u32 round = 1; round <= Rounds; ++round) {
            while (turn.load(std::memory_order_acquire) != round) {
                std::this_thread::yield();
            }
            for (u32 i = 0; i < round % 97; ++i) {
                std::atomic_signal_fence(std::memory_order_seq_cst);
            }
            waiters.OnWrite(0x1000, round);
        }
    }};
    for (u32 round = 1; round <= Rounds; ++round) {
        REQUIRE(waiters.Add(&owner, 0x1000, round, Nx2SemaphoreWaiters::AcquireEqual));
        turn.store(round, std::memory_order_release);
        while (!waiters.AnyReady()) {
            sleep.SleepInterruptibly({~u64{0} >> 2, true, false},
                                     [&](const FrontSleep::For&) { return waiters.AnyReady(); });
        }
        CHECK(waiters.Latched(&owner));
        waiters.Remove(&owner);
    }
    releaser.join();
}

TEST_CASE("Long resumes are split by what the front did", "[video_core][valve_yield]") {
    using ReleaseTimes::Doing;
    ReleaseTimes::FrontLog log;
    int own{}, other{};
    log.Add({0, 90, &other, Doing::Valve}); // Over before the word landed
    log.Add({95, 120, &other, Doing::Valve});
    log.Add({130, 140, &own, Doing::Valve});
    log.Add({150, 180, nullptr, Doing::Lists});
    const auto did = log.Since(100, 200, &own);
    CHECK(did[static_cast<size_t>(Doing::Valve)] == 20);
    CHECK(did[static_cast<size_t>(Doing::OwnValve)] == 10);
    CHECK(did[static_cast<size_t>(Doing::Lists)] == 30);
    CHECK(did[static_cast<size_t>(Doing::Commands)] == 40);

    ReleaseTimes::LongResumes longer;
    longer.Add(did);
    CHECK(longer.mostly[static_cast<size_t>(Doing::Commands)] == 1);
}
