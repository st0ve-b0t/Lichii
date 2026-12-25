// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <random>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "common/scope_exit.h"
#include "video_core/front_sleep.h"

namespace {
using VideoCommon::FrontSleep;

/// The split's positions: the back consumes, GPURender plays behind it.
struct Positions {
    std::atomic<u64> consumed{};
    std::atomic<u64> played{};
    std::atomic<bool> quiet{};
    FrontSleep sleep;

    [[nodiscard]] bool Reached(const FrontSleep::For& wait, u64 lead) const {
        const u64 target = wait.target - std::min(wait.target, lead);
        const auto& position = wait.on_engine ? consumed : played;
        return position.load() >= target && (!wait.idle || quiet.load());
    }
    void Notify() {
        sleep.Notify([this](const FrontSleep::For& wait) { return Reached(wait, FrontSleep::Lead); });
    }
    void Wait(const FrontSleep::For& wait) {
        while (!Reached(wait, 0)) {
            sleep.Sleep(wait, [this](const FrontSleep::For& now) { return Reached(now, 0); });
        }
    }
};
} // namespace

TEST_CASE("A sleeping front is only woken near what it waits for", "[video_core][front_sleep]") {
    auto& due = VideoCommon::FrontWakeDueSwitch();
    const bool before = due.On();
    SCOPE_EXIT {
        due.Set(before);
    };
    Positions positions;
    CHECK_FALSE(positions.sleep.Notify([](const auto&) { return true; })); // nobody sleeps

    std::atomic<bool> asleep{};
    std::thread front{[&] {
        positions.sleep.Sleep({1000, true, true}, [&](const FrontSleep::For&) {
            asleep = true;
            return false;
        });
    }};
    while (!asleep) {
        std::this_thread::yield();
    }
    due.Set(true);
    const u64 spared = VideoCommon::g_front_wakes_spared.load();
    CHECK_FALSE(positions.sleep.Notify([](const FrontSleep::For& wait) {
        CHECK(wait.target == 1000);
        CHECK(wait.idle);
        CHECK(wait.on_engine);
        return false;
    }));
    CHECK(VideoCommon::g_front_wakes_spared.load() == spared + 1);
    due.Set(false);
    CHECK(positions.sleep.Notify([](const auto&) { return false; }));
    front.join();
}

TEST_CASE("No wake-up is lost while the switch flips", "[video_core][front_sleep]") {
    auto& due = VideoCommon::FrontWakeDueSwitch();
    const bool before = due.On();
    SCOPE_EXIT {
        due.Set(before);
    };
    constexpr u64 Rounds = 5'000;
    Positions positions;
    std::atomic<u64> asked{};
    std::atomic<u64> round_done{};
    std::thread back{[&] {
        std::mt19937 random{1};
        u64 at = 0;
        for (u64 round = 1; round <= Rounds; ++round) {
            while (asked.load() < round) {
                std::this_thread::yield();
            }
            positions.quiet.store(false);
            due.Set(round % 5 != 0);
            while (at < round * 1000) {
                at = std::min(round * 1000, at + 1 + random() % 300);
                positions.consumed.store(at);
                positions.Notify();
            }
            positions.quiet.store(true);
            positions.Notify();
            while (round_done.load() < round) {
                std::this_thread::yield();
            }
        }
    }};
    std::thread render{[&] {
        std::mt19937 random{2};
        for (u64 at = 0; at < Rounds * 1000;) {
            const u64 limit = positions.consumed.load();
            if (at < limit) {
                at = std::min(limit, at + 1 + random() % 200);
                positions.played.store(at);
                positions.Notify();
            } else {
                std::this_thread::yield();
            }
        }
    }};
    std::mt19937 random{3};
    for (u64 round = 1; round <= Rounds; ++round) {
        asked.store(round);
        const u64 end = round * 1000;
        positions.Wait({end - random() % 900, false, random() % 2 != 0});
        positions.Wait({end, true, random() % 2 != 0});
        positions.Wait({end, false, false});
        round_done.store(round);
    }
    back.join();
    render.join();
}
