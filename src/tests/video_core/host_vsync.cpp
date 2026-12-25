// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <chrono>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "common/nextendo.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "video_core/host_vsync.h"

namespace HostVsync = VideoCore::HostVsync;
using namespace std::chrono_literals;

TEST_CASE("HostVsync counts timer starts against the FPS limit", "[video_core][host_vsync]") {
    HostVsync::Reset();
    const int owner = 0;
    int starts = 0;
    HostVsync::AddListener(&owner, [&] { ++starts; });
    HostVsync::SetPacing(&owner, true, 20);
    HostVsync::StartFrame();
    REQUIRE(starts == 1);

    // The display stops for over two 50 ms intervals: the timer starts the next frame.
    std::this_thread::sleep_for(110ms);
    const auto before_timer = HostVsync::Clock::now();
    REQUIRE(HostVsync::TimerTick(&owner, 16ms, [&] { ++starts; }));
    REQUIRE(starts == 2);

    // A frame reaching the display right after waits out the limit from the timer's start.
    const auto next = HostVsync::NextStart(before_timer);
    REQUIRE(next.has_value());
    REQUIRE(*next >= before_timer + 50ms);

    // The timer keeps stepping in while the display stays silent.
    std::this_thread::sleep_for(110ms);
    REQUIRE(HostVsync::TimerTick(&owner, 16ms, [&] { ++starts; }));
    REQUIRE(starts == 3);
    HostVsync::Reset();
}

TEST_CASE("HostVsync stays active while Nextendo is disabled", "[video_core][host_vsync]") {
    const bool saved = Settings::values.nextendo_enabled.GetValue();
    SCOPE_EXIT {
        Settings::values.nextendo_enabled = saved;
        HostVsync::Reset();
    };
    Settings::values.nextendo_enabled = true;
    const Common::Nextendo::GameOnlinePlay game;
    Common::Nextendo::GameConnection connection;
    const auto start = HostVsync::Clock::now() - 2 * Common::Nextendo::GameConnection::Grace;
    const int owner = 0;
    int starts = 0;
    HostVsync::Reset();
    HostVsync::AddListener(&owner, [&] { ++starts; });
    HostVsync::SetPacing(&owner, true, 120);
    REQUIRE(HostVsync::NextStart(start));

    connection.Connect(start);
    CHECK(HostVsync::Active());
    CHECK(HostVsync::NextStart(start));
    HostVsync::StartFrame();
    CHECK(starts == 1);
}

TEST_CASE("HostVsync leaves the frames to the timer when asked", "[video_core][host_vsync]") {
    auto& timer_start = HostVsync::TimerStartSwitch();
    const bool saved = timer_start.On();
    SCOPE_EXIT {
        timer_start.Set(saved);
        HostVsync::Reset();
    };
    HostVsync::Reset();
    const int owner = 0;
    int starts = 0;
    const auto tick = [&] { return HostVsync::TimerTick(&owner, 1s, [&] { ++starts; }); };
    HostVsync::AddListener(&owner, [&] { ++starts; });
    HostVsync::SetPacing(&owner, true, 0);

    // Off: right after a start by the display the timer keeps quiet.
    timer_start.Set(false);
    HostVsync::StartFrame();
    CHECK(HostVsync::NextStart(HostVsync::Clock::now()));
    CHECK_FALSE(tick());
    CHECK(starts == 1);

    // On: every tick starts a frame and is counted, and the display starts none. The swapchain
    // keeps its present ids (Active).
    timer_start.Set(true);
    const auto counted = HostVsync::g_timer_starts.load();
    CHECK(HostVsync::Active());
    CHECK_FALSE(HostVsync::NextStart(HostVsync::Clock::now()));
    CHECK(tick());
    CHECK(tick());
    CHECK(starts == 3);
    CHECK(HostVsync::g_timer_starts.load() == counted + 2);

    // Off again: the display takes over at its next start.
    timer_start.Set(false);
    CHECK(HostVsync::NextStart(HostVsync::Clock::now()));
    HostVsync::StartFrame();
    CHECK_FALSE(tick());
    CHECK(starts == 4);

    // A listener the display does not pace had the timer anyway: not counted.
    timer_start.Set(true);
    HostVsync::SetPacing(&owner, false, 0);
    CHECK(tick());
    CHECK(HostVsync::g_timer_starts.load() == counted + 2);
}
