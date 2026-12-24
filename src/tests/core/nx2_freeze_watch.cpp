// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <chrono>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/nx2_activity.h"
#include "core/debugger/nx2_freeze_watch.h"

namespace {

using namespace Core::Nx2Debug;
using Common::Nx2Activity::Phase;
using What = FreezeEvent::What;

constexpr s64 Second = 1'000'000'000;

/// A game that is read once a second.
struct Game {
    Game() {
        reading.now_ns = 100 * Second;
        reading.session_start_ns = 100 * Second;
        reading.phase = Phase::Running;
        REQUIRE(detector.Update(reading).empty());
    }

    template <typename EachSecond>
    std::vector<FreezeEvent> Run(int seconds, EachSecond each) {
        std::vector<FreezeEvent> events;
        for (int i = 0; i < seconds; ++i) {
            reading.now_ns += Second;
            if (ui_runs) {
                reading.ui_beat_ns = reading.now_ns;
            }
            each(reading);
            for (const FreezeEvent& event : detector.Update(reading)) {
                events.push_back(event);
            }
        }
        return events;
    }
    std::vector<FreezeEvent> Still(int seconds) {
        return Run(seconds, [](FreezeReading&) {});
    }
    std::vector<FreezeEvent> Busy(int seconds) {
        return Run(seconds, [](FreezeReading& next) { ++next.movement.guest_runs; });
    }
    std::vector<FreezeEvent> Play(int seconds) {
        return Run(seconds, [](FreezeReading& next) {
            next.last_present_ns = next.now_ns;
            ++next.movement.guest_runs;
        });
    }

    FreezeReading reading;
    FreezeDetector detector;
    bool ui_runs = true;
};

void RequireOne(const std::vector<FreezeEvent>& events, What what, FreezeKind kind, s64 seconds) {
    REQUIRE(events.size() == 1);
    CHECK(events[0].what == what);
    CHECK(events[0].kind == kind);
    CHECK(events[0].waited_ns == seconds * Second);
}

} // Anonymous namespace

TEST_CASE("A game that stops is a freeze, sooner when nothing moves", "[core][freeze_watch]") {
    Game still;
    REQUIRE(still.Play(10).empty());
    REQUIRE(still.Still(19).empty());
    RequireOne(still.Still(1), What::Began, FreezeKind::Freeze, 20);
    REQUIRE(still.Still(600).empty());

    Game busy;
    REQUIRE(busy.Play(10).empty());
    REQUIRE(busy.Busy(119).empty());
    const auto events = busy.Busy(1);
    RequireOne(events, What::Began, FreezeKind::Freeze, 120);
    CHECK(events[0].moved.guest_runs == 120);
    CHECK(events[0].still_ns <= Second);
}

TEST_CASE("A game without a first frame gets more time", "[core][freeze_watch]") {
    Game still;
    REQUIRE(still.Still(59).empty());
    RequireOne(still.Still(1), What::Began, FreezeKind::NoFirstFrame, 60);
    RequireOne(still.Play(5), What::Recovered, FreezeKind::NoFirstFrame, 61);

    Game busy;
    REQUIRE(busy.Busy(179).empty());
    RequireOne(busy.Busy(1), What::Began, FreezeKind::NoFirstFrame, 180);
}

TEST_CASE("A game that computes without a pause is busy", "[core][freeze_watch]") {
    Game game;
    game.reading.in_guest_code = true;
    REQUIRE(game.Still(179).empty());
    RequireOne(game.Still(1), What::Began, FreezeKind::NoFirstFrame, 180);
}

TEST_CASE("A long wait that ends by itself is measured", "[core][freeze_watch]") {
    Game game;
    REQUIRE(game.Play(10).empty());
    REQUIRE(game.Still(3).empty());
    REQUIRE(game.Play(10).empty());
    REQUIRE(game.Still(11).empty());
    const auto events = game.Play(1);
    RequireOne(events, What::Recovered, FreezeKind::Freeze, 12);
    CHECK_FALSE(events[0].reported);
    CHECK(events[0].still_ns == 11 * Second);
}

TEST_CASE("Loading steps and pipeline builds are progress", "[core][freeze_watch]") {
    Game loading;
    loading.reading.phase = Phase::Loading;
    int second = 0;
    const auto steps = loading.Run(600, [&second](FreezeReading& next) {
        if (++second % 50 == 0) {
            next.last_load_step_ns = next.now_ns;
        }
    });
    for (const FreezeEvent& event : steps) {
        CHECK(event.what == What::Recovered);
        CHECK_FALSE(event.reported);
    }

    Game built;
    REQUIRE(built.Play(5).empty());
    REQUIRE(built
                .Run(600,
                     [&second](FreezeReading& next) {
                         if (++second % 15 == 0) {
                             ++next.movement.pipelines_built;
                         }
                     })
                .empty());

    Game stuck;
    REQUIRE(stuck.Play(5).empty());
    stuck.reading.build_since_ns = stuck.reading.now_ns + Second;
    REQUIRE(stuck.Still(300).empty());
    REQUIRE(stuck.Still(25).size() == 1);
}

TEST_CASE("A game that loads again gets the time for a first frame again",
          "[core][freeze_watch]") {
    Game game;
    REQUIRE(game.Play(5).empty());
    REQUIRE(game.Run(1, [](FreezeReading& next) { next.last_load_step_ns = next.now_ns; }).empty());
    REQUIRE(game.Still(59).empty());
    RequireOne(game.Still(1), What::Began, FreezeKind::NoFirstFrame, 60);
}

TEST_CASE("Pauses, applets, captures and sleep are not freezes", "[core][freeze_watch]") {
    Game game;
    REQUIRE(game.Play(5).empty());
    game.reading.phase = Phase::Paused;
    REQUIRE(game.Still(600).empty());
    game.reading.phase = Phase::Running;
    REQUIRE(game.Still(19).empty());
    REQUIRE(game.Play(1).size() == 1);

    game.reading.picture_held = true;
    REQUIRE(game.Still(600).empty());
    game.reading.picture_held = false;
    REQUIRE(game.Still(19).empty());

    game.reading.now_ns += 3600 * Second;
    REQUIRE(game.Still(19).empty());
    REQUIRE(game.Still(5).size() == 1);

    game.reading.phase = Phase::None;
    const auto closed = game.Still(1);
    REQUIRE(closed.size() == 1);
    CHECK(closed[0].what == What::Ended);
    REQUIRE(game.Still(600).empty());
}

TEST_CASE("A reported freeze outlasts sleep and a capture", "[core][freeze_watch]") {
    Game game;
    REQUIRE(game.Play(5).empty());
    REQUIRE(game.Busy(120).size() == 1);
    game.reading.picture_held = true;
    REQUIRE(game.Still(30).empty());
    game.reading.picture_held = false;
    game.reading.now_ns += 60 * Second;
    REQUIRE(game.Still(30).empty());
    const auto events = game.Play(1);
    REQUIRE(events.size() == 1);
    CHECK(events[0].what == What::Recovered);
    CHECK(events[0].reported);
    CHECK(events[0].moved.guest_runs == 121);
}

TEST_CASE("A window that doesn't react is a freeze of its own", "[core][freeze_watch]") {
    Game game;
    REQUIRE(game.Play(5).empty());
    game.ui_runs = false;
    REQUIRE(game.Play(14).empty());
    RequireOne(game.Play(1), What::Began, FreezeKind::UiFreeze, 15);
    REQUIRE(game.Play(30).empty());
    game.ui_runs = true;
    RequireOne(game.Play(5), What::Recovered, FreezeKind::UiFreeze, 46);
}

TEST_CASE("A new game starts from nothing", "[core][freeze_watch]") {
    Game game;
    REQUIRE(game.Play(5).empty());
    REQUIRE(game.Still(15).empty());
    game.reading.session_start_ns = game.reading.now_ns;
    game.reading.last_present_ns = 0;
    game.reading.movement = {};
    REQUIRE(game.Still(59).empty());
}

TEST_CASE("The picture is held from Begin to End", "[core][freeze_watch]") {
    using namespace Common::Nx2Activity;
    REQUIRE_FALSE(PictureHeld());
    {
        PictureHold hold;
        hold.Begin();
        hold.Begin();
        REQUIRE(PictureHeld());
        hold.End();
        REQUIRE_FALSE(PictureHeld());
        hold.End();
        REQUIRE_FALSE(PictureHeld());
        hold.Begin();
    }
    REQUIRE_FALSE(PictureHeld());
}

TEST_CASE("The watch ends at once", "[core][freeze_watch]") {
    const auto start = std::chrono::steady_clock::now();
    {
        FreezeWatch watch{[](const FreezeWatch::Notice&) {}};
        watch.Beat();
    }
    REQUIRE(std::chrono::steady_clock::now() - start < std::chrono::milliseconds{900});
}
