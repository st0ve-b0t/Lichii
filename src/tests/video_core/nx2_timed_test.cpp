// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/nx2_timed_test.h"

namespace {

struct Player {
    std::vector<std::string> lines;
    std::vector<bool> measured;
    bool settled{true};
    u64 now{1'000'000'000};
    u64 draws{};
    VideoCommon::Nx2TimedTest test{
        20.0, [this](const std::string& line) { lines.push_back(line.substr(0, line.find(' '))); },
        [this](bool on) { measured.push_back(on); }, [this] { return settled; }};

    /// Changes between two pictures every 5 s.
    void Wander(double seconds, u64 one, u64 other) {
        for (double at = 0.0; at < seconds; at += 10.0) {
            Play(5.0, one);
            Play(5.0, other);
        }
    }
    void Play(double seconds, u64 per_frame) {
        for (int frame = 0; frame < static_cast<int>(seconds * 50.0); ++frame) {
            now += 20'000'000;
            draws += per_frame;
            test.Frame(now, draws);
        }
    }
};

} // Anonymous namespace

TEST_CASE("Nx2TimedTest: says when it starts and when the time is up", "[video_core]") {
    Player player;
    player.Play(30.0, 100); // A menu
    REQUIRE(player.lines == std::vector<std::string>{"WAITING"});
    player.Play(15.0, 2200);
    REQUIRE(player.lines.back() == "STARTED");
    player.Play(12.0, 2210);
    REQUIRE(player.lines.size() == 2);
    player.settled = false;
    player.Play(14.0, 2200);
    REQUIRE(player.lines.size() == 2);
    REQUIRE(player.measured == std::vector<bool>{false, true, false});
    player.settled = true;
    player.Play(1.0, 2200);
    REQUIRE(player.lines.back().starts_with("FINISHED"));
    player.Play(100.0, 2200);
    REQUIRE(player.lines.size() == 4); // FRAMES and FINISHED came together
}

TEST_CASE("Nx2TimedTest: the time stops while the picture is another", "[video_core]") {
    Player player;
    player.Play(13.0, 2200);
    player.Play(4.0, 2200);
    player.Play(6.0, 3000);
    REQUIRE(player.lines == std::vector<std::string>{"WAITING", "STARTED", "PAUSED:"});
    player.Play(16.0, 2200);
    REQUIRE(player.lines.back() == "STARTED");
    player.Play(5.0, 2200);
    REQUIRE(player.lines.back() == "STARTED");
    player.Play(8.0, 2200);
    REQUIRE(player.lines.back().starts_with("FINISHED"));
}

TEST_CASE("Nx2TimedTest: a picture that never gets steady is measured all the same",
          "[video_core]") {
    Player player;
    player.Wander(100.0, 2150, 2300);
    REQUIRE(player.lines == std::vector<std::string>{"WAITING", "WAITING"});
    player.Wander(40.0, 2150, 2300);
    REQUIRE(player.lines.back() == "STARTED");
    player.Wander(40.0, 2150, 2300);
    REQUIRE(player.lines.back().starts_with("FINISHED"));

    // Walking around takes longer to give up on.
    Player walker;
    walker.Wander(200.0, 1500, 3000);
    REQUIRE(walker.lines.back() == "WAITING");
    walker.Wander(60.0, 1500, 3000);
    REQUIRE(walker.lines.back() == "STARTED");
    walker.Wander(40.0, 1500, 3000);
    REQUIRE(walker.lines.back().starts_with("FINISHED"));
}

TEST_CASE("Nx2TimedTest: a pause ends as well, a menu only reminds", "[video_core]") {
    Player player;
    player.Play(17.0, 2200);
    player.Wander(100.0, 3000, 3300);
    REQUIRE(player.lines == std::vector<std::string>{"WAITING", "STARTED", "PAUSED:", "WAITING"});
    player.Wander(80.0, 3000, 3300);
    REQUIRE(player.lines.back().starts_with("FINISHED"));

    Player menu;
    menu.Play(1800.0, 100);
    REQUIRE(menu.lines.size() > 25);
    REQUIRE(menu.lines.size() < 35);
    REQUIRE(menu.lines.back() == "WAITING");
    menu.Play(15.0, 2200);
    REQUIRE(menu.lines.back() == "STARTED");
}
