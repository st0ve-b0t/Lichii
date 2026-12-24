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
    REQUIRE(player.lines.size() == 3);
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
