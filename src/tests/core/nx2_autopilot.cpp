// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/debugger/nx2_autopilot.h"

namespace {

using namespace Core::Autopilot;

constexpr u64 A = 1;
constexpr s32 Full = 0x7fff;

/// A small game: a logo, a moving title, a file menu, a loading screen, and a forest to walk in.
/// Its boot and loads take as long as the test says, and frames as long as the machine needs.
struct Game {
    enum class Place { Boot, Title, Menu, Loading, Forest, Error };

    double boot{8.0};
    double load{6.0};
    double fps{40.0};
    u32 swallow{};      ///< Presses the title ignores
    double drift{};     ///< Where the walk starts
    double speed{2.0};   ///< Of a walk
    double wall_at{1e9}; ///< Something in the way
    bool error{};        ///< A window nobody recorded, instead of the menu

    Place place{Place::Boot};
    double now{100.0};
    double entered{100.0};
    double frame{};
    double x{};
    double angle{}; ///< Of the camera, turned once a frame like the game does it
    double walked{};
    u64 presents{};
    u64 draws{};
    double picture_at{};
    bool held{};
    u32 presses_loading{};
    u32 presses{};
    std::mt19937 noise{1};

    void Go(Place to) {
        place = to;
        entered = now;
    }
    u64 DrawsAFrame() const {
        switch (place) {
        case Place::Boot:
            return 20;
        case Place::Title:
            return 700 + static_cast<u64>(100.0 * std::sin(now));
        case Place::Menu:
        case Place::Error:
            return 200;
        case Place::Loading:
            return 60;
        case Place::Forest:
            return 2200 + static_cast<u64>(30.0 * x + 8.0 * angle);
        }
        return 0;
    }
    Picture Show() {
        Picture picture;
        for (u32 y = 0; y < Picture::Height; ++y) {
            for (u32 column = 0; column < Picture::Width; ++column) {
                double value = 0.0;
                if (place == Place::Title) {
                    value = 128.0 + 90.0 * std::sin(column * 0.4 + now * 2.0) * std::cos(y * 0.5);
                } else if (place == Place::Menu) {
                    value = column < 16 ? 200.0 : 40.0;
                } else if (place == Place::Error) {
                    value = y < 9 ? 230.0 : 90.0;
                } else if (place == Place::Loading) {
                    value = 5.0;
                } else if (place == Place::Forest) {
                    value = 120.0 + 80.0 * std::sin((column + x * 4.0 + angle * 0.45) * 0.5) * std::cos(y * 0.6) +
                            static_cast<double>(noise() % 5);
                }
                picture.luma[y * Picture::Width + column] = static_cast<u8>(value);
            }
        }
        return picture;
    }
    /// 4 ms with `input` held.
    Moment Step(const Input& input) {
        constexpr double step = 0.004;
        now += step;
        const bool down = (input.buttons & A) != 0;
        const bool press = down && !held;
        held = down;
        presses += press ? 1 : 0;
        const double here = now - entered;
        switch (place) {
        case Place::Boot:
            if (here > boot) {
                Go(Place::Title);
            }
            break;
        case Place::Title:
            if (press && swallow > 0) {
                --swallow;
            } else if (press) {
                Go(error ? Place::Error : Place::Menu);
            }
            break;
        case Place::Menu:
            if (press) {
                Go(Place::Loading);
                x = drift;
            }
            break;
        case Place::Loading:
            presses_loading += press ? 1 : 0;
            if (here > load) {
                Go(Place::Forest);
            }
            break;
        case Place::Forest:
            x = (std::min)(x + step * speed * input.sticks[1] / Full, wall_at);
            break;
        case Place::Error:
            break;
        }
        // The middle of a load brings no frames for a while.
        const bool stalled = place == Place::Loading && here > load * 0.3 && here < load * 0.6;
        frame += step;
        if (frame >= 1.0 / fps && !stalled) {
            if (place == Place::Forest) {
                angle += 120.0 * frame * input.sticks[2] / Full;
            }
            frame = 0.0;
            ++presents;
            draws += DrawsAFrame();
        }
        Moment moment{.now = now, .presents = presents, .draws = draws, .picture = {}};
        if (!stalled && now - picture_at >= 0.2) {
            picture_at = now;
            moment.picture = Show();
        }
        return moment;
    }
};

Recording Record(Game game = {}) {
    Recorder recorder;
    auto state = Recorder::State::Recording;
    const auto hold = [&](double seconds, const Input& input) {
        for (double at = 0.0; at < seconds && state == Recorder::State::Recording; at += 0.004) {
            state = recorder.See(game.Step(input), input);
        }
    };
    hold(12.0, {});
    hold(0.15, {.buttons = A});
    hold(2.0, {});
    hold(0.15, {.buttons = A});
    hold(9.0, {});
    hold(1.5, {.sticks = {0, Full, 0, 0}});
    hold(0.4, {});
    hold(0.5, {.sticks = {0, Full / 2, 0, 0}});
    hold(40.0, {});
    REQUIRE(state == Recorder::State::Finished);
    REQUIRE(game.place == Game::Place::Forest);
    Recording recording = recorder.Result();
    recording.program_id = 0x0400486024DEC000;
    recording.controller = "player 1 style 3";
    return recording;
}

struct Outcome {
    Player::State state;
    u32 repeats;
    bool released;
    std::vector<std::string> lines;
};

Outcome Replay(const Recording& recording, Game& game, double seconds = 2000.0) {
    Outcome outcome{};
    Player player{recording, [&](const std::string& line) { outcome.lines.push_back(line); }};
    auto state = Player::State::Playing;
    for (double at = 0.0; at < seconds && state == Player::State::Playing; at += 0.004) {
        state = player.See(game.Step(player.Now()));
    }
    outcome.state = state;
    outcome.repeats = player.Repeats();
    outcome.released = player.Now().Neutral();
    return outcome;
}

struct Folder {
    std::filesystem::path path{std::filesystem::temp_directory_path() /
                               ("nx2-autopilot-" + std::to_string(std::random_device{}()))};
    Folder() {
        std::filesystem::create_directories(path);
    }
    ~Folder() {
        std::error_code ignored;
        std::filesystem::remove_all(path, ignored);
    }
};

void Put(const std::filesystem::path& file, const std::string& text) {
    std::filesystem::create_directories(file.parent_path());
    std::ofstream{file, std::ios::binary} << text;
}
std::string Get(const std::filesystem::path& file) {
    std::ifstream in{file, std::ios::binary};
    return {std::istreambuf_iterator<char>{in}, std::istreambuf_iterator<char>{}};
}

} // Anonymous namespace

TEST_CASE("Autopilot: a recording has the inputs and what the picture was before them",
          "[core][nx2_autopilot]") {
    const Recording recording = Record();
    REQUIRE(recording.groups.size() == 3);
    CHECK(recording.groups[0].before.held < 0.5); // The title moves
    CHECK(recording.groups[1].before.held > 1.0);
    CHECK_FALSE(recording.groups[0].Moves());
    CHECK(recording.groups[2].Moves());
    CHECK(recording.groups[2].events.size() == 4);
    CHECK(recording.end.draws > 2200.0);
    CHECK(recording.spread < 5.0);

    const std::string text = Write(recording);
    const Recording read = Parse(text);
    CHECK(Write(read) == text);
    CHECK(read.groups.size() == 3);
    CHECK(read.controller == recording.controller);
    CHECK(read.program_id == recording.program_id);
}

TEST_CASE("Autopilot: a recording that isn't whole is refused", "[core][nx2_autopilot]") {
    const std::string text = Write(Record());
    const auto refused = [](const std::string& changed) {
        try {
            static_cast<void>(Parse(changed));
        } catch (const std::runtime_error&) {
            return true;
        }
        return false;
    };
    CHECK_FALSE(refused(text));
    CHECK(refused(""));
    CHECK(refused("something else\n"));
    for (size_t cut = 0; cut + 2 < text.size(); cut += 97) {
        CHECK(refused(text.substr(0, cut)));
    }
    CHECK(refused(text + "input 0.0 A 0 0 0 0\n"));
    std::string home = text;
    home.replace(home.find(" A "), 3, " Home ");
    CHECK(refused(home));
    std::string stick = text;
    stick.replace(stick.find("32767"), 5, "99999");
    CHECK(refused(stick));
}

TEST_CASE("Autopilot: playback finds the spot at any speed", "[core][nx2_autopilot]") {
    const Recording recording = Parse(Write(Record()));
    for (const double boot : {3.0, 8.0, 60.0, 300.0}) {
        for (const double load : {1.0, 6.0, 25.0}) {
            for (const double fps : {28.0, 40.0, 60.0}) {
                Game game{.boot = boot, .load = load, .fps = fps};
                const Outcome outcome = Replay(recording, game);
                INFO(boot << " " << load << " " << fps << " " << outcome.lines.back());
                CHECK(outcome.state == Player::State::Arrived);
                CHECK(outcome.released);
                CHECK(game.presses_loading == 0);
                CHECK(std::abs(game.x - 3.5) < 0.1);
            }
        }
    }
}

TEST_CASE("Autopilot: a press the game missed comes again", "[core][nx2_autopilot]") {
    const Recording recording = Record();
    Game game{.swallow = 2};
    const Outcome outcome = Replay(recording, game);
    CHECK(outcome.state == Player::State::Arrived);
    CHECK(outcome.repeats == 2);
    CHECK(game.presses == 4);
}

TEST_CASE("Autopilot: it gives up and lets go when it is lost", "[core][nx2_autopilot]") {
    const Recording recording = Record();
    SECTION("Another place than recorded") {
        Game game{.drift = 2.0};
        const Outcome outcome = Replay(recording, game);
        CHECK(outcome.state == Player::State::GaveUp);
        CHECK(outcome.released);
        CHECK(outcome.lines.back().starts_with("GAVE UP"));
    }
    SECTION("A walk that ends in another view") {
        Recording busier = recording;
        busier.end.draws *= 1.3;
        Game game{.speed = 2.6};
        const Outcome outcome = Replay(busier, game);
        CHECK(outcome.state == Player::State::GaveUp);
        CHECK(outcome.lines.back().find("not the recorded spot") != std::string::npos);
    }
    SECTION("A window nobody recorded") {
        Game game{.error = true};
        const Outcome outcome = Replay(recording, game);
        CHECK(outcome.state == Player::State::GaveUp);
        CHECK(game.presses == 1);
        CHECK(outcome.released);
    }
    SECTION("A title that ignores everything") {
        Game game{.swallow = 1000};
        const Outcome outcome = Replay(recording, game);
        CHECK(outcome.state == Player::State::GaveUp);
        CHECK(game.presses == 6);
    }
    SECTION("No picture at all") {
        Player player{recording, [](const std::string&) {}};
        double now = 0.0;
        while (now < 3000.0 && player.See({.now = now, .picture = {}}) == Player::State::Playing) {
            now += 0.25;
            REQUIRE(player.Now().Neutral());
        }
        CHECK(player.Current() == Player::State::GaveUp);
    }
}

TEST_CASE("Autopilot: a walk may end a little beside the spot", "[core][nx2_autopilot]") {
    Game game{.speed = 2.6};
    const Outcome outcome = Replay(Record(), game);
    CHECK(outcome.state == Player::State::Arrived);
    CHECK(outcome.lines.back().starts_with("ARRIVED"));
}

TEST_CASE("Autopilot: something in the way makes every walk end alike", "[core][nx2_autopilot]") {
    const Recording recording = Record(Game{.wall_at = 2.0});
    for (const double speed : {1.4, 2.0, 2.6}) {
        Game game{.speed = speed, .wall_at = 2.0};
        const Outcome outcome = Replay(recording, game);
        INFO(speed << " " << outcome.lines.back());
        CHECK(outcome.state == Player::State::Arrived);
        CHECK(game.x == 2.0);
    }
}

TEST_CASE("Autopilot: a wall and then the camera turned around", "[core][nx2_autopilot]") {
    Recorder recorder;
    Game game{.wall_at = 2.0};
    auto state = Recorder::State::Recording;
    const auto hold = [&](double seconds, const Input& input) {
        for (double at = 0.0; at < seconds && state == Recorder::State::Recording; at += 0.004) {
            state = recorder.See(game.Step(input), input);
        }
    };
    hold(12.0, {});
    hold(0.15, {.buttons = A});
    hold(2.0, {});
    hold(0.15, {.buttons = A});
    hold(9.0, {});
    hold(3.0, {.sticks = {0, Full, 0, 0}});
    hold(2.0, {});
    hold(1.5, {.sticks = {0, 0, Full, 0}});
    hold(40.0, {});
    REQUIRE(state == Recorder::State::Finished);
    const double wide = game.angle;
    for (const double fps : {25.0, 33.0, 40.0, 47.0, 60.0}) {
        Game again{.fps = fps, .wall_at = 2.0};
        const Outcome outcome = Replay(recorder.Result(), again);
        INFO(fps << " " << again.angle - wide << " " << outcome.lines.back());
        CHECK(outcome.state == Player::State::Arrived);
    }
    // Still facing the wall. Some degrees less are fine: the draws tell.
    Recording less = recorder.Result();
    for (auto& event : less.groups.back().events) {
        event.input.sticks[2] = 0;
    }
    Game other{.wall_at = 2.0};
    CHECK(Replay(less, other).state == Player::State::GaveUp);
}

TEST_CASE("Autopilot: slow frames never make two presses of one", "[core][nx2_autopilot]") {
    Picture before;
    Picture after;
    before.luma.fill(50);
    after.luma.fill(150);
    const Scene scene{.wait = 5, .held = 3, .alike = 3, .draws = 2000, .picture = before};
    for (const double gap : {0.016, 0.2, 0.35, 0.5, 1.0, 1.7, 3.0}) {
        for (const double length : {0.05, 0.1, 0.3, 0.6}) {
            Recording one;
            one.groups.push_back({.before = scene,
                                  .events = {{.at = 0, .input = {.buttons = A}},
                                             {.at = length, .input = {}}}});
            one.end = scene;
            one.end.picture = after;
            Player player{one, [](const std::string&) {}};
            double now = 0.0;
            double next = 0.0;
            double begun = -1.0;
            u64 frames = 0;
            int presses = 0;
            bool down = false;
            while (now < 200.0) {
                now += 0.004;
                if (now >= next) {
                    ++frames;
                    next = now + (begun < 0.0 ? 0.016 : gap);
                }
                // The game went on after the press, 4 slow frames later.
                const bool gone = begun >= 0.0 && now > begun + 4.0 * gap;
                static_cast<void>(player.See({.now = now,
                                              .presents = frames,
                                              .draws = frames * 2000,
                                              .picture = gone ? after : before}));
                const bool pressed = !player.Now().Neutral();
                presses += pressed && !down ? 1 : 0;
                begun = pressed && begun < 0.0 ? now : begun;
                down = pressed;
            }
            INFO(gap << " " << length);
            CHECK(presses == 1);
            CHECK_FALSE(down);
        }
    }
}

TEST_CASE("Autopilot: nothing is held while no frame comes", "[core][nx2_autopilot]") {
    const Recording recording = Record();
    Game game;
    Player player{recording, [](const std::string&) {}};
    while (!player.Now().Moves()) {
        REQUIRE(player.See(game.Step(player.Now())) == Player::State::Playing);
    }
    Moment moment = game.Step(player.Now());
    moment.picture.reset();
    for (int step = 0; step < 200; ++step) {
        moment.now += 0.01;
        static_cast<void>(player.See(moment));
    }
    CHECK(player.Now().Neutral());
    ++moment.presents;
    static_cast<void>(player.See(moment));
    CHECK(player.Now().Moves());
}

TEST_CASE("Autopilot: a stick at rest and unknown buttons are left out", "[core][nx2_autopilot]") {
    CHECK(Clean(u64{1} << 16 | 1, {2000, -2000, 0, 3000}) == Input{.buttons = 1});
    CHECK(Clean(0, {2000, 20000, 0, 0}) == Input{.sticks = {2000, 20000, 0, 0}});
}

TEST_CASE("Autopilot: screenshots shrink to the same picture either way up",
          "[core][nx2_autopilot]") {
    std::vector<u8> pixels(256 * 144 * 4);
    std::vector<u8> flipped(pixels.size());
    for (size_t y = 0; y < 144; ++y) {
        for (size_t x = 0; x < 256; ++x) {
            const u8 value = static_cast<u8>(y < 72 ? x : 0);
            for (size_t part = 0; part < 4; ++part) {
                pixels[(y * 256 + x) * 4 + part] = value;
                flipped[((143 - y) * 256 + x) * 4 + part] = value;
            }
        }
    }
    const Picture picture = Shrink(pixels, 256, 144, false);
    CHECK(picture == Shrink(flipped, 256, 144, true));
    CHECK(picture.luma[1] == 11);
    CHECK(picture.luma.back() == 0);
    CHECK(Difference(picture, picture) == 0.0);
}

TEST_CASE("Autopilot: the game never writes the player's saves", "[core][nx2_autopilot]") {
    constexpr u64 Title = 0x0400486024DEC000;
    const Folder folder;
    const auto real = folder.path / "nand";
    const auto file = folder.path / "oot.autopilot";
    const std::string slot = "user/save/0000000000000000/0123456789ABCDEF0123456789ABCDEF/";
    const std::string account = "user/save/account/0123456789abcdef0123456789abcdef/";
    Put(real / slot / "0400486024DEC000/file0", "mine");
    Put(real / account / "0400486024DEC000/0/file1", "mine too");
    Put(real / slot / "0400F2C0115B6001/file0", "another game");
    Put(real / "system/save/8000000000000010/x/profiles.dat", "users");
    Put(real / "system/Contents/registered/big", "firmware");
    std::error_code no_links;
    std::filesystem::create_directory_symlink(real / slot / "0400486024DEC000",
                                              real / slot / "link", no_links);

    std::filesystem::path run;
    {
        SaveCopy copy{file, true};
        CHECK(copy.Directory(real, 0) == copy.Directory(real, Title));
        run = copy.Directory(real, Title);
        REQUIRE(copy.Error().empty());
        CHECK(Get(run / slot / "0400486024DEC000/file0") == "mine");
        CHECK(Get(run / account / "0400486024DEC000/0/file1") == "mine too");
        CHECK(Get(run / "system/save/8000000000000010/x/profiles.dat") == "users");
        CHECK_FALSE(std::filesystem::exists(run / slot / "0400F2C0115B6001"));
        CHECK_FALSE(std::filesystem::exists(run / "system/Contents"));
        Put(run / slot / "0400486024DEC000/file0", "changed by the run");
        // A later one of the same process keeps what the game wrote.
        CHECK(Get(copy.Directory(real, Title) / slot / "0400486024DEC000/file0") ==
              "changed by the run");
    }
    CHECK(Get(real / slot / "0400486024DEC000/file0") == "mine");

    // The player goes on playing. The recording still starts where it started.
    Put(real / slot / "0400486024DEC000/file0", "further");
    for (int launch = 0; launch < 2; ++launch) {
        SaveCopy copy{file, false};
        CHECK(copy.Directory(real, Title) == run);
        CHECK(copy.Error().empty());
        CHECK(Get(run / slot / "0400486024DEC000/file0") == "mine");
        Put(run / slot / "0400486024DEC000/file0", "changed again");
    }
    CHECK(Get(real / slot / "0400486024DEC000/file0") == "further");

    // Without its saves a recording is no use, and the real ones are not taken instead.
    std::filesystem::remove_all(folder.path / "oot.autopilot.save");
    SaveCopy missing{file, false};
    const auto empty = missing.Directory(real, Title);
    CHECK_FALSE(missing.Error().empty());
    CHECK(empty != real);
    CHECK(empty != run);

    // Killed before the marker was written, or while an old copy was deleted.
    std::filesystem::create_directories(folder.path / "killed.run");
    Put(folder.path / "killed.save/.lichii-autopilot-copy", "");
    Put(folder.path / "killed.save/user/save/half", "half");
    SaveCopy killed{folder.path / "killed", true};
    const auto anew = killed.Directory(real, Title);
    CHECK(killed.Error().empty());
    CHECK(Get(anew / slot / "0400486024DEC000/file0") == "further");
    CHECK_FALSE(std::filesystem::exists(anew / "user/save/half"));

    // A folder of somebody else's stays.
    Put(folder.path / "other.run/precious", "keep");
    SaveCopy blocked{folder.path / "other", true};
    CHECK(blocked.Directory(real, Title) != real);
    CHECK_FALSE(blocked.Error().empty());
    CHECK(Get(folder.path / "other.run/precious") == "keep");
}
