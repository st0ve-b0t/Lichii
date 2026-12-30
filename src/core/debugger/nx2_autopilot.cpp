// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <system_error>
#include <utility>

#include <fmt/format.h>

#include "core/debugger/nx2_autopilot.h"

namespace Core::Autopilot {
namespace {

constexpr std::string_view Header = "lichii-autopilot 1";

/// In the order of HID::NpadButton's bits, from A at bit 0. Home and Capture are not recorded.
constexpr std::array<std::string_view, 16> ButtonNames{
    "A", "B",  "X",  "Y",    "StickL", "StickR", "L",  "R",
    "ZL", "ZR", "Plus", "Minus", "Left", "Up",  "Right", "Down",
};
constexpr u64 ButtonMask = (u64{1} << ButtonNames.size()) - 1;

constexpr s32 StickMax = 0x7fff;
constexpr s32 StickRest = StickMax * 15 / 100;
constexpr s32 StickStep = 0x300;

constexpr double NearPicture = 6.0;  ///< The same view, with what moves in it by itself
constexpr double LoosePicture = 18.0; ///< The same place, a little off
constexpr double DrawShare = 0.3;
constexpr double DrawSlack = 40.0;
constexpr double EndDrawShare = 0.15; ///< At the spot: a wide view has people walking through it
constexpr double WalkedDrawShare = 0.20; ///< The turn after a walk ends some degrees off each time
constexpr double MovingHeld = 0.5; ///< A picture that held for less moves by itself
constexpr double MinDraws = 1000.0; ///< Fewer are a menu or a loading screen
constexpr u32 MaxRepeats = 5;
constexpr double StallSeconds = 1.5; ///< Without a frame, that lets everything go

bool AboutAsMany(double a, double b, double share) {
    return std::abs(a - b) <= (std::max)(share * b, DrawSlack);
}

std::string Hex(const Picture& picture) {
    std::string text;
    text.reserve(picture.luma.size() * 2);
    for (const u8 value : picture.luma) {
        fmt::format_to(std::back_inserter(text), "{:02x}", value);
    }
    return text;
}

Picture FromHex(const std::string& text) {
    const auto digit = [](char c) -> u32 {
        if (c >= '0' && c <= '9') {
            return static_cast<u32>(c - '0');
        }
        if (c >= 'a' && c <= 'f') {
            return static_cast<u32>(c - 'a' + 10);
        }
        throw std::runtime_error{"a picture is made of hex digits"};
    };
    Picture picture;
    if (text.size() != picture.luma.size() * 2) {
        throw std::runtime_error{"the picture has the wrong size"};
    }
    for (size_t index = 0; index < picture.luma.size(); ++index) {
        picture.luma[index] =
            static_cast<u8>(digit(text[index * 2]) << 4 | digit(text[index * 2 + 1]));
    }
    return picture;
}

std::string WriteButtons(u64 buttons) {
    std::string text;
    for (size_t index = 0; index < ButtonNames.size(); ++index) {
        if ((buttons >> index & 1) != 0) {
            text += text.empty() ? "" : "+";
            text += ButtonNames[index];
        }
    }
    return text.empty() ? "-" : text;
}

u64 ReadButtons(const std::string& text) {
    u64 buttons{};
    std::istringstream names{text == "-" ? std::string{} : text};
    for (std::string name; std::getline(names, name, '+');) {
        const auto it = std::ranges::find(ButtonNames, std::string_view{name});
        if (it == ButtonNames.end()) {
            throw std::runtime_error{fmt::format("unknown button {}", name)};
        }
        buttons |= u64{1} << (it - ButtonNames.begin());
    }
    return buttons;
}

double ReadSeconds(std::istream& line) {
    double value{};
    if (!(line >> value) || !std::isfinite(value) || value < 0.0 || value > 1e7) {
        throw std::runtime_error{"a number is missing or out of range"};
    }
    return value;
}

std::string WriteScene(const Scene& scene) {
    return fmt::format("{:.3f} {:.3f} {:.3f} {:.0f} {}", scene.wait, scene.held, scene.alike,
                       scene.draws, Hex(scene.picture));
}

Scene ReadScene(std::istream& line) {
    Scene scene;
    scene.wait = ReadSeconds(line);
    scene.held = ReadSeconds(line);
    scene.alike = ReadSeconds(line);
    scene.draws = ReadSeconds(line);
    std::string picture;
    line >> picture;
    scene.picture = FromHex(picture);
    return scene;
}

} // Anonymous namespace

double Difference(const Picture& a, const Picture& b) {
    u32 sum{};
    for (size_t index = 0; index < a.luma.size(); ++index) {
        sum += static_cast<u32>(std::abs(int{a.luma[index]} - int{b.luma[index]}));
    }
    return static_cast<double>(sum) / static_cast<double>(a.luma.size());
}

double TurnedDifference(const Picture& a, const Picture& b) {
    constexpr int Width = static_cast<int>(Picture::Width);
    constexpr int Height = static_cast<int>(Picture::Height);
    double least = 255.0;
    for (int down = -1; down <= 1; ++down) {
        for (int right = -3; right <= 3; ++right) {
            int sum{};
            for (int y = (std::max)(0, down); y < Height + (std::min)(0, down); ++y) {
                for (int x = (std::max)(0, right); x < Width + (std::min)(0, right); ++x) {
                    sum += std::abs(int{a.luma[y * Width + x]} -
                                    int{b.luma[(y - down) * Width + x - right]});
                }
            }
            least = (std::min)(least, static_cast<double>(sum) / ((Width - std::abs(right)) *
                                                                  (Height - std::abs(down))));
        }
    }
    return least;
}

Picture Shrink(std::span<const u8> bgra, u32 width, u32 height, bool invert_y) {
    Picture picture;
    if (width < Picture::Width || height < Picture::Height ||
        bgra.size() < size_t{width} * height * 4) {
        return picture;
    }
    for (u32 y = 0; y < Picture::Height; ++y) {
        for (u32 x = 0; x < Picture::Width; ++x) {
            const u32 left = x * width / Picture::Width;
            const u32 right = (x + 1) * width / Picture::Width;
            const u32 top = y * height / Picture::Height;
            const u32 bottom = (y + 1) * height / Picture::Height;
            u64 sum{};
            for (u32 row = top; row < bottom; ++row) {
                const u8* pixel = bgra.data() + (size_t{row} * width + left) * 4;
                for (u32 column = left; column < right; ++column, pixel += 4) {
                    sum += pixel[0] * 29U + pixel[1] * 150U + pixel[2] * 77U;
                }
            }
            const u32 to = invert_y ? Picture::Height - 1 - y : y;
            picture.luma[to * Picture::Width + x] =
                static_cast<u8>(sum / (u64{right - left} * (bottom - top) * 256));
        }
    }
    return picture;
}

Input Clean(u64 buttons, std::array<s32, 4> sticks) {
    for (size_t stick = 0; stick < sticks.size(); stick += 2) {
        const s64 x = sticks[stick];
        const s64 y = sticks[stick + 1];
        if (x * x + y * y < s64{StickRest} * StickRest) {
            sticks[stick] = sticks[stick + 1] = 0;
        }
    }
    return {.buttons = buttons & ButtonMask, .sticks = sticks};
}

bool Group::Moves() const {
    return std::ranges::any_of(events, [](const Event& event) { return event.input.Moves(); });
}

std::string Write(const Recording& recording) {
    std::string text = fmt::format("{}\nprogram {:016X}\ncontroller {}\n", Header,
                                   recording.program_id, recording.controller);
    for (const Group& group : recording.groups) {
        text += fmt::format("scene {}\n", WriteScene(group.before));
        for (const auto& [at, input] : group.events) {
            text += fmt::format("input {:.3f} {} {} {} {} {}\n", at, WriteButtons(input.buttons),
                                input.sticks[0], input.sticks[1], input.sticks[2],
                                input.sticks[3]);
        }
    }
    text += fmt::format("end {}\nspread {:.2f}\n", WriteScene(recording.end), recording.spread);
    return text;
}

Recording Parse(std::string_view text) {
    std::istringstream lines{std::string{text}};
    std::string line;
    size_t number{};
    Recording recording;
    bool ended{}, complete{};
    try {
        ++number;
        if (!std::getline(lines, line) || line != Header) {
            throw std::runtime_error{"this is not an autopilot recording of this version"};
        }
        while (std::getline(lines, line)) {
            ++number;
            std::istringstream words{line};
            std::string kind;
            if (!(words >> kind)) {
                continue;
            }
            if (complete || (ended && kind != "spread")) {
                throw std::runtime_error{"nothing may follow the end"};
            }
            if (kind == "program") {
                if (!(words >> std::hex >> recording.program_id)) {
                    throw std::runtime_error{"the program is not a hex number"};
                }
            } else if (kind == "controller") {
                std::getline(words >> std::ws, recording.controller);
            } else if (kind == "scene") {
                recording.groups.push_back({.before = ReadScene(words), .events = {}});
            } else if (kind == "input") {
                if (recording.groups.empty()) {
                    throw std::runtime_error{"an input comes after its scene"};
                }
                Event event;
                event.at = ReadSeconds(words);
                std::string buttons;
                words >> buttons;
                event.input.buttons = ReadButtons(buttons);
                for (s32& axis : event.input.sticks) {
                    if (!(words >> axis) || std::abs(axis) > StickMax + 1) {
                        throw std::runtime_error{"a stick position is missing or out of range"};
                    }
                }
                auto& events = recording.groups.back().events;
                if (!events.empty() && event.at < events.back().at) {
                    throw std::runtime_error{"the inputs of a scene go on in time"};
                }
                events.push_back(event);
            } else if (kind == "end") {
                recording.end = ReadScene(words);
                ended = true;
            } else if (kind == "spread") {
                if (!ended) {
                    throw std::runtime_error{"spread comes after the end"};
                }
                recording.spread = ReadSeconds(words);
                complete = true;
            } else {
                throw std::runtime_error{fmt::format("unknown line {}", kind.substr(0, 40))};
            }
        }
        if (!complete) {
            throw std::runtime_error{"the recording has no end"};
        }
        for (const Group& group : recording.groups) {
            if (group.events.empty() || !group.events.back().input.Neutral()) {
                throw std::runtime_error{"a scene's last input has to release everything"};
            }
        }
        if (recording.groups.empty()) {
            throw std::runtime_error{"the recording has no input"};
        }
    } catch (const std::runtime_error& error) {
        throw std::runtime_error{fmt::format("line {}: {}", number, error.what())};
    }
    return recording;
}

void Watcher::See(const Moment& moment) {
    if (start < 0.0) {
        start = wall = moment.now;
        frames = view_frames = moment.presents;
        view_draws = moment.draws;
    }
    const double passed = (std::max)(moment.now - wall, 0.0);
    wall = moment.now;
    // The game itself caps the time of a frame at 0.1 s (docs/nx2/ocarina-dynamic-fps.md).
    if (frame_wall >= 0.0 && wall - frame_wall <= 0.1) {
        clock += passed;
    }
    if (moment.presents != frames) {
        frames = moment.presents;
        frame_wall = wall;
    }
    if (moment.picture) {
        // The newest view may be up to ViewSeconds older than its picture.
        if (views.empty()) {
            views.push_back({.at = clock, .draws = 0.0, .picture = {}});
        }
        views.back().picture = moment.picture;
    }
    if (clock - view_clock >= ViewSeconds && frames != view_frames) {
        const double draws = static_cast<double>(moment.draws - view_draws) /
                             static_cast<double>(frames - view_frames);
        views.push_back({.at = clock, .draws = draws, .picture = {}});
        view_clock = clock;
        view_frames = frames;
        view_draws = moment.draws;
        while (clock - views.front().at > KeepSeconds) {
            views.pop_front();
        }
    }
}

const Picture* Watcher::Latest() const {
    for (auto view = views.rbegin(); view != views.rend(); ++view) {
        if (view->picture) {
            return &*view->picture;
        }
    }
    return nullptr;
}

double Watcher::Held(const Picture& picture, double limit, Measure measure) const {
    double since = clock;
    for (auto view = views.rbegin(); view != views.rend(); ++view) {
        if (view->picture) {
            if (measure(*view->picture, picture) > limit) {
                break;
            }
            since = view->at;
        }
    }
    return clock - since;
}

double Watcher::Alike(double draws, double share) const {
    double since = clock;
    for (auto view = views.rbegin(); view != views.rend(); ++view) {
        if (!AboutAsMany(view->draws, draws, share)) {
            break;
        }
        since = view->at;
    }
    return clock - since;
}

std::optional<double> Watcher::Spread(double seconds) const {
    const Picture* const latest = Latest();
    if (latest == nullptr || clock - views.front().at < seconds) {
        return std::nullopt;
    }
    double spread{};
    size_t count{};
    for (auto view = views.rbegin(); view != views.rend() && clock - view->at <= seconds; ++view) {
        if (view->picture) {
            spread = (std::max)(spread, Difference(*view->picture, *latest));
            ++count;
        }
    }
    return count >= 5 ? std::optional{spread} : std::nullopt;
}

Scene Recorder::Look(const Picture& picture) const {
    return {
        .wait = watcher.Clock() - last_input,
        .held = (std::min)(watcher.Held(picture, NearPicture), watcher.Clock() - last_input),
        .alike = (std::min)(watcher.Alike(watcher.Draws(), DrawShare),
                            watcher.Clock() - last_input),
        .draws = watcher.Draws(),
        .picture = picture,
    };
}

Recorder::State Recorder::See(const Moment& moment, const Input& input) {
    const double before = watcher.Clock();
    watcher.See(moment);
    const double clock = watcher.Clock();
    if (last.Moves()) {
        moved += clock - before;
    }
    const auto changed = [&] {
        if (input.buttons != last.buttons || input.Moves() != last.Moves()) {
            return true;
        }
        for (size_t axis = 0; axis < input.sticks.size(); ++axis) {
            if (std::abs(input.sticks[axis] - last.sticks[axis]) >= StickStep) {
                return true;
            }
        }
        return false;
    };
    const Picture* const picture = watcher.Latest();
    if (picture != nullptr && changed()) {
        if (!in_group) {
            recording.groups.push_back({.before = Look(*picture), .events = {}});
            group_start = clock;
            in_group = true;
        }
        recording.groups.back().events.push_back({.at = clock - group_start, .input = input});
        last = input;
        if (input.Neutral()) {
            last_input = clock;
        }
    }
    if (clock > LimitSeconds) {
        reason = fmt::format("it took longer than {:.0f} minutes", LimitSeconds / 60.0);
        return State::Failed;
    }
    if (!last.Neutral() || recording.groups.empty()) {
        return State::Recording;
    }
    const double rest = clock - last_input;
    in_group = in_group && rest < GapSeconds;
    if (rest < (moved >= WalkSeconds ? RestSeconds : StillSeconds) || !watcher.Alive()) {
        return State::Recording;
    }
    const auto spread = watcher.Spread(10.0);
    if (spread && *spread <= NearPicture && watcher.Draws() >= MinDraws &&
        watcher.Alike(watcher.Draws(), 0.1) >= 10.0) {
        recording.end = Look(*picture);
        recording.spread = *spread;
        return State::Finished;
    }
    if (rest > 180.0) {
        reason = watcher.Draws() < MinDraws
                     ? "the controller rested for 3 minutes in a menu or a loading screen"
                     : "the picture never got still after the last input";
        return State::Failed;
    }
    return State::Recording;
}

Player::Player(Recording recording_, std::function<void(const std::string&)> log_, double slack_)
    : recording{std::move(recording_)}, log{std::move(log_)}, slack{slack_} {}

bool Player::Ready(const Scene& scene) const {
    const Picture* const picture = watcher.Latest();
    if (!watcher.Alive() || picture == nullptr) {
        return false;
    }
    // A press at any other time could go into a loading screen.
    const double alike = watcher.Alike(scene.draws, DrawShare * slack);
    if (!AboutAsMany(watcher.Draws(), scene.draws, DrawShare * slack) ||
        alike < 0.9 * (std::min)(scene.alike, 5.0)) {
        return false;
    }
    const double waited = watcher.Clock() - wait_start;
    if (scene.held < MovingHeld) {
        return waited >= scene.wait;
    }
    if (!walked && watcher.Held(scene.picture, NearPicture) >= 0.9 * (std::min)(scene.held, 3.0)) {
        return true;
    }
    return waited >= (walked ? scene.wait : scene.wait * 1.5 + 10.0) &&
           Difference(*picture, scene.picture) <= LoosePicture * slack;
}

/// The game still shows what it showed before group `index`, though it should have gone on.
bool Player::SwallowedBy(size_t index) const {
    const Group& group = recording.groups[index];
    const Scene& after = index + 1 < recording.groups.size() ? recording.groups[index + 1].before
                                                             : recording.end;
    // A walk is never repeated: it began somewhere else.
    if (repeats >= MaxRepeats || group.Moves() || !watcher.Alive() ||
        watcher.Clock() - wait_start < std::clamp(after.wait, 5.0, 15.0)) {
        return false;
    }
    const Scene& before = group.before;
    if (before.held >= MovingHeld) {
        return Difference(before.picture, after.picture) > NearPicture &&
               watcher.Held(before.picture, NearPicture) >= 2.0;
    }
    const Picture* const picture = watcher.Latest();
    return !AboutAsMany(after.draws, before.draws, DrawShare * slack) &&
           watcher.Alike(before.draws, DrawShare * slack) >= 2.0 && picture != nullptr &&
           Difference(*picture, after.picture) > LoosePicture;
}

void Player::Begin(size_t index) {
    playing = index;
    play_start = watcher.Clock();
}

void Player::Play() {
    const Group& group = recording.groups[*playing];
    const double at = watcher.Clock() - play_start;
    for (const Event& event : group.events) {
        if (event.at > at) {
            break;
        }
        input = event.input;
    }
    if (at < group.events.back().at) {
        return;
    }
    input = {};
    dropped = 0;
    walked |= group.Moves() && group.events.back().at >= 0.3;
    next = *playing + 1;
    playing.reset();
    wait_start = watcher.Clock();
    wait_wall = wall;
}

void Player::GiveUp(const std::string& why) {
    input = {};
    state = State::GaveUp;
    log(fmt::format("GAVE UP: {}", why));
}

void Player::CheckEnd() {
    const Picture* const picture = watcher.Latest();
    // Half a column off is up to 6 where the picture is full of edges.
    const double limit = std::clamp(recording.spread * 3.0, 8.0, 12.0) * slack;
    const Scene& end = recording.end;
    if (picture == nullptr) {
        return;
    }
    // A walk never ends on exactly the same spot, so after one a still view with about as many draws
    // will do. The log says how far off the picture is.
    const bool same = watcher.Held(end.picture, limit, &TurnedDifference) >= 5.0 &&
                      watcher.Alike(end.draws, EndDrawShare * slack) >= 5.0;
    const bool beside = walked && watcher.Held(*picture, NearPicture) >= 5.0 &&
                        watcher.Alike(end.draws, WalkedDrawShare * slack) >= 5.0;
    if (watcher.Alive() && (same || beside)) {
        state = State::Arrived;
        log(fmt::format("ARRIVED after {:.0f} s: the picture differs by {:.1f} from the recorded "
                        "one (up to {:.1f} is the same spot), {:.0f} draws a frame (recorded "
                        "{:.0f}), {} inputs repeated",
                        wall - start_wall, TurnedDifference(*picture, end.picture), limit,
                        watcher.Draws(), end.draws, repeats_all));
        return;
    }
    if (wall - wait_wall > end.wait * 2.0 + 30.0) {
        GiveUp(fmt::format("this is not the recorded spot: the picture differs by {:.1f} (up to "
                           "{:.1f} is fine), {:.0f} draws a frame (recorded {:.0f})",
                           TurnedDifference(*picture, end.picture), limit, watcher.Draws(), end.draws));
    }
}

Player::State Player::See(const Moment& moment) {
    if (state != State::Playing) {
        return state;
    }
    wall = moment.now;
    if (start_wall < 0.0) {
        start_wall = wait_wall = wall;
    }
    watcher.See(moment);
    // The first boot of a new build may compile shaders for minutes.
    const double extra = next == 0 ? 600.0 : 60.0;
    if (watcher.Silent() > 120.0 + extra) {
        GiveUp(fmt::format("no new picture for {:.0f} s", watcher.Silent()));
        return state;
    }
    if (playing) {
        Play();
        if (watcher.Silent() > StallSeconds) {
            dropped |= input.buttons;
            input = {};
        } else {
            // What was let go in a stall stays so until the recording lets go of it too: the game
            // would take it for a second press.
            dropped &= input.buttons;
            input.buttons &= ~dropped;
        }
        return state;
    }
    if (next > 0 && SwallowedBy(next - 1)) {
        ++repeats;
        ++repeats_all;
        log(fmt::format("The picture did not change, so input {} comes again", next));
        Begin(next - 1);
        return state;
    }
    if (next == recording.groups.size()) {
        // Nothing changes without a new picture, except that the time runs out.
        if (moment.picture || watcher.Silent() > StallSeconds) {
            CheckEnd();
        }
        return state;
    }
    const Scene& scene = recording.groups[next].before;
    if (Ready(scene)) {
        // Only a new scene, not the same input again, gives a new allowance of repeats.
        repeats = 0;
        log(fmt::format("Input {} of {} after {:.1f} s (recorded {:.1f} s)", next + 1,
                        recording.groups.size(), watcher.Clock() - wait_start, scene.wait));
        Begin(next);
        return state;
    }
    if (wall - wait_wall > scene.wait * 3.0 + extra) {
        const Picture* const picture = watcher.Latest();
        GiveUp(fmt::format("the picture before input {} of {} never came: it differs by {:.1f}, "
                           "{:.0f} draws a frame (recorded {:.0f})",
                           next + 1, recording.groups.size(),
                           picture != nullptr ? Difference(*picture, scene.picture) : 255.0,
                           watcher.Draws(), scene.draws));
    }
    return state;
}

namespace {

namespace fs = std::filesystem;

/// Only directories with this file in them, and empty ones, are ever deleted.
constexpr const char* Marker = ".lichii-autopilot-copy";

fs::path Beside(const fs::path& file, const char* suffix) {
    fs::path path = file;
    path += suffix;
    return path;
}

void MakeOwn(const fs::path& directory) {
    if (fs::exists(fs::symlink_status(directory))) {
        if (fs::is_symlink(fs::symlink_status(directory)) ||
            (!fs::exists(directory / Marker) &&
             !(fs::is_directory(directory) && fs::is_empty(directory)))) {
            throw std::runtime_error{
                fmt::format("{} is in the way, and not from here", directory.string())};
        }
        // The marker goes last: killed in between, the rest is still known to be from here.
        for (const auto& entry : fs::directory_iterator{directory}) {
            if (entry.path().filename() != Marker) {
                fs::remove_all(entry.path());
            }
        }
        fs::remove_all(directory);
    }
    fs::create_directories(directory);
    if (!std::ofstream{directory / Marker}) {
        throw std::runtime_error{fmt::format("cannot write in {}", directory.string())};
    }
}

/// Links are followed, so the copy never leads back to the original.
void CopyTree(const fs::path& from, const fs::path& to) {
    if (!fs::is_directory(from)) {
        return;
    }
    fs::create_directories(to);
    fs::copy(from, to, fs::copy_options::recursive | fs::copy_options::overwrite_existing);
}

/// The saves of one title, for every user: folders named after it, not deeper than the layouts of
/// SaveDataFactory::GetFullPath have them.
void CopyTitle(const fs::path& from, const fs::path& to, const std::string& title, int depth) {
    if (depth == 0 || !fs::is_directory(from)) {
        return;
    }
    for (const auto& entry : fs::directory_iterator{from}) {
        if (!entry.is_directory()) {
            continue;
        }
        const fs::path name = entry.path().filename();
        if (name == title) {
            CopyTree(entry.path(), to / name);
        } else {
            CopyTitle(entry.path(), to / name, title, depth - 1);
        }
    }
}

void CopyProgram(const fs::path& from, const fs::path& to, u64 program_id) {
    const auto copy = [&](u64 id) {
        CopyTitle(from / "user" / "save", to / "user" / "save", fmt::format("{:016X}", id), 4);
    };
    copy(program_id);
    if ((program_id & 0xff) != 0) {
        copy(program_id & ~u64{0xff});
    }
}

} // Anonymous namespace

SaveCopy::SaveCopy(fs::path file_, bool record_)
    : file{std::move(file_)}, run{Beside(file, ".run")}, kept{Beside(file, ".save")},
      record{record_} {}

void SaveCopy::Prepare(const fs::path& real) {
    prepared = true;
    MakeOwn(run);
    if (record) {
        // An older recording doesn't go with these saves.
        fs::remove(file);
        MakeOwn(kept);
        CopyTree(real / "system" / "save", kept / "system" / "save");
    } else if (!fs::exists(kept / Marker)) {
        throw std::runtime_error{fmt::format("the saves of the recording are missing: {}",
                                             kept.string())};
    }
    CopyTree(kept, run);
    fs::create_directories(run / "user" / "save");
}

fs::path SaveCopy::Directory(const fs::path& real, u64 program_id) {
    try {
        if (!prepared) {
            Prepare(real);
        }
        if (error.empty() && program_id != 0 && record &&
            std::ranges::find(programs, program_id) == programs.end()) {
            programs.push_back(program_id);
            CopyProgram(real, kept, program_id);
            CopyProgram(kept, run, program_id);
        }
    } catch (const std::exception& failure) {
        error = failure.what();
    }
    if (error.empty()) {
        return run;
    }
    // Never the real saves, whatever went wrong.
    std::error_code ignored;
    const fs::path empty = fs::temp_directory_path(ignored) / "lichii-autopilot-no-save";
    fs::create_directories(empty, ignored);
    return empty;
}

} // namespace Core::Autopilot
