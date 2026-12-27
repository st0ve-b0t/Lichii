// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <compare>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/common_types.h"

namespace Core {
class System;
}

/// EDEN_NX2_AUTOPILOT_RECORD=<file> records the controller from the boot to a spot in the game, and
/// EDEN_NX2_AUTOPILOT=<file> plays it back, so that a performance test needs nobody
/// (docs/nx2/autopilot.md). Boots and loads take a different time in every run, so a recording is a
/// list of groups of input, and each waits until the picture looks as it did when it was recorded.
namespace Core::Autopilot {

/// The frame in 32x18 brightness values.
struct Picture {
    static constexpr u32 Width = 32;
    static constexpr u32 Height = 18;
    std::array<u8, Width * Height> luma{};

    auto operator<=>(const Picture&) const = default;
};

/// The mean difference of the values, 0 to 255. Two frames of the same view differ by 1 or 2.
[[nodiscard]] double Difference(const Picture& a, const Picture& b);

/// The same where they fit best, one of them moved by up to 3 columns and a row. A camera turned with
/// the stick ends a few degrees off when the frames come at other moments.
[[nodiscard]] double TurnedDifference(const Picture& a, const Picture& b);

/// Averages an image of 4 bytes a pixel (blue, green, red, unused).
[[nodiscard]] Picture Shrink(std::span<const u8> bgra, u32 width, u32 height, bool invert_y);

/// The buttons as in HID::NpadButton, without the stick directions, and both sticks.
struct Input {
    u64 buttons{};
    std::array<s32, 4> sticks{}; ///< left x and y, right x and y, up to 0x7fff

    [[nodiscard]] bool Neutral() const {
        return buttons == 0 && !Moves();
    }
    [[nodiscard]] bool Moves() const {
        return sticks != std::array<s32, 4>{};
    }
    bool operator==(const Input&) const = default;
};

/// What a controller holds, with buttons a recording can't have and a stick at rest left out.
[[nodiscard]] Input Clean(u64 buttons, std::array<s32, 4> sticks);

struct Event {
    double at{}; ///< Seconds since the group's start
    Input input;

    bool operator==(const Event&) const = default;
};

/// What the game showed before some input, and at the end.
struct Scene {
    double wait{};  ///< Seconds since the input before it
    double held{};  ///< ...of them the picture was this one
    double alike{}; ///< ...and the draws were about this many
    double draws{}; ///< A frame
    Picture picture;

    bool operator==(const Scene&) const = default;
};

struct Group {
    Scene before;
    std::vector<Event> events; ///< The last one releases everything

    [[nodiscard]] bool Moves() const;
    bool operator==(const Group&) const = default;
};

struct Recording {
    u64 program_id{};
    std::string controller; ///< Which one, for a warning when it is another
    std::vector<Group> groups;
    Scene end;
    double spread{}; ///< How much the picture changed by itself at the end

    bool operator==(const Recording&) const = default;
};

[[nodiscard]] std::string Write(const Recording& recording);
/// Throws std::runtime_error, with the line, for a text that is not a whole recording.
[[nodiscard]] Recording Parse(std::string_view text);

/// What is known at one moment. The time goes on in the game, not on the wall: it stands still
/// while no frame comes, so a hitch doesn't shorten a walk.
struct Moment {
    double now{}; ///< Seconds on the wall
    u64 presents{};
    u64 draws{};
    std::optional<Picture> picture; ///< When there is a new one
};

/// Keeps what the last seconds looked like.
class Watcher {
public:
    using Measure = double (*)(const Picture&, const Picture&);

    void See(const Moment& moment);

    [[nodiscard]] double Clock() const {
        return clock;
    }
    /// Frames are coming.
    [[nodiscard]] bool Alive() const {
        return frame_wall >= 0.0 && wall - frame_wall <= 0.3;
    }
    /// Seconds on the wall since the last frame, or since the start.
    [[nodiscard]] double Silent() const {
        return wall - (std::max)(frame_wall, start);
    }
    [[nodiscard]] double Draws() const {
        return views.empty() ? 0.0 : views.back().draws;
    }
    [[nodiscard]] const Picture* Latest() const;
    /// How long everything seen up to now looked like `picture`, within `limit`, on the clock.
    [[nodiscard]] double Held(const Picture& picture, double limit,
                              Measure measure = &Difference) const;
    /// How long the draws have been about `draws`.
    [[nodiscard]] double Alike(double draws, double share) const;
    /// How much the pictures of the last `seconds` differ from the latest one at most, or nothing
    /// when there are not enough.
    [[nodiscard]] std::optional<double> Spread(double seconds) const;

private:
    struct View {
        double at{};
        double draws{};
        std::optional<Picture> picture;
    };
    static constexpr double ViewSeconds = 0.25;
    static constexpr double KeepSeconds = 32.0;

    std::deque<View> views;
    double wall{};
    double start{-1.0};
    double frame_wall{-1.0};
    double clock{};
    double view_clock{};
    u64 frames{};
    u64 view_frames{};
    u64 view_draws{};
};

/// Turns what the player does into a recording.
class Recorder {
public:
    enum class State : u8 { Recording, Finished, Failed };

    /// Finished once the player walked somewhere and left the controller alone for RestSeconds.
    [[nodiscard]] State See(const Moment& moment, const Input& input);
    /// The finished recording, without the program and the controller.
    [[nodiscard]] const Recording& Result() const {
        return recording;
    }
    [[nodiscard]] const std::string& Reason() const {
        return reason;
    }
    [[nodiscard]] size_t Groups() const {
        return recording.groups.size();
    }

    static constexpr double RestSeconds = 20.0;

private:
    static constexpr double GapSeconds = 0.7;      ///< Without input, that ends a group
    static constexpr double WalkSeconds = 0.5;     ///< With a stick, that count as walking
    static constexpr double StillSeconds = 60.0;   ///< Without a walk
    static constexpr double LimitSeconds = 1200.0; ///< For all of it

    [[nodiscard]] Scene Look(const Picture& picture) const;

    Watcher watcher;
    Recording recording;
    std::string reason;
    Input last;
    double group_start{};
    double last_input{}; ///< On the clock: when the controller came to rest
    double moved{};      ///< Seconds with a stick
    double seen{};
    bool in_group{};
};

/// Plays a recording. It gives up, with everything released, when the game doesn't show what the
/// recording waits for.
class Player {
public:
    enum class State : u8 { Playing, Arrived, GaveUp };

    /// `log` gets a line for each step.
    /// `slack` widens every match, for a graphics path that isn't the recorded one.
    explicit Player(Recording recording_, std::function<void(const std::string&)> log_,
                    double slack_ = 1.0);

    /// The next moment. Now() is what to hold until the one after it.
    State See(const Moment& moment);
    [[nodiscard]] const Input& Now() const {
        return input;
    }
    [[nodiscard]] State Current() const {
        return state;
    }
    [[nodiscard]] u32 Repeats() const {
        return repeats_all;
    }

private:
    [[nodiscard]] bool Ready(const Scene& scene) const;
    [[nodiscard]] bool SwallowedBy(size_t index) const;
    void Begin(size_t index);
    void Play();
    void CheckEnd();
    void GiveUp(const std::string& why);

    const Recording recording;
    std::function<void(const std::string&)> log;
    const double slack;
    Watcher watcher;
    State state{State::Playing};
    Input input;
    size_t next{};               ///< The group waited for, or played while `playing`
    std::optional<size_t> playing;
    double play_start{};
    double wait_start{};         ///< On the clock
    double wait_wall{};
    double wall{};
    double start_wall{-1.0};
    u32 repeats{};
    u32 repeats_all{};
    u64 dropped{}; ///< Buttons let go in a stall while the recording still holds them
    bool walked{}; ///< So the picture need not be the same any more
};

/// The save directory of this run, for every place that opens one while the autopilot is on: a copy
/// next to the recording. Nothing the game writes ever reaches the player's own saves. A recording
/// keeps the saves it began with, and every playback starts from them. A copy that can't be made
/// leaves an empty directory and no autopilot.
[[nodiscard]] std::filesystem::path SaveDirectory(const std::filesystem::path& real,
                                                  u64 program_id);

/// SaveDirectory's work, apart from the environment.
class SaveCopy {
public:
    SaveCopy(std::filesystem::path file_, bool record_);

    [[nodiscard]] std::filesystem::path Directory(const std::filesystem::path& real,
                                                  u64 program_id);
    [[nodiscard]] const std::string& Error() const {
        return error;
    }

private:
    void Prepare(const std::filesystem::path& real);

    const std::filesystem::path file; ///< The recording
    const std::filesystem::path run;
    const std::filesystem::path kept;
    const bool record;
    bool prepared{};
    std::vector<u64> programs;
    std::string error;
};

/// The autopilot of one boot, started when the game has loaded and stopped first at its shutdown.
/// Only the first boot of a process gets one.
class Service {
public:
    explicit Service(System& system, u64 program_id);
    ~Service();

    Service(const Service&) = delete;
    Service& operator=(const Service&) = delete;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

[[nodiscard]] std::unique_ptr<Service> MaybeStartService(System& system, u64 program_id);

} // namespace Core::Autopilot
