// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstdlib>
#include <deque>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/common_types.h"
#include "video_core/live_switch.h"
#include "video_core/nx2_profile.h"

// EDEN_NX2_AB_CYCLE: compares switches within one run, while the player stands still. It rotates
// through configurations (sets of switches) in slices of about two seconds, every third slice with
// none of them (the baseline), and compares each slice with the baseline slices around it, so that
// neither a slow drift nor the spread between launches counts. A run on a Steam Machine (Ocarina of
// Time, 5 s slices) set the numbers: frame times stay alike for a few seconds and then wander, and
// a few times in ten minutes something else slows the game down for ten seconds. Short slices and
// trimmed means take both out. Slices of one length meet the scene's own rhythm (one that repeats
// every 4 to 5 s made settings that do nothing look better in a quarter of the runs), so each is up
// to a quarter longer or shorter.
//   EDEN_NX2_AB_CYCLE=1             the default list (Vulkan::default_ab_plan)
//   EDEN_NX2_AB_CYCLE=render        what takes work off GPURender (Vulkan::render_ab_plan)
//   EDEN_NX2_AB_CYCLE=render2       the next round of that (Vulkan::render2_ab_plan)
//   EDEN_NX2_AB_CYCLE=groups        posts to GPURender joined with the next draw's
//                                   (Vulkan::groups_ab_plan)
//   EDEN_NX2_AB_CYCLE=gpu           what takes work off the host GPU (Vulkan::gpu_ab_plan)
//   EDEN_NX2_AB_CYCLE=short         what lands releases sooner (Vulkan::short_ab_plan)
//   EDEN_NX2_AB_CYCLE=draw          what makes a draw cheaper on GPUBack (Vulkan::draw_ab_plan)
//   EDEN_NX2_AB_CYCLE=resume        what lets a landed channel go on sooner (Vulkan::resume_ab_plan)
//   EDEN_NX2_AB_CYCLE=A,B+C,x:D+E   configurations by switch name (EDEN_NX2_ may be left out),
//                                   "+" joins switches, "x:" names a configuration
//   EDEN_NX2_AB_CYCLE_DELAY         seconds before it looks for a steady scene (20)
//   EDEN_NX2_AB_CYCLE_SLICE         seconds a slice on average (2, half a second not measured)
//   EDEN_NX2_AB_CYCLE_MINUTES       when it says that the test is done (9); it goes on after that
//   EDEN_NX2_AB_CYCLE_MIN_DRAWS     draws a frame below which it doesn't start (1000: menus)
// A switch set in the environment as well is on in every slice, the baseline's included.
namespace VideoCommon::AbCycle {

/// A switch the cycle can flip (Vulkan::ab_switches).
struct Switch {
    const char* name;
    LiveSwitch& (*get)();
    /// How often it did something so far, counted while it is on. Optional.
    u64 (*work)(){};
    /// A switch it does nothing without: turned on with it. Optional.
    const char* needs{};
};

/// A switch that only a launch can change, and why.
struct LaunchOnly {
    const char* name;
    const char* reason;
};

struct Configuration {
    std::string name;
    u64 on{}; ///< by index in the switch list
};

struct Plan {
    std::vector<Configuration> configurations; ///< the baseline first
    std::vector<std::string> notes;            ///< what was left out or added, and why
};

/// `base`: the switches on in every configuration.
[[nodiscard]] Plan ParsePlan(std::string_view text, std::span<const Switch> switches,
                             std::span<const LaunchOnly> launch_only, u64 base);

/// The order of the slices: the baseline before every two others, which come in rounds, each round
/// holding every configuration once in an order of its own. The same in every run.
class Schedule {
public:
    explicit Schedule(size_t configurations);

    [[nodiscard]] size_t Next();
    /// The slice of `configuration` did not count: it comes again behind a baseline slice, unless
    /// it was such a second try.
    void Again(size_t configuration);
    /// How long the next slice is, as a part of the usual length: 0.75 to 1.25.
    [[nodiscard]] double Length();

private:
    [[nodiscard]] u64 Random();

    size_t configurations;
    std::vector<size_t> round;
    std::vector<size_t> again;
    bool second_try{};
    u32 since_baseline{2};
    u64 state{0x9E3779B97F4A7C15ULL};
};

enum class Spoiled : u8 {
    No,
    Scene, ///< other draws a frame than the rest: the camera moved, or something came into view
    Hitch, ///< a frame took far longer than the rest: loading, or a shader build
    Short, ///< too few frames: paused
};

struct Slice {
    size_t configuration{};
    double start{}; ///< seconds
    double end{};
    double draws{}; ///< per frame
    double busy_ms{}; ///< per frame, of the thread that runs the draws (GPUBack)
    double idle_ms{};
    std::vector<float> frame_ms;
    double hitch_ms{}; ///< what its hitches took beyond an ordinary frame, all together
    Spoiled spoiled{Spoiled::No};

    [[nodiscard]] double MeanMs() const;
};

/// Marks a slice spoiled by what it shows alone. `part_draws`: draws a frame in each part of it.
void CheckSlice(Slice& slice, std::span<const double> part_draws);
/// Marks the slices whose draws a frame are off the median of the rest.
void CheckScenes(std::span<Slice> slices);

/// The difference from the baseline over the pairs: the mean without the largest and the smallest
/// fifth, with its interval (Yuen's, Student's t on the winsorized variance).
struct Difference {
    size_t pairs{};
    double mean{};
    double plain{}; ///< the mean of all pairs
    double half95{}; ///< half the 95% interval
    double p{1.0};   ///< of a difference this large by chance
};
/// `shared`: how much larger the variance of the mean is than that of as many independent
/// differences, for those that share a baseline slice.
[[nodiscard]] Difference TrimmedDifference(std::span<const double> differences,
                                           double shared = 1.0);
/// Two-sided p value of Student's t.
[[nodiscard]] double StudentP(double t, double degrees);
/// The t whose two-sided p value is `p`.
[[nodiscard]] double StudentT(double p, double degrees);

struct Result {
    size_t slices{};
    size_t spoiled{};
    size_t hitched{};           ///< of the spoiled ones, by a hitch
    double hitch_ms{};          ///< a frame, over the good and the hitched slices
    double hitch_p{1.0};        ///< of this many more hitched slices than the baseline by chance
    double mean_ms{};
    double p50_ms{};
    double p95_ms{};
    double p99_ms{};
    double busy_ms{};
    double idle_ms{};
    std::optional<Difference> frame; ///< frame time against the baseline, ms
    std::optional<Difference> busy;  ///< the back's work against the baseline, ms a frame
};
/// By configuration. Each good slice is compared with the good baseline slices before and after
/// it, within `reach` seconds, weighted by how near they are: a steady drift cancels out. One
/// without both is not compared. Slices between the same two make one pair.
[[nodiscard]] std::vector<Result> Analyse(std::span<const Slice> slices, size_t configurations,
                                          double reach);

/// The results as lines of text. Verdicts only with `final`: looking every minute until one shows
/// up would find one by chance too often.
[[nodiscard]] std::vector<std::string> Table(std::span<const Configuration> configurations,
                                             std::span<const Result> results,
                                             std::span<const Slice> slices, bool final);

/// Where the back ran, counted since the start (Common::PinChecks).
struct Placement {
    u64 checks{};
    u64 off{};     ///< it was allowed off its own core
    u64 running{}; ///< checks that found it running
    u64 shared{};  ///< of those, with another busy thread on the same core
};

struct Options {
    double delay{20.0};
    double slice{2.0};
    double warmup{0.5};
    double minutes{9.0};
    double min_draws{1000.0};
};
[[nodiscard]] Options ReadOptions();

/// What the thread that runs the draws has counted when a frame ends.
struct Sample {
    u64 present_ns{}; ///< when the frame was presented
    u64 draws{};
    u64 idle_ticks{};
    u64 ticks{}; ///< Nx2Profile::Ticks
};

class Cycle {
public:
    Cycle(Plan plan, std::span<const Switch> switches, const Options& options,
          std::function<void(const std::string&)> log, Placement (*placement)() = nullptr);
    /// Puts the switches back as they were at launch, for the next game in this process. The GPU
    /// threads have stopped by then.
    ~Cycle();
    Cycle(const Cycle&) = delete;
    Cycle& operator=(const Cycle&) = delete;

    /// Once a frame. Returns the switches to turn on when they have to change now: the caller sets
    /// them where nothing runs that reads them, and calls Flipped there.
    [[nodiscard]] std::optional<u64> Frame(const Sample& sample);
    void Flipped();
    /// Whether any setting turns `name` on.
    [[nodiscard]] bool Uses(std::string_view name) const;

    /// Logs what there is so far, with verdicts when it is the `final` look at it.
    void Report(std::string_view title, bool final);
    /// The final report when the game closes. Leaves out the last slices: reaching for the
    /// controller, a notification and the way to the menu slow the game down.
    void Close();

private:
    enum class State : u8 { Waiting, Running };

    [[nodiscard]] double Seconds(u64 ns) const;
    [[nodiscard]] bool Steady(const Sample& sample);
    /// Ends the slice, returns whether the scene is still the same.
    [[nodiscard]] bool EndSlice();
    [[nodiscard]] u64 Begin(size_t configuration, const Sample& sample);
    void LogSlices();
    [[nodiscard]] std::vector<u64> ReadWork() const;
    void ReportWork();
    void ReportPlacement();

    Plan plan;
    std::span<const Switch> switches;
    Options options;
    std::function<void(const std::string&)> log;
    Schedule schedule;

    State state{State::Waiting};
    u64 first_ns{};
    /// Waiting: draws a frame over the last few stretches
    std::deque<double> stretches;
    Sample stretch_start{};
    u32 stretch_frames{};

    /// Running: the slice, from the end of its warm-up
    size_t configuration{};
    u64 slice_start_ns{};
    double slice_seconds{};
    u64 last_ns{};
    bool measuring{};
    std::vector<Sample> samples;
    std::vector<Slice> slices;
    double measured{};  ///< seconds of slices since this scene's start
    double reported{};
    bool done{};
    double done_at{};
    size_t logged_slices{};
    double scene_draws{};

    std::vector<u64> work_start;
    size_t work_configuration{};
    u32 frames{};
    u32 work_frames_start{};
    struct Work {
        std::vector<u64> done;
        u64 frames{};
    };
    std::vector<Work> work; ///< by configuration

    Placement (*placement)();
    Placement placement_start{};       ///< at the end of the slice's warm-up
    std::vector<Placement> placements; ///< by configuration, over what is measured
};

/// The value of EDEN_NX2_AB_CYCLE, null when it is off.
[[nodiscard]] inline const char* Asked() {
    const char* const value = std::getenv("EDEN_NX2_AB_CYCLE");
    return value != nullptr && value[0] != '\0' && std::string_view{value} != "0" ? value : nullptr;
}

/// Whether BackIdle measures. Set before the GPU threads start (VideoCore::CreateGPU).
inline bool g_time_back{};
inline void ReadSwitch() {
    g_time_back = Asked() != nullptr;
}
/// How long the back has waited so far. Only the back writes it.
inline u64 g_back_idle_ticks{};

/// The back waits for work or for GPURender while this lives. Waits for room in GPURender's ring
/// are not covered and count as work, as in the profile.
class BackIdle {
public:
    BackIdle() noexcept {
        Resume();
    }
    ~BackIdle() noexcept {
        Pause();
    }
    BackIdle(const BackIdle&) = delete;
    BackIdle& operator=(const BackIdle&) = delete;

    void Pause() noexcept {
        if (start != 0) {
            g_back_idle_ticks += Nx2Profile::Ticks() - start;
            start = 0;
        }
    }
    void Resume() noexcept {
        if (g_time_back) {
            start = Nx2Profile::Ticks();
        }
    }

private:
    u64 start{};
};

} // namespace VideoCommon::AbCycle
