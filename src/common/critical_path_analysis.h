// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <functional>
#include <map>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "common/critical_path.h"

// What EDEN_NX2_CRITICAL_PATH makes of a recording (critical_path.h).
//
// Each thread, guest thread and the host GPU is an actor: a line of work cut by waits. Every wait
// has a release: the actor and the time that let it end. The critical path starts at a present and
// goes back in time: along the actor's work to its last wait, from that wait's end to its release
// (that stretch is latency: nobody worked on what it waited for), and on from there on the actor
// that released it. Every moment is one actor's work, latency, or unexplained.
//
// What a contributor is worth is not its time on the path, as another path takes over once it is
// shorter: the schedule is played again without it, every wait ending when its releases allow. That
// is an estimate, no bound: a dependency nobody recorded doesn't hold that schedule back, and a
// wait whose release is not known keeps its length even if its real cause is what was left out.
namespace Common::CriticalPath {

struct CpuSample {
    u64 time;
    u64 cpu_ns; ///< The thread's CPU time
};

struct ThreadLog {
    std::string name;
    Role role{Role::Other};
    std::vector<Event> events; ///< As recorded: ordered by time
    std::vector<CpuSample> cpu;
    u64 valid_from{}; ///< Older events were overwritten; 0: none lost
    u64 lost{};
    u64 open_since{}; ///< A wait still open at the end; 0: none
    Site open_site{Site::None};
};

struct GuestThread {
    std::string name;
    bool application{};
};

struct Capture {
    u64 begin{};
    u64 end{};
    double ns_per_tick{1.0};
    std::vector<ThreadLog> threads;
    std::map<u32, GuestThread> guests;
    std::function<std::string(Site, u16)> detail;
};

enum class Class : u8 {
    Work,
    NotRunning,  ///< Work, but the OS did not run the thread: a lock, the driver, or preempted
    Latency,     ///< From a release to the end of its wait
    Outside,     ///< Waits for something outside: a timer, the display, a thread without a log
    Unexplained,
};

struct Contributor {
    std::string actor;
    std::string site;
    Class kind;

    [[nodiscard]] auto operator<=>(const Contributor&) const = default;
};

struct Share {
    std::vector<float> path_ms;    ///< Per frame, on the path through all frames
    double present_ms{};           ///< A frame, on the path back from each present to the last one
    double saved_ms{};             ///< Estimate a frame, if it were zero; only with `replayed`
    bool replayed{};
    double joint_ms{};             ///< ...without the work of `joint_with` too: a chain as long
    std::string joint_with;
};

struct Result {
    size_t frames{};
    double frame_ms{};
    std::vector<float> frame_times;
    std::map<Contributor, Share> shares;
    /// Without all of an actor's work, or without every latency (actor "").
    std::map<std::string, double> actor_saved_ms;
    std::map<std::string, double> actor_path_ms;
    std::map<std::string, double> actor_busy_ms;
    /// Path hand-overs a frame, "waiter <- releaser".
    std::map<std::string, double> handovers;
    /// Unexplained time on the path, by the sites around it.
    std::map<std::string, double> unexplained;
    double overlap_ms{};  ///< How long before a frame's present the game began the next one
    double latency_ms{};  ///< From the game beginning a frame to its present
    size_t overlap_frames{};
    double chunks{}; ///< A frame: tells scenes apart
    u64 lost{};
    double clipped_ms{};       ///< Cut off the start, where events were lost
    double replay_error_ms{};  ///< The unchanged schedule played again against the recorded one
};

/// Empty (frames 0) without two presents, or once `stop` is set.
[[nodiscard]] Result Analyse(const Capture& recording, const std::atomic<bool>* stop = nullptr);

/// The recordings of the scene most of them are of, together.
[[nodiscard]] std::vector<const Result*> SameScene(std::span<const Result> results);

/// The lines of the table.
[[nodiscard]] std::vector<std::string> Table(std::span<const Result* const> results);

/// Chrome trace format (Perfetto opens it): the actors' work and waits, releases as arrows, and the
/// path. At most `max_bytes`: it ends earlier then. Empty once `stop` is set.
[[nodiscard]] std::string ChromeTrace(const Capture& recording, size_t max_bytes,
                                      const std::atomic<bool>* stop = nullptr);

} // namespace Common::CriticalPath
