// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <optional>
#include <unordered_map>

#include <fmt/format.h>

#include "common/critical_path_analysis.h"

namespace Common::CriticalPath {

namespace {

constexpr s32 NoActor = -1;
constexpr s32 NoWait = -1;
constexpr size_t Replays = 24;  ///< Contributors played without, by their time on the path
constexpr size_t TableRows = 15;

enum class Match : u8 {
    AtLeast, ///< The first signal of at least the value
    Same,    ///< The last signal of the value within the wait
    Any,     ///< The last signal within the wait
    Position, ///< As Same, but the signal can have been made just before the wait began
    Own,      ///< It ended by itself: a poll that gave up
    Outside,  ///< Nothing here releases it
};

struct SiteInfo {
    const char* name;
    Match match{Match::Outside};
    Channel channel{Channel::None};
    /// The only thread that can release it, for sites where it signals only a sleeping waiter:
    /// without a signal it did so at the end of the wait, as a poll sees it at once. Where several
    /// threads can, a wait without a signal stays unexplained.
    Role role{Role::Other};
};

constexpr auto Sites = [] {
    std::array<SiteInfo, static_cast<size_t>(Site::Count)> sites{};
    const auto set = [&sites](Site site, SiteInfo info) {
        sites[static_cast<size_t>(site)] = info;
    };
    set(Site::None, {"?"});
    set(Site::FrontQueue, {"no guest commands", Match::AtLeast, Channel::Command});
    set(Site::FrontPendingCommand,
        {"suspended channels, until a guest command", Match::AtLeast, Channel::Command});
    set(Site::FrontPendingList,
        {"suspended channels, until a list copy", Match::AtLeast, Channel::GpuTick});
    set(Site::FrontPendingRelease,
        {"suspended channels, until a GPU release", Match::Same, Channel::Semaphore});
    set(Site::FrontPendingSent,
        {"suspended channels, until a release sent but not landed", Match::Own});
    set(Site::FrontPendingWord,
        {"suspended channels, until a word stored by an unknown thread", Match::Same, Channel::Semaphore});
    set(Site::FrontDrain, {"wait for the back", Match::Position, Channel::WakeFront});
    set(Site::FrontSnapshot, {"wait for a list snapshot", Match::AtLeast, Channel::SnapshotDone,
                              Role::Snapshot});
    set(Site::BackQueue, {"no entries from the front", Match::Any, Channel::WakeBack, Role::Front});
    set(Site::BackJoin, {"join GPURender", Match::Any, Channel::WakeBackRender, Role::Render});
    set(Site::BackLend, {"lend to GPURender", Match::Any, Channel::WakeBackRender, Role::Render});
    set(Site::BackRoom,
        {"GPURender's ring is full", Match::Any, Channel::WakeBackRender, Role::Render});
    set(Site::RenderQueue, {"no packets from the back", Match::Any, Channel::WakeRender,
                            Role::Back});
    set(Site::BackSpin, {"polls before it submits deferred work", Match::Own});
    set(Site::BackAsked, {"idle until asked to submit", Match::Any, Channel::AskFlush});
    set(Site::RenderSpin, {"polls before it submits deferred work", Match::Own});
    set(Site::RenderAsked, {"idle until asked to submit", Match::Any, Channel::AskFlush});
    set(Site::SpinMutex, {"cache lock", Match::Same, Channel::SpinMutex});
    set(Site::FenceDone, {"wait for a fence", Match::Same, Channel::FenceDone});
    set(Site::ListSync, {"command list sync"});
    set(Site::BackReceived, {"entries from the front", Match::AtLeast, Channel::SplitRing});
    set(Site::RenderReceived, {"packets from the back", Match::AtLeast, Channel::RenderRing});
    set(Site::WorkerQueue, {"no chunks", Match::AtLeast, Channel::Chunk});
    set(Site::WorkerDrain, {"wait for the Vulkan worker", Match::Outside, Channel::None,
                            Role::Worker});
    set(Site::PipelineBuild, {"pipeline build"});
    set(Site::SubmitQueue, {"nothing to submit", Match::Outside, Channel::None, Role::Worker});
    set(Site::SubmitRoom, {"wait for the submit thread", Match::Outside, Channel::None,
                           Role::Submit});
    set(Site::QueueLock, {"host queue lock", Match::Any, Channel::QueueLock});
    set(Site::GpuTick, {"wait for the host GPU", Match::AtLeast, Channel::GpuTick});
    set(Site::TickRecorded, {"poll for a submission", Match::AtLeast, Channel::TickRecorded});
    set(Site::CommandDone, {"wait for a GPU command", Match::AtLeast, Channel::CommandDone});
    set(Site::SyncRequest, {"wait for a GPU sync request", Match::AtLeast, Channel::SyncRequest});
    set(Site::ReadRecorded, {"wait for a read-back's copy", Match::Same, Channel::ReadRecorded});
    set(Site::Syncpoint, {"wait for a syncpoint", Match::Same, Channel::Syncpoint});
    set(Site::FenceQueue, {"no fences", Match::Any, Channel::WakeFence});
    set(Site::PresentQueue, {"no frame to present", Match::AtLeast, Channel::PresentQueue});
    set(Site::PresentFrame, {"no free presentation frame", Match::Any, Channel::FreeFrame});
    set(Site::PresentDone, {"presentation frame in use", Match::Outside, Channel::None,
                            Role::GpuWatch});
    set(Site::SwapchainImage, {"swapchain image"});
    set(Site::Pacing, {"pacing"});
    set(Site::SnapshotQueue, {"nothing to copy", Match::AtLeast, Channel::SnapshotQueue});
    set(Site::KernelWait, {"kernel wait", Match::Same, Channel::KernelWake});
    set(Site::QueueSubmit, {"vkQueueSubmit"});
    set(Site::QueuePresent, {"vkQueuePresent"});
    set(Site::Composite, {"composite"});
    set(Site::FenceRelease, {"fence releases"});
    set(Site::ReadBack, {"read-back"});
    return sites;
}();

const SiteInfo& InfoOf(Site site) {
    return Sites[std::min(static_cast<size_t>(site), Sites.size() - 1)];
}

std::string SvcName(u16 svc) {
    switch (svc) {
    case 0x0B:
        return "sleep";
    case 0x18:
        return "wait for sync objects";
    case 0x1A:
        return "wait for a lock";
    case 0x1C:
        return "wait for a condvar";
    case 0x21:
    case 0x22:
    case 0x23:
        return "wait for an IPC reply";
    case 0x34:
        return "wait for an address";
    case 0x43:
    case 0x44:
        return "wait for a request";
    default:
        return fmt::format("wait in SVC {:#x}", svc);
    }
}

struct Release {
    s32 actor{NoActor};
    u64 time{};
};

struct Wait {
    u64 begin{};
    u64 end{};
    u32 site{}; ///< Name
    std::array<Release, 2> releases{};
    bool outside{}; ///< Nothing recorded releases it
    bool own{};     ///< It ended by itself
    bool open{};
    // For the replay
    s32 order{};
    std::array<s32, 2> after{NoWait, NoWait}; ///< The releaser's last wait before the release

    [[nodiscard]] Release Binding() const {
        Release last{};
        for (const Release& release : releases) {
            if (release.actor != NoActor && (last.actor == NoActor || release.time > last.time)) {
                last = release;
            }
        }
        return last;
    }
};

struct Span {
    u64 begin;
    u64 end;
    u32 site;
};

/// A stretch of work.
struct Piece {
    u64 begin;
    u64 end;
    u32 running;   ///< Contributor
    u32 off;       ///< Contributor of its part the thread did not run
    float off_part;
};

struct OnCore {
    u64 begin;
    u64 end;
    u32 thread; ///< Of the recording
};

struct Actor {
    std::string name;
    std::vector<Wait> waits; ///< Not overlapping, in order
    std::vector<Span> spans;
    std::vector<Piece> pieces;
    std::vector<OnCore> cores; ///< Guest threads: where they ran
    s32 thread{NoActor};       ///< Host threads: their log
    bool logs_waits{};
    bool application{};
};

struct Signal {
    u64 time;
    u64 value;
    s32 actor;
};

struct Step {
    u64 begin;
    u64 end;
    s32 actor;
    u32 contributor;
};

class Analysis {
public:
    Analysis(const Capture& recording_, const std::atomic<bool>* stop_)
        : recording{recording_}, stop{stop_} {
        Clip();
        BuildActors();
        CollectSignals();
        AddGpu();
        AddGuestWaits();
        AddHostWaits();
        for (Actor& actor : actors) {
            std::ranges::stable_sort(actor.waits, {}, &Wait::end);
        }
        if (Stopped()) {
            presents.clear();
            return;
        }
        SnapReleases();
        for (Actor& actor : actors) {
            Unnest(actor);
        }
        BuildPieces();
    }

    [[nodiscard]] Result Run();
    [[nodiscard]] std::string Trace(size_t max_bytes);

private:
    [[nodiscard]] bool Stopped() const {
        return stop != nullptr && stop->load(std::memory_order_relaxed);
    }
    [[nodiscard]] double Ms(u64 ticks) const {
        return static_cast<double>(ticks) * recording.ns_per_tick / 1e6;
    }
    u32 Name(const std::string& name) {
        const auto [it, added] = name_ids.try_emplace(name, static_cast<u32>(names.size()));
        if (added) {
            names.push_back(name);
        }
        return it->second;
    }
    u32 Contribute(s32 actor, u32 site, Class kind) {
        const u64 key = (static_cast<u64>(static_cast<u32>(actor)) << 35) | (u64{site} << 3) |
                        static_cast<u64>(kind);
        const auto [it, added] = contributor_ids.try_emplace(key,
                                                             static_cast<u32>(contributors.size()));
        if (added) {
            contributors.push_back({actor, site, kind});
        }
        return it->second;
    }

    void Clip();
    void BuildActors();
    void CollectSignals();
    void AddGpu();
    void AddGuestWaits();
    void AddHostWaits();
    void SnapReleases();
    void Unnest(Actor& actor);
    void BuildPieces();

    s32 GuestActor(u32 thread);
    /// Who ran on this log's thread at `time`.
    [[nodiscard]] s32 ActorAt(size_t thread, u64 time) const;
    [[nodiscard]] s32 ActorOf(Role role) const {
        return roles[static_cast<size_t>(role)];
    }
    [[nodiscard]] std::optional<Release> Find(Match match, Channel channel, u64 value, u64 begin,
                                              u64 end) const;

    /// The last wait of `actor` that began before `time`.
    [[nodiscard]] s32 WaitBefore(s32 actor, u64 time) const;
    /// The last one that was over at `time`.
    [[nodiscard]] s32 WaitOver(s32 actor, u64 time) const;

    template <typename OnStep, typename OnHandover>
    void Walk(s32 actor, u64 from, u64 to, OnStep&& on_step, OnHandover&& on_handover) const;
    [[nodiscard]] std::string Around(s32 actor, s32 wait) const;

    void PrepareReplay();
    /// From the first present to the last with these contributors' time gone.
    [[nodiscard]] double Replay(const std::vector<bool>& gone) const;

    const Capture& recording;
    const std::atomic<bool>* stop;
    u64 first{}; ///< Nothing before it counts
    u64 last{};

    std::vector<Actor> actors;
    std::array<s32, static_cast<size_t>(Role::Count)> roles;
    s32 gpu{NoActor};
    std::map<u32, s32> guest_actors;
    struct CoreRun {
        u64 begin;
        u32 thread; ///< Guest thread, 0 for none
    };
    std::vector<std::vector<CoreRun>> core_runs; ///< By log; empty for other threads
    std::vector<s32> log_actors;

    std::array<std::vector<Signal>, static_cast<size_t>(Channel::Count)> signals;
    std::array<std::vector<u64>, static_cast<size_t>(Channel::Count)> highest; ///< Value so far
    std::array<std::unordered_map<u64, std::vector<u32>>, static_cast<size_t>(Channel::Count)>
        by_value;

    std::vector<std::string> names;
    std::unordered_map<std::string, u32> name_ids;
    struct ContributorId {
        s32 actor;
        u32 site;
        Class kind;
    };
    std::vector<ContributorId> contributors;
    std::unordered_map<u64, u32> contributor_ids;

    struct Frame {
        u64 time;
        u64 number;
        s32 actor;
    };
    std::vector<Frame> presents;
    std::vector<Frame> guest_presents;

    struct ReplayStep {
        s32 actor;
        s32 wait;
        std::array<bool, 2> known; ///< The release's part of the schedule was played before
        u32 latency;
        u32 outside;
    };
    std::vector<ReplayStep> replay_order;
};

void Analysis::Clip() {
    first = recording.begin;
    last = recording.end;
    u64 clipped = first;
    for (const ThreadLog& log : recording.threads) {
        clipped = std::max(clipped, log.valid_from);
    }
    // A thread that lost nearly everything leaves holes in the others' chains instead.
    if (clipped < last && last - clipped >= (last - first) / 4) {
        first = clipped;
    }
}

s32 Analysis::GuestActor(u32 thread) {
    const auto [it, added] = guest_actors.try_emplace(thread, static_cast<s32>(actors.size()));
    if (added) {
        Actor& actor = actors.emplace_back();
        const auto known = recording.guests.find(thread);
        actor.name = known != recording.guests.end()
                         ? fmt::format("t{} {}", thread, known->second.name)
                         : fmt::format("t{}", thread);
        actor.application = known != recording.guests.end() && known->second.application;
        actor.logs_waits = true;
    }
    return it->second;
}

void Analysis::BuildActors() {
    roles.fill(NoActor);
    core_runs.resize(recording.threads.size());
    log_actors.assign(recording.threads.size(), NoActor);
    for (size_t index = 0; index < recording.threads.size(); ++index) {
        const ThreadLog& log = recording.threads[index];
        std::vector<CoreRun>& runs = core_runs[index];
        for (const Event& event : log.events) {
            if (event.kind != Event::Kind::Switch) {
                continue;
            }
            if (runs.empty()) {
                runs.push_back({0, static_cast<u32>(event.value >> 32)});
            }
            runs.push_back({event.time, static_cast<u32>(event.value)});
        }
        if (!runs.empty()) {
            for (size_t i = 0; i < runs.size(); ++i) {
                if (runs[i].thread != 0) {
                    const u64 end = i + 1 < runs.size() ? runs[i + 1].begin : last;
                    actors[GuestActor(runs[i].thread)].cores.push_back(
                        {std::max(runs[i].begin, first), std::max(end, first),
                         static_cast<u32>(index)});
                }
            }
            continue;
        }
        if (log.role == Role::GpuWatch) {
            // It only sees the host GPU pass ticks.
            gpu = log_actors[index] = static_cast<s32>(actors.size());
            roles[static_cast<size_t>(Role::GpuWatch)] = gpu;
            Actor& actor = actors.emplace_back();
            actor.name = "host GPU";
            actor.logs_waits = true;
            continue;
        }
        const auto id = static_cast<s32>(actors.size());
        log_actors[index] = id;
        Actor& actor = actors.emplace_back();
        actor.name = log.name;
        actor.thread = static_cast<s32>(index);
        actor.logs_waits = log.open_since != 0 ||
                           std::ranges::any_of(log.events, [](const Event& event) {
                               return event.kind == Event::Kind::Wait;
                           });
        if (log.role != Role::Other) {
            roles[static_cast<size_t>(log.role)] = id;
        }
    }
    std::map<std::string, u32> seen;
    for (Actor& actor : actors) {
        std::ranges::sort(actor.cores, {}, &OnCore::begin);
        if (const u32 same = ++seen[actor.name]; same > 1) {
            actor.name += fmt::format(" #{}", same);
        }
    }
}

s32 Analysis::ActorAt(size_t thread, u64 time) const {
    const std::vector<CoreRun>& runs = core_runs[thread];
    if (runs.empty()) {
        return log_actors[thread];
    }
    // A switch happens on the thread that is left.
    auto it = std::ranges::lower_bound(runs, time, {}, &CoreRun::begin);
    it -= it == runs.begin() ? 0 : 1;
    if (it->thread == 0) {
        return NoActor;
    }
    return guest_actors.at(it->thread);
}

void Analysis::CollectSignals() {
    for (size_t index = 0; index < recording.threads.size(); ++index) {
        for (const Event& event : recording.threads[index].events) {
            if (event.kind == Event::Kind::Signal && event.id < signals.size()) {
                // Whoever sees the host GPU's counter first notes it.
                const bool of_gpu = event.id == static_cast<u8>(Channel::GpuTick) && gpu != NoActor;
                signals[event.id].push_back(
                    {event.time, event.value, of_gpu ? gpu : ActorAt(index, event.time)});
            } else if (event.kind == Event::Kind::Mark && event.time >= first) {
                auto& marks = event.id == static_cast<u8>(Mark::Presented) ? presents
                                                                           : guest_presents;
                marks.push_back({event.time, event.value, ActorAt(index, event.time)});
            }
        }
    }
    for (size_t channel = 0; channel < signals.size(); ++channel) {
        auto& list = signals[channel];
        std::ranges::stable_sort(list, {}, &Signal::time);
        u64 most = 0;
        for (size_t i = 0; i < list.size(); ++i) {
            most = std::max(most, list[i].value);
            highest[channel].push_back(most);
            by_value[channel][list[i].value].push_back(static_cast<u32>(i));
        }
    }
    std::ranges::sort(presents, {}, &Frame::time);
    std::ranges::sort(guest_presents, {}, &Frame::time);
}

std::optional<Release> Analysis::Find(Match match, Channel channel, u64 value, u64 begin,
                                      u64 end) const {
    const auto index = static_cast<size_t>(channel);
    const std::vector<Signal>& list = signals[index];
    const Signal* found = nullptr;
    // Most signals are made just before what they announce is visible, some just after.
    const u64 slack = static_cast<u64>(2000.0 / recording.ns_per_tick);
    switch (match) {
    case Match::AtLeast: {
        const auto it = std::ranges::lower_bound(highest[index], value);
        if (it != highest[index].end()) {
            found = &list[static_cast<size_t>(it - highest[index].begin())];
        }
        break;
    }
    case Match::Same:
    case Match::Position: {
        const auto of_value = by_value[index].find(value);
        if (of_value != by_value[index].end()) {
            const auto it = std::ranges::upper_bound(of_value->second, end, {},
                                                     [&](u32 i) { return list[i].time; });
            if (it != of_value->second.begin() &&
                list[*(it - 1)].time + (match == Match::Position ? slack : 0) > begin) {
                found = &list[*(it - 1)];
            } else if (it != of_value->second.end()) {
                found = &list[*it];
            }
        }
        break;
    }
    case Match::Any: {
        const auto it = std::ranges::upper_bound(list, end, {}, &Signal::time);
        if (it != list.begin() && (it - 1)->time > begin) {
            found = &*(it - 1);
        } else if (it != list.end()) {
            found = &*it;
        }
        break;
    }
    case Match::Own:
    case Match::Outside:
        break;
    }
    if (found == nullptr || found->actor == NoActor || found->time > end + slack) {
        return std::nullopt;
    }
    return Release{found->actor, std::min(found->time, end)};
}

void Analysis::AddGpu() {
    if (gpu == NoActor) {
        return;
    }
    struct Submission {
        u64 tick;
        u64 begin;
        u64 end;
        s32 actor;
    };
    std::vector<Submission> submissions;
    for (size_t index = 0; index < recording.threads.size(); ++index) {
        for (const Event& event : recording.threads[index].events) {
            if (event.kind == Event::Kind::Work && event.id == static_cast<u8>(Site::QueueSubmit) &&
                event.value != 0) {
                submissions.push_back({event.value, event.time - event.duration, event.time,
                                       ActorAt(index, event.time)});
            }
        }
    }
    std::ranges::sort(submissions, {}, &Submission::tick);
    const u32 idle = Name("nothing submitted");
    Actor& actor = actors[gpu];
    u64 free_at = first;
    for (const Submission& submission : submissions) {
        const auto done = Find(Match::AtLeast, Channel::GpuTick, submission.tick, 0, ~u64{0} / 2);
        if (!done) {
            break;
        }
        // The driver hands the work over late in the call; when it was done before the call
        // returned, somewhere in it.
        const u64 start = done->time > submission.end ? submission.end : submission.begin;
        if (start > free_at && start < done->time) {
            actor.waits.push_back({.begin = free_at,
                                   .end = start,
                                   .site = idle,
                                   .releases = {Release{submission.actor, start}}});
        } else if (start >= first && submission.actor != NoActor) {
            // The queue had work: it can't be had before it was submitted all the same.
            const u64 at = std::max(free_at, start);
            actor.waits.push_back({.begin = at,
                                   .end = at,
                                   .site = idle,
                                   .releases = {Release{submission.actor, start}}});
        }
        free_at = std::max(free_at, done->time);
    }
}

void Analysis::AddGuestWaits() {
    struct Switch {
        u64 time;
        u32 log;
        u32 from;
        u32 to;
    };
    std::vector<Switch> switches;
    std::unordered_map<u32, std::vector<std::pair<u64, u16>>> began; ///< Guest waits by thread
    for (size_t index = 0; index < recording.threads.size(); ++index) {
        for (const Event& event : recording.threads[index].events) {
            if (event.kind == Event::Kind::Switch) {
                switches.push_back({event.time, static_cast<u32>(index),
                                    static_cast<u32>(event.value >> 32),
                                    static_cast<u32>(event.value)});
            } else if (event.kind == Event::Kind::GuestWait) {
                began[static_cast<u32>(event.value)].emplace_back(event.time, event.detail);
            }
        }
    }
    std::ranges::stable_sort(switches, {}, &Switch::time);
    for (auto& [thread, list] : began) {
        std::ranges::stable_sort(list, {}, &std::pair<u64, u16>::first);
    }
    const u32 ready = Name("ready, but its core is busy");
    std::unordered_map<u32, std::pair<u64, u64>> off; ///< Since when, and when it had begun to run
    std::unordered_map<u32, u64> on;
    for (const Switch& change : switches) {
        if (change.from != 0) {
            off[change.from] = {change.time, on[change.from]};
        }
        if (change.to == 0) {
            continue;
        }
        on[change.to] = change.time;
        const auto left = off.find(change.to);
        const u64 begin = left != off.end() ? left->second.first : first;
        const u64 ran_since = left != off.end() ? left->second.second : 0;
        if (change.time <= first || begin >= change.time) {
            continue;
        }
        Wait wait{.begin = std::max(begin, first), .end = change.time, .site = ready};
        // Its state changed before it left its core, or once it had been taken off it.
        std::optional<u64> since;
        if (const auto list = began.find(change.to); list != began.end()) {
            const auto it = std::ranges::upper_bound(list->second, change.time, {},
                                                     &std::pair<u64, u16>::first);
            if (it != list->second.begin() && (it - 1)->first >= ran_since) {
                since = (it - 1)->first;
                wait.site = Name(SvcName((it - 1)->second));
            }
        }
        const std::optional<Release> woken =
            Find(Match::Same, Channel::KernelWake, change.to, since.value_or(begin), change.time);
        if (woken) {
            wait.releases[0] = *woken;
        }
        // The core was not free before this moment, unless this thread took it from the other.
        const auto gave_up = [&] {
            const auto list = began.find(change.from);
            if (list == began.end()) {
                return false;
            }
            const auto it = std::ranges::upper_bound(list->second, change.time, {},
                                                     &std::pair<u64, u16>::first);
            return it != list->second.begin() && (it - 1)->first >= on[change.from];
        };
        if (change.from != 0 && (!woken || gave_up())) {
            wait.releases[1] = {GuestActor(change.from), change.time};
        }
        wait.outside = wait.releases[0].actor == NoActor && wait.releases[1].actor == NoActor;
        actors[GuestActor(change.to)].waits.push_back(wait);
    }
    for (const auto& [thread, since] : off) {
        if (since.first > on[thread] && since.first < last) {
            actors[GuestActor(thread)].waits.push_back(
                {.begin = std::max(since.first, first), .end = last, .site = ready, .open = true});
        }
    }
}

void Analysis::AddHostWaits() {
    const u64 ready_ticks = static_cast<u64>(300.0 / recording.ns_per_tick);
    std::map<std::pair<u8, u16>, u32> site_names;
    const auto name_of = [&](Site site, u16 detail) {
        const auto [it, added] = site_names.try_emplace({static_cast<u8>(site), detail});
        if (added) {
            std::string name = InfoOf(site).name;
            if (detail != 0 && recording.detail) {
                if (const std::string text = recording.detail(site, detail); !text.empty()) {
                    name += fmt::format(" ({})", text);
                }
            }
            it->second = Name(name);
        }
        return it->second;
    };
    for (size_t index = 0; index < recording.threads.size(); ++index) {
        const ThreadLog& log = recording.threads[index];
        for (const Event& event : log.events) {
            if ((event.kind != Event::Kind::Wait && event.kind != Event::Kind::Work) ||
                event.time < first || event.id >= Sites.size()) {
                continue;
            }
            const s32 id = ActorAt(index, event.time);
            if (id == NoActor || id == gpu) {
                continue;
            }
            const auto site = static_cast<Site>(event.id);
            const u64 begin = std::max(event.time - std::min<u64>(event.duration, event.time),
                                       first);
            if (event.kind == Event::Kind::Work) {
                actors[id].spans.push_back({begin, event.time, name_of(site, 0)});
                continue;
            }
            const SiteInfo& info = InfoOf(site);
            Wait wait{.begin = begin, .end = event.time, .site = name_of(site, event.detail)};
            auto release = Find(info.match, info.channel, event.value, begin, event.time);
            if (release && release->actor == id) {
                release.reset();
            }
            if (!release && ActorOf(info.role) != NoActor && ActorOf(info.role) != id) {
                release = Release{ActorOf(info.role), event.time};
            }
            wait.releases[0] = release.value_or(Release{});
            wait.outside = info.match == Match::Outside && info.role == Role::Other;
            wait.own = info.match == Match::Own;
            // What was ready is no wait.
            if (wait.releases[0].actor == NoActor && wait.end - wait.begin < ready_ticks) {
                continue;
            }
            actors[id].waits.push_back(wait);
        }
        if (log.open_since != 0 && log.open_since < last && log_actors[index] != NoActor) {
            actors[log_actors[index]].waits.push_back({.begin = std::max(log.open_since, first),
                                                       .end = last,
                                                       .site = name_of(log.open_site, 0),
                                                       .open = true});
        }
    }
}

/// A releaser that is itself waiting at the moment of a release released it just before it began
/// to wait: a thread that polls sees what it did a little later.
void Analysis::SnapReleases() {
    std::vector<std::vector<std::pair<u64, u64>>> busy(actors.size());
    for (size_t id = 0; id < actors.size(); ++id) {
        for (const Wait& wait : actors[id].waits) {
            if (wait.end > wait.begin) {
                busy[id].emplace_back(wait.begin, wait.end);
            }
        }
        std::ranges::sort(busy[id]);
    }
    for (Actor& actor : actors) {
        for (Wait& wait : actor.waits) {
            for (Release& release : wait.releases) {
                if (release.actor == NoActor) {
                    continue;
                }
                const auto& waits_of = busy[release.actor];
                auto it = std::ranges::upper_bound(waits_of, release.time, {},
                                                   &std::pair<u64, u64>::first);
                // Nested waits: the outermost one that covers the moment is close by.
                for (int look = 0; look < 4 && it != waits_of.begin(); ++look) {
                    --it;
                    if (it->first < release.time && it->second > release.time) {
                        release.time = it->first;
                    }
                }
            }
        }
    }
}

/// Leaves only waits that follow each other: a wait within another one counts as the outer one,
/// unless the outer one's release came first (then the inner one held the thread).
void Analysis::Unnest(Actor& actor) {
    std::vector<Wait> flat;
    flat.reserve(actor.waits.size());
    for (Wait wait : actor.waits) {
        const Release release = wait.Binding();
        const u64 full_begin = wait.begin;
        size_t keep = flat.size();
        while (!flat.empty() && flat.back().end > wait.begin) {
            const Wait& inner = flat.back();
            if (inner.begin >= wait.begin && (release.actor == NoActor || wait.open ||
                                              release.time >= inner.end ||
                                              inner.begin == inner.end)) {
                flat.pop_back();
                keep = flat.size();
                continue;
            }
            wait.begin = inner.end;
            break;
        }
        // What the outer wait had before the inner one.
        while (keep > 0 && flat[keep - 1].begin >= full_begin && flat[keep - 1].end > full_begin) {
            --keep;
        }
        if (keep < flat.size() && flat[keep].begin > full_begin) {
            const u64 from = keep > 0 ? std::max(full_begin, flat[keep - 1].end) : full_begin;
            if (flat[keep].begin > from) {
                flat.insert(flat.begin() + static_cast<std::ptrdiff_t>(keep),
                            Wait{.begin = from,
                                 .end = flat[keep].begin,
                                 .site = wait.site,
                                 .outside = wait.outside});
            }
        }
        if (wait.begin < wait.end || full_begin == wait.end) {
            wait.begin = std::min(wait.begin, wait.end);
            if (flat.empty() || flat.back().end <= wait.begin) {
                flat.push_back(wait);
            }
        }
    }
    actor.waits = std::move(flat);
}

void Analysis::BuildPieces() {
    const u32 work_name = Name("work");
    const u32 gpu_name = Name("submissions");
    const u32 guest_name = Name("running");
    // First without the CPU times, then cut where the threads' samples were taken.
    struct Slot {
        u64 begin;
        u64 end;
        double cpu; ///< Ticks
        double work{};
    };
    std::vector<std::vector<Slot>> slots(recording.threads.size());
    for (size_t index = 0; index < slots.size(); ++index) {
        const auto& cpu = recording.threads[index].cpu;
        for (size_t i = 1; i < cpu.size(); ++i) {
            slots[index].push_back({cpu[i - 1].time, cpu[i].time,
                                    static_cast<double>(cpu[i].cpu_ns - cpu[i - 1].cpu_ns) /
                                        recording.ns_per_tick});
        }
    }
    struct Raw {
        u64 begin;
        u64 end;
        u32 site;
    };
    const auto thread_at = [&](const Actor& actor, u64 time) -> s32 {
        if (actor.thread != NoActor) {
            return actor.thread;
        }
        const auto it = std::ranges::upper_bound(actor.cores, time, {}, &OnCore::begin);
        return it == actor.cores.begin() ? NoActor : static_cast<s32>((it - 1)->thread);
    };
    std::vector<std::vector<Raw>> raw(actors.size());
    for (size_t id = 0; id < actors.size(); ++id) {
        Actor& actor = actors[id];
        const u32 plain = static_cast<s32>(id) == gpu ? gpu_name
                          : actor.thread == NoActor   ? guest_name
                                                      : work_name;
        // Spans that begin first come first, an outer one before those in it.
        std::ranges::sort(actor.spans, [](const Span& a, const Span& b) {
            return a.begin != b.begin ? a.begin < b.begin : a.end > b.end;
        });
        std::vector<Raw> labelled;
        std::vector<Span> stack{{first, last, plain}};
        u64 at = first;
        const auto until = [&](u64 time) {
            while (true) {
                const u64 end = std::min(stack.back().end, time);
                if (end > at) {
                    labelled.push_back({at, end, stack.back().site});
                    at = end;
                }
                if (stack.size() == 1 || stack.back().end > time) {
                    return;
                }
                stack.pop_back();
            }
        };
        for (const Span& span : actor.spans) {
            until(span.begin);
            stack.push_back(span);
        }
        until(last);
        u64 from = first;
        size_t label = 0;
        const auto add = [&](u64 begin, u64 end) {
            while (begin < end && label < labelled.size()) {
                if (labelled[label].end <= begin) {
                    ++label;
                    continue;
                }
                const u64 stop_at = std::min(end, labelled[label].end);
                raw[id].push_back({begin, stop_at, labelled[label].site});
                begin = stop_at;
            }
        };
        for (const Wait& wait : actor.waits) {
            add(from, wait.begin);
            from = std::max(from, wait.end);
        }
        add(from, last);
        for (const Raw& piece : raw[id]) {
            const s32 thread = thread_at(actor, piece.begin);
            if (thread == NoActor || slots[thread].empty()) {
                continue;
            }
            auto& of_thread = slots[thread];
            auto it = std::ranges::upper_bound(of_thread, piece.begin, {}, &Slot::end);
            for (; it != of_thread.end() && it->begin < piece.end; ++it) {
                it->work += static_cast<double>(std::min(it->end, piece.end) -
                                                std::max(it->begin, piece.begin));
            }
        }
    }
    const double least = 30'000.0 / recording.ns_per_tick;
    for (size_t id = 0; id < actors.size(); ++id) {
        Actor& actor = actors[id];
        for (Raw piece : raw[id]) {
            const s32 thread = thread_at(actor, piece.begin);
            const u32 running = Contribute(static_cast<s32>(id), piece.site, Class::Work);
            const u32 off = Contribute(static_cast<s32>(id), piece.site, Class::NotRunning);
            if (thread != NoActor && !slots[thread].empty()) {
                const auto& of_thread = slots[thread];
                auto it = std::ranges::upper_bound(of_thread, piece.begin, {}, &Slot::end);
                for (; it != of_thread.end() && it->begin < piece.end; ++it) {
                    // Polls run too, so what is missing was missing from the work at least.
                    const double missing = it->work - it->cpu;
                    const float part = missing > least && missing > it->work * 0.1
                                           ? static_cast<float>(missing / it->work)
                                           : 0.0f;
                    const u64 end = std::min(it->end, piece.end);
                    if (part == 0.0f || end <= piece.begin) {
                        continue;
                    }
                    if (it->begin > piece.begin) {
                        actor.pieces.push_back({piece.begin, it->begin, running, off, 0.0f});
                    }
                    actor.pieces.push_back(
                        {std::max(piece.begin, it->begin), end, running, off, part});
                    piece.begin = end;
                }
            }
            if (piece.begin < piece.end) {
                actor.pieces.push_back({piece.begin, piece.end, running, off, 0.0f});
            }
        }
    }
}

s32 Analysis::WaitBefore(s32 actor, u64 time) const {
    const auto& list = actors[actor].waits;
    const auto it = std::ranges::lower_bound(list, time, {}, &Wait::begin);
    return static_cast<s32>(it - list.begin()) - 1;
}

s32 Analysis::WaitOver(s32 actor, u64 time) const {
    const auto& list = actors[actor].waits;
    auto it = std::ranges::upper_bound(list, time, {}, &Wait::end);
    // What was received at this very moment came after what was done at it.
    while (it != list.begin() && (it - 1)->begin == time) {
        --it;
    }
    return static_cast<s32>(it - list.begin()) - 1;
}

/// Goes back from `from` to `to`. Every moment between them is in exactly one step.
template <typename OnStep, typename OnHandover>
void Analysis::Walk(s32 actor, u64 from, u64 to, OnStep&& on_step, OnHandover&& on_handover) const {
    u64 at = from;
    size_t idle_hops = 0;
    // The path is on `actor` at `at`. Everything the steps need was named before the walk.
    const auto id_of = [this](s32 of, u32 site, Class kind) {
        const u64 key = (static_cast<u64>(static_cast<u32>(of)) << 35) | (u64{site} << 3) |
                        static_cast<u64>(kind);
        return contributor_ids.at(key);
    };
    while (at > to) {
        const Actor& on = actors[actor];
        const s32 index = WaitBefore(actor, at);
        const Wait* const wait = index != NoWait ? &on.waits[index] : nullptr;
        const u64 worked_from = std::max(wait != nullptr ? std::min(wait->end, at) : first, to);
        if (worked_from < at) {
            idle_hops = 0;
            auto piece = std::ranges::upper_bound(on.pieces, worked_from, {}, &Piece::end);
            for (; piece != on.pieces.end() && piece->begin < at; ++piece) {
                const u64 begin = std::max(piece->begin, worked_from);
                const u64 end = std::min(piece->end, at);
                if (end > begin) {
                    on_step(actor, begin, end, piece->running, piece->off, piece->off_part, index);
                }
            }
            at = worked_from;
            if (at <= to) {
                return;
            }
        }
        if (wait == nullptr) {
            return;
        }
        const u64 begin = std::max(wait->begin, to);
        const Release release = wait->Binding();
        const bool known = release.actor != NoActor && actors[release.actor].logs_waits &&
                           idle_hops <= actors.size();
        if (known && release.time > wait->begin && release.time <= at) {
            const u64 released = std::max(release.time, to);
            if (released < at) {
                const u32 latency = id_of(actor, wait->site, Class::Latency);
                on_step(actor, released, at, latency, latency, 0.0f, index);
                idle_hops = 0;
            } else {
                ++idle_hops;
            }
            on_handover(actor, release.actor);
            at = released;
            actor = release.actor;
            continue;
        }
        // Released before it began: what is left is its own cost. Else nobody logged why.
        const Class kind = wait->own ? Class::Latency
                           : wait->outside || (release.actor != NoActor &&
                                             !actors[release.actor].logs_waits)
                               ? Class::Outside
                           : release.actor != NoActor && release.time <= wait->begin
                               ? Class::Latency
                               : Class::Unexplained;
        if (begin < at) {
            const u32 id = id_of(actor, wait->site, kind);
            on_step(actor, begin, at, id, id, 0.0f, index);
        }
        idle_hops = 0;
        at = begin;
    }
}

std::string Analysis::Around(s32 actor, s32 index) const {
    const auto& list = actors[actor].waits;
    const auto name = [&](s32 i) {
        return i >= 0 && i < static_cast<s32>(list.size()) ? names[list[i].site]
                                                           : std::string{"the edge"};
    };
    return fmt::format("{}: {}, after {}, before {}", actors[actor].name, name(index),
                       name(index - 1), name(index + 1));
}

void Analysis::PrepareReplay() {
    struct Entry {
        u64 end;
        s32 actor;
        s32 wait;
    };
    std::vector<Entry> entries;
    for (size_t id = 0; id < actors.size(); ++id) {
        auto& list = actors[id].waits;
        for (size_t i = 0; i < list.size(); ++i) {
            entries.push_back({list[i].end, static_cast<s32>(id), static_cast<s32>(i)});
        }
    }
    std::ranges::stable_sort(entries, {}, &Entry::end);
    for (Actor& actor : actors) {
        for (Wait& wait : actor.waits) {
            for (size_t r = 0; r < wait.releases.size(); ++r) {
                const Release& release = wait.releases[r];
                if (release.actor != NoActor) {
                    // At its very end the releaser did not act on that wait yet, unless it is the
                    // only thing it can have come from.
                    wait.after[r] = WaitOver(release.actor, release.time);
                }
            }
        }
    }
    // In order of their ends; waits that end at the same moment, releasers first.
    std::vector<std::vector<u8>> state(actors.size());
    for (size_t id = 0; id < actors.size(); ++id) {
        state[id].assign(actors[id].waits.size(), 0);
    }
    const auto id_of = [this](s32 actor, u32 site, Class kind) {
        return Contribute(actor, site, kind);
    };
    std::vector<std::pair<s32, s32>> stack;
    for (const Entry& entry : entries) {
        stack.emplace_back(entry.actor, entry.wait);
        while (!stack.empty()) {
            const auto [id, index] = stack.back();
            u8& visited = state[id][index];
            if (visited == 2) {
                stack.pop_back();
                continue;
            }
            const Wait& wait = actors[id].waits[index];
            bool ready = true;
            if (visited == 0) {
                visited = 1;
                const auto need = [&](s32 actor, s32 before) {
                    if (actor != NoActor && before != NoWait && state[actor][before] == 0) {
                        stack.emplace_back(actor, before);
                        ready = false;
                    }
                };
                need(id, index - 1);
                for (size_t r = 0; r < wait.releases.size(); ++r) {
                    need(wait.releases[r].actor, wait.after[r]);
                }
            }
            if (!ready) {
                continue;
            }
            // The walk needs the others' names as well.
            for (const Class kind : {Class::Latency, Class::Outside, Class::Unexplained}) {
                id_of(id, wait.site, kind);
            }
            ReplayStep step{.actor = id,
                            .wait = index,
                            .known = {},
                            .latency = id_of(id, wait.site, Class::Latency),
                            .outside = id_of(id, wait.site,
                                             wait.outside ? Class::Outside : Class::Unexplained)};
            for (size_t r = 0; r < wait.releases.size(); ++r) {
                const s32 actor = wait.releases[r].actor;
                step.known[r] = actor != NoActor && actors[actor].logs_waits &&
                                wait.releases[r].time <= wait.end &&
                                (wait.after[r] == NoWait || state[actor][wait.after[r]] == 2);
                if (actor != NoActor && !actors[actor].logs_waits) {
                    step.outside = id_of(id, wait.site, Class::Outside);
                }
            }
            replay_order.push_back(step);
            visited = 2;
            stack.pop_back();
        }
    }
}

double Analysis::Replay(const std::vector<bool>& gone) const {
    // Work without what is gone, up to each piece's end.
    std::vector<std::vector<double>> removed(actors.size());
    const auto is_gone = [&gone](u32 id) { return id < gone.size() && gone[id]; };
    for (size_t id = 0; id < actors.size(); ++id) {
        const auto& pieces = actors[id].pieces;
        if (std::ranges::none_of(pieces, [&](const Piece& piece) {
                return is_gone(piece.running) || is_gone(piece.off);
            })) {
            continue;
        }
        double total = 0.0;
        removed[id].reserve(pieces.size());
        for (const Piece& piece : pieces) {
            const double part = (is_gone(piece.running) ? 1.0 - piece.off_part : 0.0) +
                                (is_gone(piece.off) ? piece.off_part : 0.0);
            total += part * static_cast<double>(piece.end - piece.begin);
            removed[id].push_back(total);
        }
    }
    const auto removed_until = [&](s32 actor, u64 time) {
        const auto& totals = removed[actor];
        if (totals.empty()) {
            return 0.0;
        }
        const auto& pieces = actors[actor].pieces;
        const auto it = std::ranges::upper_bound(pieces, time, {}, &Piece::end);
        const auto index = static_cast<size_t>(it - pieces.begin());
        double total = index > 0 ? totals[index - 1] : 0.0;
        if (index < pieces.size() && pieces[index].begin < time) {
            const double whole = totals[index] - total;
            total += whole * static_cast<double>(time - pieces[index].begin) /
                     static_cast<double>(pieces[index].end - pieces[index].begin);
        }
        return total;
    };
    std::vector<std::vector<double>> ends(actors.size());
    for (size_t id = 0; id < actors.size(); ++id) {
        ends[id].resize(actors[id].waits.size());
    }
    // When `actor` gets to what it did at `time`, `after` being its last wait before that.
    const auto when = [&](s32 actor, s32 after, u64 time) {
        const u64 from = after != NoWait ? actors[actor].waits[after].end : first;
        const double base = after != NoWait ? ends[actor][after] : static_cast<double>(first);
        const u64 work = time > from ? time - from : 0;
        return base + static_cast<double>(work) -
               (work != 0 ? removed_until(actor, time) - removed_until(actor, from) : 0.0);
    };
    for (const ReplayStep& step : replay_order) {
        const Wait& wait = actors[step.actor].waits[step.wait];
        const double arrival = when(step.actor, step.wait - 1, wait.begin);
        const Release binding = wait.Binding();
        double end = arrival;
        bool explained = false;
        for (size_t r = 0; r < wait.releases.size(); ++r) {
            if (!step.known[r]) {
                continue;
            }
            const Release& release = wait.releases[r];
            // Only the last release was seen to need this long to end the wait.
            const bool binds = release.time == binding.time && release.time > wait.begin;
            const double latency = binds && !is_gone(step.latency)
                                       ? static_cast<double>(wait.end - release.time)
                                       : 0.0;
            // Released before the thread got here, nothing is left to wait for.
            const double released = when(release.actor, wait.after[r], release.time);
            end = std::max(end, released > arrival ? released + latency : arrival);
            explained |= binds;
        }
        if (!explained) {
            const bool own = wait.own || (binding.actor != NoActor && actors[binding.actor].logs_waits &&
                             binding.time <= wait.begin);
            if (!is_gone(own ? step.latency : step.outside)) {
                end = std::max(end, arrival + static_cast<double>(wait.end - wait.begin));
            }
        }
        ends[step.actor][step.wait] = end;
    }
    const auto at = [&](const Frame& present) {
        return when(present.actor, WaitOver(present.actor, present.time), present.time);
    };
    return at(presents.back()) - at(presents.front());
}

Result Analysis::Run() {
    Result result;
    std::erase_if(presents, [](const Frame& frame) { return frame.actor == NoActor; });
    for (const ThreadLog& log : recording.threads) {
        result.lost += log.lost;
    }
    result.clipped_ms = Ms(first - recording.begin);
    if (presents.size() < 2 || Stopped()) {
        return result;
    }
    PrepareReplay();
    result.frames = presents.size() - 1;
    const auto frames = static_cast<double>(result.frames);
    for (size_t i = 1; i < presents.size(); ++i) {
        result.frame_times.push_back(
            static_cast<float>(Ms(presents[i].time - presents[i - 1].time)));
    }
    result.frame_ms = Ms(presents.back().time - presents.front().time) / frames;

    std::vector<Contributor> named;
    named.reserve(contributors.size());
    for (const ContributorId& id : contributors) {
        named.push_back({actors[id.actor].name, names[id.site], id.kind});
    }
    const u64 begin = presents.front().time;

    // The path through all frames, cut at the presents.
    std::vector<std::vector<float>> path(contributors.size());
    std::vector<double> path_total(contributors.size());
    const auto add = [&](u32 id, u64 from, u64 to, double part) {
        if (part <= 0.0) {
            return;
        }
        path_total[id] += part * Ms(to - from);
        auto frame = std::ranges::upper_bound(presents, from, {}, &Frame::time);
        while (from < to) {
            const u64 until = std::min(to, frame->time);
            auto& per_frame = path[id];
            per_frame.resize(result.frames);
            per_frame[static_cast<size_t>(frame - presents.begin()) - 1] +=
                static_cast<float>(part * Ms(until - from));
            from = until;
            ++frame;
        }
    };
    Walk(
        presents.back().actor, presents.back().time, begin,
        [&](s32 actor, u64 from, u64 to, u32 running, u32 off, float off_part, s32 wait) {
            add(running, from, to, 1.0 - off_part);
            add(off, from, to, off_part);
            result.actor_path_ms[actors[actor].name] += Ms(to - from) / frames;
            if (contributors[running].kind == Class::Unexplained) {
                result.unexplained[Around(actor, wait)] += Ms(to - from) / frames;
            }
        },
        [&](s32 waiter, s32 releaser) {
            result.handovers[fmt::format("{} <- {}", actors[waiter].name,
                                         actors[releaser].name)] += 1.0 / frames;
        });

    // The path back from each present alone: the last stretch before the player sees it.
    std::vector<double> present_total(contributors.size());
    for (size_t i = 1; i < presents.size() && !Stopped(); ++i) {
        Walk(
            presents[i].actor, presents[i].time, presents[i - 1].time,
            [&](s32, u64 from, u64 to, u32 running, u32 off, float off_part, s32) {
                present_total[running] += Ms(to - from) * (1.0 - off_part);
                present_total[off] += Ms(to - from) * off_part;
            },
            [](s32, s32) {});
    }

    // Guest threads can share a name between recordings only by number, so names are unique here.
    std::vector<u32> order(contributors.size());
    std::iota(order.begin(), order.end(), 0U);
    std::ranges::sort(order, std::greater{}, [&](u32 id) { return path_total[id]; });
    std::vector<bool> gone(contributors.size());
    const double unchanged = Replay(gone);
    result.replay_error_ms =
        std::abs(unchanged - static_cast<double>(presents.back().time - begin)) *
        recording.ns_per_tick / 1e6;
    const auto saved = [&] {
        return (unchanged - Replay(gone)) * recording.ns_per_tick / 1e6 / frames;
    };
    for (size_t i = 0; i < order.size(); ++i) {
        const u32 id = order[i];
        if (path_total[id] <= 0.0 && present_total[id] <= 0.0) {
            continue;
        }
        Share& share = result.shares[named[id]];
        share.path_ms = path[id];
        share.present_ms = present_total[id] / frames;
        if (i < Replays && path_total[id] > 0.0 && !Stopped()) {
            gone[id] = true;
            share.saved_ms = saved();
            share.replayed = true;
            gone[id] = false;
        }
    }
    // Another chain as long keeps the frame as it is: how it is without the two of them.
    std::vector<std::pair<double, s32>> workers;
    for (size_t id = 0; id < actors.size(); ++id) {
        double busy = 0.0;
        for (const Piece& piece : actors[id].pieces) {
            busy += actors[id].logs_waits ? static_cast<double>(piece.end - piece.begin) : 0.0;
        }
        workers.emplace_back(busy, static_cast<s32>(id));
    }
    std::ranges::sort(workers, std::greater{});
    workers.resize(std::min<size_t>(workers.size(), 6));
    for (size_t i = 0; i < std::min<size_t>(order.size(), 4) && !Stopped(); ++i) {
        const ContributorId& of = contributors[order[i]];
        const double on_path = path_total[order[i]] / frames;
        if (on_path <= 0.0 || (of.kind != Class::Work && of.kind != Class::NotRunning)) {
            continue;
        }
        Share& share = result.shares[named[order[i]]];
        if (share.saved_ms >= 0.5 * on_path) {
            continue;
        }
        for (const auto& [busy, other] : workers) {
            if (other == of.actor) {
                continue;
            }
            for (size_t id = 0; id < contributors.size(); ++id) {
                gone[id] = id == order[i] || (contributors[id].actor == other &&
                                              (contributors[id].kind == Class::Work ||
                                               contributors[id].kind == Class::NotRunning));
            }
            if (const double both = saved();
                both > share.joint_ms && both > share.saved_ms + 0.25 * on_path) {
                share.joint_ms = both;
                share.joint_with = actors[other].name;
            }
        }
    }
    // Whole actors, and all latency.
    std::vector<std::pair<double, std::string>> busiest;
    for (const auto& [name, ms] : result.actor_path_ms) {
        busiest.emplace_back(ms, name);
    }
    std::ranges::sort(busiest, std::greater{});
    busiest.resize(std::min<size_t>(busiest.size(), 8));
    for (const auto& [ms, name] : busiest) {
        if (Stopped()) {
            return {};
        }
        for (size_t id = 0; id < contributors.size(); ++id) {
            const ContributorId& of = contributors[id];
            gone[id] = named[id].actor == name &&
                       (of.kind == Class::Work || of.kind == Class::NotRunning);
        }
        result.actor_saved_ms[name] = saved();
    }
    for (size_t id = 0; id < contributors.size(); ++id) {
        gone[id] = contributors[id].kind == Class::Latency;
    }
    result.actor_saved_ms[""] = saved();
    for (const Actor& actor : actors) {
        double busy = 0.0;
        for (const Piece& piece : actor.pieces) {
            const u64 from = std::max(piece.begin, begin);
            const u64 to = std::min(piece.end, presents.back().time);
            busy += to > from ? Ms(to - from) : 0.0;
        }
        if (actor.logs_waits) {
            result.actor_busy_ms[actor.name] = busy / frames;
        }
    }

    // Overlap: the game begins a frame when it has presented the one before.
    std::map<u64, u64> began;
    for (const Frame& frame : guest_presents) {
        began.emplace(frame.number, frame.time);
    }
    for (const Frame& frame : presents) {
        const auto same = began.find(frame.number);
        const auto before = began.find(frame.number - 1);
        if (same == began.end() || before == began.end() || same->second > frame.time) {
            continue;
        }
        ++result.overlap_frames;
        result.overlap_ms += Ms(frame.time - same->second);
        result.latency_ms += Ms(frame.time - before->second);
    }
    if (result.overlap_frames != 0) {
        result.overlap_ms /= static_cast<double>(result.overlap_frames);
        result.latency_ms /= static_cast<double>(result.overlap_frames);
    }
    const auto& chunks = signals[static_cast<size_t>(Channel::Chunk)];
    result.chunks = static_cast<double>(std::ranges::count_if(
                        chunks,
                        [&](const Signal& signal) {
                            return signal.time >= begin && signal.time < presents.back().time;
                        })) /
                    frames;
    return Stopped() ? Result{} : result;
}

std::string Escaped(const std::string& text) {
    std::string out;
    for (const char c : text) {
        if (c == '"' || c == '\\') {
            out += '\\';
        }
        out += static_cast<unsigned char>(c) < 0x20 ? ' ' : c;
    }
    return out;
}

std::string Analysis::Trace(size_t max_bytes) {
    if (Stopped()) {
        return {};
    }
    PrepareReplay(); // Names every contributor
    std::string out = "{\"displayTimeUnit\":\"ms\",\"traceEvents\":[\n";
    const auto us = [this](u64 time) {
        return static_cast<double>(time - first) * recording.ns_per_tick / 1e3;
    };
    const auto pid_of = [this](size_t id) { return actors[id].thread != NoActor ? 1 : 2; };
    out += "{\"ph\":\"M\",\"name\":\"process_name\",\"pid\":0,\"args\":{\"name\":\"Critical path\"}}"
           ",\n{\"ph\":\"M\",\"name\":\"process_name\",\"pid\":1,\"args\":{\"name\":\"Host threads\"}}"
           ",\n{\"ph\":\"M\",\"name\":\"process_name\",\"pid\":2,\"args\":{\"name\":\"Guest threads "
           "and host GPU\"}}";
    for (size_t id = 0; id < actors.size(); ++id) {
        if (!actors[id].waits.empty()) {
            out += fmt::format(",\n{{\"ph\":\"M\",\"name\":\"thread_name\",\"pid\":{},\"tid\":{},"
                               "\"args\":{{\"name\":\"{}\"}}}}",
                               pid_of(id), id, Escaped(actors[id].name));
        }
    }
    struct Line {
        u64 time;
        std::string text;
    };
    std::vector<Line> lines;
    const auto span = [&](int pid, size_t tid, const std::string& name, u64 begin, u64 end) {
        lines.push_back({begin, fmt::format("{{\"ph\":\"X\",\"name\":\"{}\",\"pid\":{},\"tid\":{},"
                                            "\"ts\":{:.1f},\"dur\":{:.1f}}}",
                                            Escaped(name), pid, tid, us(begin),
                                            us(end) - us(begin))});
    };
    // The shorter ones are left out where all of them would not fit.
    u64 shortest = 0;
    u64 arrow = 0;
    for (const double us_least : {1.0, 2.0, 5.0, 10.0, 20.0, 50.0}) {
        shortest = static_cast<u64>(us_least * 1000.0 / recording.ns_per_tick);
        arrow = 20 * shortest;
        size_t bytes = 0;
        for (const Actor& actor : actors) {
            for (const Piece& piece : actor.pieces) {
                bytes += piece.end - piece.begin >= shortest ? 100 : 0;
            }
            for (const Wait& wait : actor.waits) {
                bytes += wait.end - wait.begin >= shortest ? 110 : 0;
                bytes += wait.end - wait.begin >= arrow ? 180 : 0;
            }
        }
        if (bytes < max_bytes - max_bytes / 5) {
            break;
        }
    }
    size_t arrows = 0;
    // A quarter of a second at a time until it is full.
    const u64 step = static_cast<u64>(2.5e8 / recording.ns_per_tick);
    for (u64 from = first; from < last && out.size() < max_bytes; from += step) {
        if (Stopped()) {
            return {};
        }
        const u64 to = std::min(from + step, last);
        lines.clear();
        for (size_t id = 0; id < actors.size(); ++id) {
            const Actor& actor = actors[id];
            if (actor.waits.empty()) {
                continue;
            }
            const auto starts_here = [&](u64 time) { return time >= from && time < to; };
            for (const Piece& piece : actor.pieces) {
                if (starts_here(piece.begin) && piece.end - piece.begin >= shortest) {
                    span(pid_of(id), id, names[contributors[piece.running].site], piece.begin,
                         piece.end);
                }
            }
            for (const Wait& wait : actor.waits) {
                if (!starts_here(wait.begin) || wait.end - wait.begin < shortest) {
                    continue;
                }
                span(pid_of(id), id, "... " + names[wait.site], wait.begin, wait.end);
                const Release release = wait.Binding();
                if (release.actor == NoActor || wait.end - wait.begin < arrow ||
                    release.time <= wait.begin || actors[release.actor].waits.empty()) {
                    continue;
                }
                ++arrows;
                const auto flow = [&](const char* ph, size_t tid, u64 time) {
                    lines.push_back(
                        {time, fmt::format("{{\"ph\":\"{}\",\"name\":\"releases\",\"cat\":\"r\","
                                           "\"id\":{},\"pid\":{},\"tid\":{},\"ts\":{:.1f}{}}}",
                                           ph, arrows, pid_of(tid), tid, us(time),
                                           *ph == 'f' ? ",\"bp\":\"e\"" : "")});
                };
                flow("s", static_cast<size_t>(release.actor), release.time);
                flow("f", id, wait.end);
            }
        }
        for (const Frame& frame : presents) {
            if (frame.time >= from && frame.time < to) {
                lines.push_back({frame.time,
                                 fmt::format("{{\"ph\":\"i\",\"s\":\"g\",\"name\":\"present {}\","
                                             "\"pid\":0,\"tid\":0,\"ts\":{:.1f}}}",
                                             frame.number, us(frame.time))});
            }
        }
        if (!presents.empty() && presents.back().actor != NoActor) {
            Walk(
                presents.back().actor, presents.back().time, first,
                [&](s32 actor, u64 begin, u64 end, u32 running, u32, float, s32) {
                    if (begin < from || begin >= to || end - begin < shortest) {
                        return;
                    }
                    static constexpr std::array kinds{"", "", " (latency)", " (outside)",
                                                      " (unexplained)"};
                    const ContributorId& id = contributors[running];
                    span(0, 0,
                         fmt::format("{}: {}{}", actors[actor].name, names[id.site],
                                     kinds[static_cast<size_t>(id.kind)]),
                         begin, end);
                },
                [](s32, s32) {});
        }
        std::ranges::stable_sort(lines, {}, &Line::time);
        for (const Line& line : lines) {
            if (out.size() + line.text.size() + 8 > max_bytes) {
                from = last;
                break;
            }
            out += ",\n";
            out += line.text;
        }
        if (from == last) {
            break;
        }
    }
    out += "\n]}\n";
    return out;
}

double Mean(std::span<const float> values, size_t count) {
    return count == 0 ? 0.0
                      : std::accumulate(values.begin(), values.end(), 0.0) /
                            static_cast<double>(count);
}

} // Anonymous namespace

Result Analyse(const Capture& recording, const std::atomic<bool>* stop) {
    return Analysis{recording, stop}.Run();
}

std::string ChromeTrace(const Capture& recording, size_t max_bytes, const std::atomic<bool>* stop) {
    return Analysis{recording, stop}.Trace(max_bytes);
}

std::vector<const Result*> SameScene(std::span<const Result> results) {
    std::vector<const Result*> best;
    for (const Result& reference : results) {
        std::vector<const Result*> like;
        for (const Result& result : results) {
            if (result.frames != 0 && reference.frames != 0 &&
                std::abs(result.chunks - reference.chunks) <= 0.15 * reference.chunks) {
                like.push_back(&result);
            }
        }
        // The later scene of two measured as long.
        if (like.size() >= best.size()) {
            best = std::move(like);
        }
    }
    return best;
}

std::vector<std::string> Table(std::span<const Result* const> results) {
    std::vector<std::string> lines;
    size_t frames = 0;
    for (const Result* const result : results) {
        frames += result->frames;
    }
    if (frames == 0) {
        lines.push_back("no frames recorded");
        return lines;
    }
    const auto total = static_cast<double>(frames);
    const auto mean = [&](auto&& value) {
        double sum = 0.0;
        for (const Result* const result : results) {
            sum += value(*result) * static_cast<double>(result->frames);
        }
        return sum / total;
    };
    struct Row {
        const Contributor* contributor;
        std::vector<float> per_frame;
        double path{};
        double present{};
        double saved{};
        size_t replayed{};
        double joint{};
        std::string joint_with;
    };
    std::map<Contributor, Row> rows;
    std::vector<float> frame_times;
    for (const Result* const result : results) {
        frame_times.insert(frame_times.end(), result->frame_times.begin(),
                           result->frame_times.end());
        for (const auto& [contributor, share] : result->shares) {
            Row& row = rows[contributor];
            row.contributor = &contributor;
            row.per_frame.insert(row.per_frame.end(), share.path_ms.begin(), share.path_ms.end());
            row.present += share.present_ms * static_cast<double>(result->frames);
            row.saved += share.saved_ms * static_cast<double>(result->frames);
            row.replayed += share.replayed ? result->frames : 0;
            if (!share.joint_with.empty()) {
                row.joint = share.joint_ms;
                row.joint_with = share.joint_with;
            }
        }
    }
    // Frames without it are zeros. `values` is sorted afterwards.
    const auto percentile = [&](std::vector<float>& values, double part) {
        std::ranges::sort(values);
        const size_t zeros = frames - std::min(values.size(), frames);
        const auto at = static_cast<size_t>(part * (total - 1.0));
        return at < zeros ? 0.0f : values[at - zeros];
    };
    const double frame_ms = mean([](const Result& result) { return result.frame_ms; });
    lines.push_back(fmt::format(
        "{} frames in {} recordings: {:.2f} ms a frame ({:.1f} fps), 10% under {:.1f} and 10% over "
        "{:.1f} ms",
        frames, results.size(), frame_ms, 1000.0 / std::max(frame_ms, 0.001),
        percentile(frame_times, 0.1), percentile(frame_times, 0.9)));
    std::vector<Row*> order;
    double accounted = 0.0;
    std::array<double, 5> by_class{};
    for (auto& [contributor, row] : rows) {
        row.path = Mean(row.per_frame, frames);
        accounted += row.path;
        by_class[static_cast<size_t>(contributor.kind)] += row.path;
        order.push_back(&row);
    }
    lines.push_back(fmt::format(
        "the path: {:.2f} ms work, {:.2f} work while not running (lock, driver or preempted), "
        "{:.2f} latency (nobody worked on it), {:.2f} outside (timers, display, threads without a "
        "log), {:.2f} unexplained; {:.2f} ms accounted for",
        by_class[0], by_class[1], by_class[2], by_class[3], by_class[4], accounted));
    if (const double unknown = by_class[3] + by_class[4]; unknown >= 0.05 * accounted) {
        lines.push_back(fmt::format(
            "CAUTION: {:.2f} ms ({:.0f}%) of the path are waits nobody is known to end. They keep "
            "their length in the estimates below, which are too low for whatever ends them",
            unknown, 100.0 * unknown / std::max(accounted, 0.001)));
    }
    std::ranges::stable_sort(order, std::greater{}, [](const Row* row) { return row->path; });
    static constexpr std::array kinds{"work", "not running", "latency", "outside", "UNEXPLAINED"};
    lines.push_back("ms/frame on the path | share | 10%-90% of frames | in the last stretch before "
                    "a present | could save about | what");
    for (size_t i = 0; i < std::min(TableRows, order.size()); ++i) {
        Row& row = *order[i];
        if (row.path <= 0.0) {
            break;
        }
        const float low = percentile(row.per_frame, 0.1);
        const float high = percentile(row.per_frame, 0.9);
        lines.push_back(fmt::format(
            "{:6.2f} | {:3.0f}% | {:5.2f}-{:5.2f} | {:5.2f} | {} | {}: {} [{}]{}", row.path,
            100.0 * row.path / std::max(accounted, 0.001), low, high, row.present / total,
            row.replayed != 0
                ? fmt::format("{:5.2f}", row.saved / static_cast<double>(row.replayed))
                : std::string{"    -"},
            row.contributor->actor, row.contributor->site,
            kinds[static_cast<size_t>(row.contributor->kind)],
            row.joint_with.empty()
                ? std::string{}
                : fmt::format(" ({}'s work takes as long beside it: without both about {:.2f})",
                              row.joint_with, row.joint)));
    }
    // Whole threads.
    const auto merged = [&](auto member) {
        std::map<std::string, double> sums;
        for (const Result* const result : results) {
            for (const auto& [name, ms] : result->*member) {
                sums[name] += ms * static_cast<double>(result->frames) / total;
            }
        }
        std::vector<std::pair<double, std::string>> list;
        for (const auto& [name, ms] : sums) {
            list.emplace_back(ms, name);
        }
        std::ranges::stable_sort(list, std::greater{}, &std::pair<double, std::string>::first);
        return list;
    };
    const auto saved_of = [&](const std::string& name) {
        double sum = 0.0;
        size_t count = 0;
        for (const Result* const result : results) {
            if (const auto it = result->actor_saved_ms.find(name);
                it != result->actor_saved_ms.end()) {
                sum += it->second * static_cast<double>(result->frames);
                count += result->frames;
            }
        }
        return count != 0 ? fmt::format("{:.2f}", sum / static_cast<double>(count))
                          : std::string{"-"};
    };
    std::map<std::string, double> busy;
    for (const auto& [ms, name] : merged(&Result::actor_busy_ms)) {
        busy[name] = ms;
    }
    std::string text = "by thread (ms/frame on the path, busy, could save about if its work were "
                       "free):";
    size_t count = 0;
    for (const auto& [ms, name] : merged(&Result::actor_path_ms)) {
        if (count++ == 10) {
            break;
        }
        text += fmt::format("{} {} {:.2f} {:.2f} {}", count == 1 ? "" : ",", name, ms, busy[name],
                            saved_of(name));
    }
    lines.push_back(text);
    lines.push_back(fmt::format("without any latency: could save about {}", saved_of("")));
    text = "hand-overs on the path a frame (waiter <- who released it):";
    count = 0;
    for (const auto& [times, name] : merged(&Result::handovers)) {
        if (count++ == 10) {
            break;
        }
        text += fmt::format("{} {} {:.1f}", count == 1 ? "" : ",", name, times);
    }
    lines.push_back(text);
    count = 0;
    for (const auto& [ms, where] : merged(&Result::unexplained)) {
        if (count++ == 8) {
            break;
        }
        lines.push_back(fmt::format("unexplained {:.3f} ms/frame: {}", ms, where));
    }
    size_t overlapping = 0;
    double overlap = 0.0;
    double latency = 0.0;
    u64 lost = 0;
    for (const Result* const result : results) {
        overlapping += result->overlap_frames;
        overlap += result->overlap_ms * static_cast<double>(result->overlap_frames);
        latency += result->latency_ms * static_cast<double>(result->overlap_frames);
        lost += result->lost;
    }
    if (overlapping != 0) {
        overlap /= static_cast<double>(overlapping);
        latency /= static_cast<double>(overlapping);
        lines.push_back(fmt::format(
            "overlap: the game begins a frame {:.2f} ms before the one before it is presented "
            "({:.0f}% of a frame), {:.2f} ms from beginning a frame to its present",
            overlap, 100.0 * overlap / std::max(frame_ms, 0.001), latency));
    } else {
        lines.push_back("overlap: the game's presents and the host's could not be matched");
    }
    lines.push_back(fmt::format(
        "checks: {} events lost, {:.1f} ms cut for them; replay off by {:.3f} ms", lost,
        std::accumulate(results.begin(), results.end(), 0.0,
                        [](double sum, const Result* result) { return sum + result->clipped_ms; }),
        std::accumulate(results.begin(), results.end(), 0.0, [](double most, const Result* result) {
            return std::max(most, result->replay_error_ms);
        })));
    return lines;
}

} // namespace Common::CriticalPath
