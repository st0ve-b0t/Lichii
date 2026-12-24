// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#include <random>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/critical_path.h"
#include "common/critical_path_analysis.h"
#include "common/critical_path_ring.h"

using namespace Common::CriticalPath;

namespace {

constexpr u64 Us = 1000; // Times are nanoseconds: one tick each

ThreadLog Host(const char* name, Role role) {
    ThreadLog log;
    log.name = name;
    log.role = role;
    return log;
}

void Waited(ThreadLog& log, Site site, u64 begin, u64 end, u64 value = 0) {
    log.events.push_back({end, value, static_cast<u32>(end - begin), Event::Kind::Wait,
                          static_cast<u8>(site), 0});
}
void Worked(ThreadLog& log, Site site, u64 begin, u64 end, u64 value = 0) {
    log.events.push_back({end, value, static_cast<u32>(end - begin), Event::Kind::Work,
                          static_cast<u8>(site), 0});
}
void Signalled(ThreadLog& log, Channel channel, u64 time, u64 value = 0) {
    log.events.push_back({time, value, 0, Event::Kind::Signal, static_cast<u8>(channel), 0});
}
void Marked(ThreadLog& log, Mark mark, u64 time, u64 number) {
    log.events.push_back({time, number, 0, Event::Kind::Mark, static_cast<u8>(mark), 0});
}
void Switched(ThreadLog& log, u64 time, u32 from, u32 to) {
    log.events.push_back({time, (u64{from} << 32) | to, 0, Event::Kind::Switch, 0, 0});
}
void GuestWaited(ThreadLog& log, u64 time, u32 thread, u16 svc) {
    log.events.push_back({time, thread, 0, Event::Kind::GuestWait, 0, svc});
}

double PathMs(const Result& result, const char* actor, const char* site, Class kind) {
    const auto it = result.shares.find({actor, site, kind});
    return it == result.shares.end()
               ? 0.0
               : std::accumulate(it->second.path_ms.begin(), it->second.path_ms.end(), 0.0) /
                     static_cast<double>(result.frames);
}
double SavedMs(const Result& result, const char* actor, const char* site, Class kind) {
    const auto it = result.shares.find({actor, site, kind});
    return it == result.shares.end() ? 0.0 : it->second.saved_ms;
}
double WholePath(const Result& result) {
    double total = 0.0;
    for (const auto& [contributor, share] : result.shares) {
        total += std::accumulate(share.path_ms.begin(), share.path_ms.end(), 0.0);
    }
    return total / static_cast<double>(result.frames);
}
bool Near(double value, double expected, double by = 0.01) {
    return std::abs(value - expected) <= by;
}

/// The front works while the back sleeps, then the other way round, and each frame is presented
/// aside.
Capture OneAfterTheOther(size_t frames) {
    Capture capture;
    capture.begin = 1;
    ThreadLog front = Host("GPU", Role::Front);
    ThreadLog back = Host("GPUBack", Role::Back);
    ThreadLog present = Host("VulkanPresent", Role::Present);
    u64 at = 1000 * Us;
    u64 back_free = 1;
    u64 present_free = 1;
    for (size_t i = 0; i < frames; ++i) {
        // The front works 3 ms, the back sleeps until 0.1 ms later and works 2 ms, the front sees
        // it at once. The present thread takes 0.2 ms to wake and works 0.5 ms aside.
        const u64 published = at + 3000 * Us;
        Signalled(front, Channel::WakeBack, published);
        Waited(back, Site::BackQueue, back_free, published + 100 * Us);
        const u64 done = published + 2100 * Us;
        Signalled(back, Channel::PresentQueue, done - 1, i + 1);
        Waited(front, Site::FrontDrain, published + 1, done);
        Waited(present, Site::PresentQueue, present_free, done + 200 * Us, i + 1);
        Marked(present, Mark::Presented, done + 700 * Us, i + 1);
        back_free = done;
        present_free = done + 700 * Us;
        at = done;
    }
    capture.end = at + 1000 * Us;
    capture.threads = {front, back, present};
    return capture;
}

} // Anonymous namespace

TEST_CASE("CriticalPath: threads that run one after the other", "[common][critical_path]") {
    const Result result = Analyse(OneAfterTheOther(21));
    REQUIRE(result.frames == 20);
    REQUIRE(Near(result.frame_ms, 5.1));
    REQUIRE(Near(result.replay_error_ms, 0.0, 1e-6));
    REQUIRE(Near(WholePath(result), 5.1));
    // The present's own 0.7 ms are there once, at the end, not in every frame.
    REQUIRE(Near(PathMs(result, "VulkanPresent", "work", Class::Work), 0.5 / 20));
    REQUIRE(Near(PathMs(result, "GPU", "work", Class::Work), 3.0, 0.2));
    REQUIRE(Near(PathMs(result, "GPUBack", "work", Class::Work), 2.0, 0.2));
    REQUIRE(Near(PathMs(result, "GPUBack", "no entries from the front", Class::Latency), 0.1));
    REQUIRE(Near(SavedMs(result, "GPU", "work", Class::Work), 3.0, 0.2));
    REQUIRE(Near(SavedMs(result, "GPUBack", "no entries from the front", Class::Latency), 0.1));
    REQUIRE(result.unexplained.empty());
    // From each present alone its own stretch counts every time.
    const auto& share = result.shares.at({"VulkanPresent", "work", Class::Work});
    REQUIRE(Near(share.present_ms, 0.5));
}

TEST_CASE("CriticalPath: overlapping frames show only the slowest stage",
          "[common][critical_path]") {
    // A pipeline: the front needs 2 ms a frame, the worker 5, both run all the time.
    Capture capture;
    capture.begin = 1;
    ThreadLog front = Host("GPU", Role::Front);
    ThreadLog worker = Host("VulkanWorker", Role::Worker);
    constexpr size_t Frames = 30;
    Waited(front, Site::FrontQueue, 1, 2);
    u64 handed = 0;
    u64 free_at = 1;
    std::vector<u64> pushed;
    for (size_t i = 0; i < Frames; ++i) {
        handed = 2000 * Us * (i + 1);
        Signalled(front, Channel::Chunk, handed, i + 1);
        Marked(front, Mark::GuestPresent, handed, i + 1);
        pushed.push_back(handed);
    }
    for (size_t i = 0; i < Frames; ++i) {
        const u64 start = std::max(free_at, pushed[i]);
        Waited(worker, Site::WorkerQueue, free_at, start, i + 1);
        free_at = start + 5000 * Us;
        Marked(worker, Mark::Presented, free_at, i + 1);
    }
    capture.end = free_at + 1;
    capture.threads = {front, worker};
    const Result result = Analyse(capture);
    REQUIRE(Near(result.frame_ms, 5.0));
    REQUIRE(Near(PathMs(result, "VulkanWorker", "work", Class::Work), 5.0));
    REQUIRE(PathMs(result, "GPU", "work", Class::Work) == 0.0);
    // Without the worker's work the front's 2 ms are next.
    const double saved = SavedMs(result, "VulkanWorker", "work", Class::Work);
    INFO("saved " << saved);
    REQUIRE(Near(saved, 3.0));
    REQUIRE(result.overlap_frames > 0);
    REQUIRE(result.overlap_ms > 5.0);
}

TEST_CASE("CriticalPath: the last of two releases counts", "[common][critical_path]") {
    // A guest thread woken at 6 ms gets its core only at 8, when the other thread leaves it.
    for (const bool core_busy : {true, false}) {
        Capture capture;
        capture.begin = 1;
        ThreadLog core = Host("CPUCore_0", Role::Other);
        ThreadLog fencing = Host("GPUFencingThread", Role::Fencing);
        const u64 base = 1000 * Us;
        Switched(core, base, 0, 7);
        Marked(core, Mark::Presented, base + 10, 1);
        GuestWaited(core, base + 1000 * Us, 7, 0x18);
        const u64 runs = base + 8000 * Us;
        if (core_busy) {
            Switched(core, base + 1000 * Us + 1, 7, 9);
            GuestWaited(core, runs - 1, 9, 0x34);
            Switched(core, runs, 9, 7);
        } else {
            Switched(core, base + 1000 * Us + 1, 7, 0);
            Switched(core, runs, 0, 7);
        }
        Waited(fencing, Site::FenceQueue, 2, 3);
        Signalled(fencing, Channel::KernelWake, base + 6000 * Us, 7);
        Marked(core, Mark::Presented, base + 9000 * Us, 2);
        capture.end = base + 9500 * Us;
        capture.threads = {core, fencing};
        capture.guests = {{7, {"game", true}}, {9, {"job", true}}};
        const Result result = Analyse(capture);
        REQUIRE(result.frames == 1);
        REQUIRE(Near(WholePath(result), 9.0));
        REQUIRE(Near(PathMs(result, "t9 job", "running", Class::Work), core_busy ? 7.0 : 0.0));
        REQUIRE(Near(PathMs(result, "GPUFencingThread", "work", Class::Work),
                     core_busy ? 0.0 : 6.0));
        REQUIRE(Near(PathMs(result, "t7 game", "wait for sync objects", Class::Latency),
                     core_busy ? 0.0 : 2.0));
        if (core_busy) {
            // Without the job the wake is next, 2 ms earlier.
            REQUIRE(Near(SavedMs(result, "t9 job", "running", Class::Work), 2.0));
        }
    }
}

TEST_CASE("CriticalPath: a semaphore released once the host GPU is done",
          "[common][critical_path]") {
    // The front waits for a word that the fencing thread writes after the host GPU passed the
    // tick the worker submitted.
    Capture capture;
    capture.begin = 1;
    ThreadLog front = Host("GPU", Role::Front);
    ThreadLog worker = Host("VulkanWorker", Role::Worker);
    ThreadLog fencing = Host("GPUFencingThread", Role::Fencing);
    ThreadLog watch = Host("GpuWatch", Role::GpuWatch);
    u64 at = 100 * Us;
    u64 worker_free = 1;
    u64 fence_free = 1;
    for (u64 i = 1; i <= 12; ++i) {
        const u64 pushed = at + 1000 * Us;           // The front records 1 ms
        const u64 submitted = pushed + 550 * Us;     // The worker: 50 us to wake, 500 to submit
        const u64 done = submitted + 3000 * Us;      // The host GPU: 3 ms
        const u64 seen = done + 70 * Us;             // The fencing thread wakes 70 us late
        const u64 written = seen + 30 * Us;          // ...and takes 30 us to the word
        const u64 resumed = written + 20 * Us;       // The front polls: 20 us
        Signalled(front, Channel::Chunk, pushed, i);
        Waited(worker, Site::WorkerQueue, worker_free, pushed + 50 * Us, i);
        Worked(worker, Site::QueueSubmit, pushed + 50 * Us, submitted, i);
        Signalled(watch, Channel::GpuTick, done, i);
        Waited(fencing, Site::GpuTick, fence_free, seen, i);
        Signalled(fencing, Channel::Semaphore, written, 0x2113ad1030);
        Waited(front, Site::FrontPendingRelease, pushed + 10, resumed, 0x2113ad1030);
        Marked(front, Mark::Presented, resumed + 1, i);
        worker_free = submitted;
        fence_free = written;
        at = resumed;
    }
    capture.end = at + 10 * Us;
    capture.threads = {front, worker, fencing, watch};
    const Result result = Analyse(capture);
    REQUIRE(Near(result.frame_ms, 4.67));
    REQUIRE(Near(PathMs(result, "host GPU", "submissions", Class::Work), 3.0));
    REQUIRE(Near(PathMs(result, "VulkanWorker", "vkQueueSubmit", Class::Work), 0.5));
    REQUIRE(Near(PathMs(result, "VulkanWorker", "no chunks", Class::Latency), 0.05));
    REQUIRE(Near(PathMs(result, "GPUFencingThread", "wait for the host GPU", Class::Latency),
                 0.07));
    REQUIRE(Near(PathMs(result, "GPUFencingThread", "work", Class::Work), 0.03));
    REQUIRE(Near(PathMs(result, "GPU", "suspended channels, until a GPU release", Class::Latency),
                 0.02));
    REQUIRE(Near(PathMs(result, "GPU", "work", Class::Work), 1.0));
    REQUIRE(Near(SavedMs(result, "host GPU", "submissions", Class::Work), 3.0));
    REQUIRE(result.unexplained.empty());
}

TEST_CASE("CriticalPath: what nobody released is unexplained", "[common][critical_path]") {
    Capture capture = OneAfterTheOther(6);
    // Without the back's log the front's waits have no releaser.
    std::erase_if(capture.threads, [](const ThreadLog& log) { return log.role == Role::Back; });
    Signalled(capture.threads.back(), Channel::PresentQueue, 0, 0);
    ThreadLog& front = capture.threads.front();
    for (u64 i = 1; i <= 6; ++i) {
        Marked(front, Mark::Presented, 1000 * Us + 5100 * Us * i + 1, i);
    }
    std::ranges::stable_sort(front.events, {}, &Event::time);
    std::erase_if(capture.threads, [](const ThreadLog& log) { return log.role == Role::Present; });
    const Result result = Analyse(capture);
    REQUIRE(result.frames == 5);
    REQUIRE(Near(WholePath(result), 5.1));
    REQUIRE(Near(PathMs(result, "GPU", "wait for the back", Class::Unexplained), 2.1));
    REQUIRE(result.unexplained.size() >= 1);
    const Result* const pointer = &result;
    const auto lines = Table({&pointer, 1});
    REQUIRE(std::ranges::any_of(lines, [](const std::string& line) {
        return line.starts_with("unexplained") && line.find("GPU: wait for the back, after") !=
                                                      std::string::npos;
    }));
}

TEST_CASE("CriticalPath: lost events are cut off", "[common][critical_path]") {
    Capture capture = OneAfterTheOther(40);
    // The back's ring kept only its second half.
    ThreadLog& back = capture.threads[1];
    const u64 middle = back.events[back.events.size() / 2].time;
    std::erase_if(back.events, [&](const Event& event) { return event.time < middle; });
    back.valid_from = middle;
    back.lost = 40;
    const Result result = Analyse(capture);
    REQUIRE(result.frames >= 18);
    REQUIRE(result.frames < 25);
    REQUIRE(result.lost == 40);
    REQUIRE(result.clipped_ms > 50.0);
    REQUIRE(result.unexplained.empty());
    REQUIRE(Near(result.frame_ms, 5.1));
    REQUIRE(Near(WholePath(result), 5.1));
}

TEST_CASE("CriticalPath: a wait within a wait", "[common][critical_path]") {
    // The front's suspended channels wait 5 ms for a guest command; meanwhile it drained the back.
    Capture capture;
    capture.begin = 1;
    ThreadLog front = Host("GPU", Role::Front);
    ThreadLog back = Host("GPUBack", Role::Back);
    ThreadLog guest = Host("sender", Role::Other);
    Waited(back, Site::BackQueue, 1, 2);
    Waited(guest, Site::Pacing, 1, 3);
    Marked(front, Mark::Presented, 100 * Us, 1);
    Waited(front, Site::FrontDrain, 2000 * Us, 3000 * Us);
    Signalled(guest, Channel::Command, 5900 * Us, 1);
    Waited(front, Site::FrontPendingCommand, 1000 * Us, 6000 * Us, 1);
    Marked(front, Mark::Presented, 7000 * Us, 2);
    capture.end = 8000 * Us;
    capture.threads = {front, back, guest};
    const Result result = Analyse(capture);
    REQUIRE(Near(PathMs(result, "GPU", "work", Class::Work), 1.0));
    REQUIRE(Near(PathMs(result, "sender", "work", Class::Work), 5.8));
    REQUIRE(PathMs(result, "GPUBack", "work", Class::Work) == 0.0);
    REQUIRE(Near(WholePath(result), 6.9));
}

TEST_CASE("CriticalPath: work the thread did not run for", "[common][critical_path]") {
    Capture capture = OneAfterTheOther(21);
    // The front got the CPU for only half of the time it was at work.
    ThreadLog& front = capture.threads[0];
    for (u64 at = 0; at < capture.end; at += 100 * Us) {
        front.cpu.push_back({at, at / 2});
    }
    const Result result = Analyse(capture);
    REQUIRE(Near(PathMs(result, "GPU", "work", Class::NotRunning), 1.5, 0.2));
    REQUIRE(Near(PathMs(result, "GPU", "work", Class::Work), 1.5, 0.2));
    REQUIRE(Near(WholePath(result), 5.1));
}

namespace {

/// A random pipeline whose every dependency is known: stage s of item i begins once stage s - 1 of
/// it and its own item i - 1 are done, and stage 0 once the last stage finished item i - Ahead.
struct Pipeline {
    static constexpr size_t Stages = 3;
    static constexpr size_t Items = 120;
    static constexpr size_t Ahead = 2;
    std::vector<std::array<u64, Stages>> work;
    std::array<u64, Stages> latency;

    /// Ends of the work by item and stage, and when it began.
    struct Times {
        std::vector<std::array<u64, Stages>> begin;
        std::vector<std::array<u64, Stages>> end;
    };
    [[nodiscard]] Times Run(const std::array<bool, Stages>& free = {}) const {
        Times times;
        times.begin.resize(Items);
        times.end.resize(Items);
        for (size_t i = 0; i < Items; ++i) {
            for (size_t s = 0; s < Stages; ++s) {
                const u64 mine = i > 0 ? times.end[i - 1][s] : 1000;
                u64 released = 0;
                if (s > 0) {
                    released = times.end[i][s - 1];
                } else if (i >= Ahead) {
                    released = times.end[i - Ahead][Stages - 1];
                }
                times.begin[i][s] = released > mine ? released + latency[s] : mine;
                times.end[i][s] = times.begin[i][s] + (free[s] ? 0 : work[i][s]);
            }
        }
        return times;
    }
};

} // Anonymous namespace

TEST_CASE("CriticalPath: replays of random schedules match the real ones",
          "[common][critical_path]") {
    std::mt19937 random{7};
    static constexpr std::array sites{Site::FrontPendingCommand, Site::WorkerQueue,
                                      Site::PresentQueue};
    static constexpr std::array releases{Channel::Chunk, Channel::PresentQueue, Channel::Command};
    static constexpr std::array names{"front", "worker", "present"};
    for (int round = 0; round < 50; ++round) {
        Pipeline pipeline;
        for (size_t i = 0; i < Pipeline::Items; ++i) {
            auto& item = pipeline.work.emplace_back();
            for (u64& work : item) {
                work = 100 * Us + random() % (1000 * Us);
            }
        }
        for (u64& latency : pipeline.latency) {
            latency = random() % (50 * Us);
        }
        const auto times = pipeline.Run();
        Capture capture;
        capture.begin = 1000;
        capture.end = times.end.back().back() + 1;
        for (size_t s = 0; s < Pipeline::Stages; ++s) {
            ThreadLog& log = capture.threads.emplace_back(Host(names[s], Role::Other));
            for (size_t i = 0; i < Pipeline::Items; ++i) {
                const u64 mine = i > 0 ? times.end[i - 1][s] : 1000;
                // Item numbers from 1; the first ones of stage 0 wait for nothing.
                const u64 value = s == 0 ? i + 1 - Pipeline::Ahead : i + 1;
                if (s != 0 || i >= Pipeline::Ahead) {
                    Waited(log, sites[s], mine, times.begin[i][s], value);
                }
                Signalled(log, releases[s], times.end[i][s], i + 1);
                if (s == Pipeline::Stages - 1) {
                    Marked(log, Mark::Presented, times.end[i][s], i + 1);
                }
            }
        }
        const Result result = Analyse(capture);
        REQUIRE(result.frames == Pipeline::Items - 1);
        REQUIRE(result.unexplained.empty());
        REQUIRE(Near(result.replay_error_ms, 0.0, 1e-6));
        REQUIRE(Near(WholePath(result), result.frame_ms, 1e-3));
        for (size_t s = 0; s < Pipeline::Stages; ++s) {
            std::array<bool, Pipeline::Stages> free{};
            free[s] = true;
            const auto without = pipeline.Run(free);
            const double expected =
                (static_cast<double>(times.end.back().back() - times.end.front().back()) -
                 static_cast<double>(without.end.back().back() - without.end.front().back())) /
                1e6 / static_cast<double>(result.frames);
            const double saved = result.actor_saved_ms.contains(names[s])
                                     ? result.actor_saved_ms.at(names[s])
                                     : expected;
            // A wait that only the changed schedule has costs a wake-up the recording never saw:
            // the replay is an upper bound, by at most a wake-up of each stage a frame.
            INFO("round " << round << " " << names[s] << " saved " << saved << " expected "
                          << expected << " of " << result.frame_ms);
            REQUIRE(saved >= expected - 1e-6);
            REQUIRE(saved <= expected + 0.15);
        }
    }
}

TEST_CASE("CriticalPath: the trace stays within its size", "[common][critical_path]") {
    const Capture capture = OneAfterTheOther(200);
    const std::string whole = ChromeTrace(capture, 10'000'000);
    REQUIRE(whole.starts_with("{"));
    REQUIRE(whole.ends_with("]}\n"));
    REQUIRE(whole.find("GPUBack") != std::string::npos);
    const std::string part = ChromeTrace(capture, 20'000);
    REQUIRE(part.size() <= 20'100);
    REQUIRE(part.ends_with("]}\n"));
}

TEST_CASE("CriticalPath: recordings of another scene are left out", "[common][critical_path]") {
    std::vector<Result> results(4);
    for (Result& result : results) {
        result.frames = 10;
        result.chunks = 200.0;
    }
    results[1].chunks = 40.0;
    results[3].chunks = 205.0;
    const auto same = SameScene(results);
    REQUIRE(same.size() == 3);
    REQUIRE(std::ranges::none_of(same, [](const Result* r) { return r->chunks < 100.0; }));
}

TEST_CASE("CriticalPath: a ring read while its thread writes", "[common][critical_path]") {
    EventRing ring;
    std::atomic<bool> stop{};
    std::atomic<u64> written{};
    ring.Mark();
    std::thread writer{[&] {
        for (u64 i = 1; !stop.load(std::memory_order_relaxed); ++i) {
            ring.Push({i, ~i, static_cast<u32>(i * 3), Event::Kind::Wait, static_cast<u8>(i),
                       static_cast<u16>(i * 5)});
            written.store(i, std::memory_order_relaxed);
        }
    }};
    while (written.load(std::memory_order_relaxed) < EventRing::Capacity / 2) {
        std::this_thread::yield();
    }
    bool good = true;
    u64 newest = 0;
    size_t wrapped = 0;
    for (int round = 0; round < 30 || wrapped == 0; ++round) {
        ThreadLog log;
        ring.Read(1, ~u64{0}, log);
        for (size_t i = 0; i < log.events.size(); ++i) {
            const Event& event = log.events[i];
            good &= event.value == ~event.time && event.duration == static_cast<u32>(event.time * 3);
            good &= event.id == static_cast<u8>(event.time);
            good &= event.detail == static_cast<u16>(event.time * 5);
            good &= i == 0 || event.time == log.events[i - 1].time + 1;
        }
        if (log.valid_from != 0) {
            ++wrapped;
            good &= log.lost != 0;
        }
        good &= log.events.empty() || log.events.back().time >= newest;
        newest = log.events.empty() ? newest : log.events.back().time;
    }
    stop.store(true, std::memory_order_relaxed);
    writer.join();
    REQUIRE(good);
}
