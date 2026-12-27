// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/logging.h"

// EDEN_NX2_RELEASE_TIMES=1: where a semaphore release that waits for the host GPU spends its time,
// every 10 s (with EDEN_NX2_TIMED_TEST only during its steady stretch).
//
//   record to submit    the release was recorded; the driver accepted the submission it waits for
//   submit to GPU done  that submission's last timestamp: queueing behind earlier work and its own
//   GPU done to word    the fencing thread woke, read the reports and ran the operations before it
//   word to waiter      only releases a suspended channel waited for: until its acquire passed
//
// GPU done is a timestamp at the bottom of the pipe at the end of the submission, moved to the CPU's
// clock by the smallest gap seen in a second between it and the fencing thread noticing: the part
// after it is too short by the fastest wake of that second (10 to 30 us is usual), never too long
// by more than the clocks drift apart in a second. Front drains and guest threads that poll the
// word are not in the last part.
//
// A second line splits the resumes over 1 ms by what the front did from the word to the resume. Two
// channels that wait at once count the same time twice.
namespace VideoCommon::ReleaseTimes {

[[nodiscard]] inline bool Enabled() {
    static const bool on = [] {
        const char* const value = std::getenv("EDEN_NX2_RELEASE_TIMES");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}

[[nodiscard]] inline s64 Now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

/// What the front does while a channel whose word landed waits. Commands is what is left.
enum class Doing : u8 { OwnValve, Valve, Acquire, Drain, Lists, Idle, Commands, Count };
inline constexpr size_t NumDoing = static_cast<size_t>(Doing::Count);
inline constexpr std::array<const char*, NumDoing> DoingNames{
    "in the channel's own valve drain", "in another channel's valve drain",
    "in another drain for an acquire",  "in other drains",
    "waiting for list writers",         "idle",
    "running commands",
};

/// The front's last waits, written and read by the front alone.
class FrontLog {
public:
    struct Wait {
        s64 begin{};
        s64 end{};
        const void* channel{}; ///< That a drain was for, if known
        Doing doing{};
    };

    static FrontLog& Get() {
        static thread_local FrontLog log;
        return log;
    }

    void Add(const Wait& wait) {
        waits[count++ % waits.size()] = wait;
    }

    /// What the thread did from `begin` to `now`, in ns, while `owner` was ready.
    [[nodiscard]] std::array<s64, NumDoing> Since(s64 begin, s64 now, const void* owner) const {
        std::array<s64, NumDoing> result{};
        s64 rest = now - begin;
        for (size_t back = 0; back < std::min(count, waits.size()); ++back) {
            const Wait& wait = waits[(count - 1 - back) % waits.size()];
            if (wait.end <= begin) {
                break;
            }
            const s64 time = std::min(wait.end, now) - std::max(wait.begin, begin);
            const bool own = wait.doing == Doing::Valve && wait.channel == owner;
            result[static_cast<size_t>(own ? Doing::OwnValve : wait.doing)] += time;
            rest -= time;
        }
        result[static_cast<size_t>(Doing::Commands)] = rest;
        return result;
    }

    /// Of the drain that Puller makes next (Valve or Acquire), else Drain.
    Doing drain{Doing::Drain};
    const void* channel{};

private:
    std::array<Wait, 512> waits{};
    size_t count{};
};

/// A wait of the front, noted when it ends.
class DoingScope {
public:
    explicit DoingScope(Doing doing_) : doing{doing_}, begin{Enabled() ? Now() : 0} {}
    ~DoingScope() {
        if (begin != 0) {
            FrontLog& log = FrontLog::Get();
            log.Add({begin, Now(), log.channel, doing == Doing::Drain ? log.drain : doing});
        }
    }
    DoingScope(const DoingScope&) = delete;
    DoingScope& operator=(const DoingScope&) = delete;

private:
    Doing doing;
    s64 begin;
};

/// Names the drains inside it.
class DrainFor {
public:
    DrainFor(Doing doing, const void* channel) {
        if (Enabled()) {
            FrontLog& log = FrontLog::Get();
            log.drain = doing;
            log.channel = channel;
        }
    }
    ~DrainFor() {
        if (Enabled()) {
            FrontLog& log = FrontLog::Get();
            log.drain = Doing::Drain;
            log.channel = nullptr;
        }
    }
    DrainFor(const DrainFor&) = delete;
    DrainFor& operator=(const DrainFor&) = delete;
};

/// Of the resumes that took over 1 ms: ns by what the front did, and how many it did mostly that.
struct LongResumes {
    u64 count{};
    std::array<u64, NumDoing> mostly{};
    std::array<s64, NumDoing> ns{};

    void Add(const std::array<s64, NumDoing>& did) {
        ++count;
        ++mostly[static_cast<size_t>(std::ranges::max_element(did) - did.begin())];
        for (size_t index = 0; index < NumDoing; ++index) {
            ns[index] += did[index];
        }
    }

    [[nodiscard]] std::string Describe(u64 frames) const {
        const double per_frame = 1.0 / static_cast<double>(std::max<u64>(frames, 1));
        std::string text = fmt::format("{:.2f} a frame took over 1 ms; the front meanwhile "
                                       "(count a frame mostly so, ms a frame)",
                                       static_cast<double>(count) * per_frame);
        for (size_t index = 0; index < NumDoing; ++index) {
            text += fmt::format("{} {} {:.2f} {:.2f}", index == 0 ? ":" : ",", DoingNames[index],
                                static_cast<double>(mostly[index]) * per_frame,
                                static_cast<double>(ns[index]) / 1e6 * per_frame);
        }
        return text;
    }
};

struct Sample {
    s64 recorded{};
    s64 submitted{};
    s64 gpu{};  ///< The host GPU's clock, 0 without a timestamp
    s64 seen{}; ///< The fencing thread knew that the GPU was done
    s64 landed{};
};

/// The parts of a window's samples, in ns.
struct Parts {
    std::array<std::vector<s64>, 3> parts;
    size_t untimed{};
};

/// `samples` in the order they landed. One `offset` a second of them.
[[nodiscard]] inline Parts Split(const std::vector<Sample>& samples) {
    Parts result;
    constexpr s64 second = 1'000'000'000;
    for (size_t begin = 0; begin < samples.size();) {
        size_t end = begin;
        std::optional<s64> offset;
        for (; end < samples.size() && samples[end].landed - samples[begin].landed < second;
             ++end) {
            if (samples[end].gpu != 0) {
                const s64 gap = samples[end].seen - samples[end].gpu;
                offset = offset ? std::min(*offset, gap) : gap;
            }
        }
        for (; begin < end; ++begin) {
            const Sample& sample = samples[begin];
            if (sample.gpu == 0 || sample.submitted == 0) {
                ++result.untimed;
                continue;
            }
            const s64 done = sample.gpu + *offset;
            result.parts[0].push_back(sample.submitted - sample.recorded);
            result.parts[1].push_back(done - sample.submitted);
            result.parts[2].push_back(sample.landed - done);
        }
    }
    return result;
}

[[nodiscard]] inline std::string Describe(const char* name, std::vector<s64> values, u64 frames) {
    if (values.empty()) {
        return fmt::format("{}: none", name);
    }
    s64 total = 0;
    for (const s64 value : values) {
        total += value;
    }
    const auto at = [&](size_t index) {
        std::ranges::nth_element(values, values.begin() + static_cast<ptrdiff_t>(index));
        return static_cast<double>(values[index]) / 1e3;
    };
    const double median = at(values.size() / 2);
    const double p90 = at(values.size() * 9 / 10);
    return fmt::format("{}: median {:.0f} us, p90 {:.0f}, {:.2f} ms a frame", name, median, p90,
                       static_cast<double>(total) / 1e6 /
                           static_cast<double>(std::max<u64>(frames, 1)));
}

class Recorder {
public:
    static Recorder& Get() {
        static Recorder recorder;
        return recorder;
    }

    /// EDEN_NX2_TIMED_TEST: only while it measures.
    void SetMeasuring(bool on) {
        std::scoped_lock lock{mutex};
        measuring = on;
        Clear();
    }

    /// The driver accepted the submission that signals `tick`.
    void NoteSubmitted(u64 tick) {
        Stamp& stamp = stamps[tick % stamps.size()];
        stamp.tick.store(0, std::memory_order_release);
        stamp.ns.store(Now(), std::memory_order_release);
        stamp.tick.store(tick, std::memory_order_release);
    }

    [[nodiscard]] s64 SubmittedAt(u64 tick) const {
        const Stamp& stamp = stamps[tick % stamps.size()];
        const s64 ns = stamp.ns.load(std::memory_order_acquire);
        return stamp.tick.load(std::memory_order_acquire) == tick ? ns : 0;
    }

    void NoteLanded(const Sample& sample) {
        std::scoped_lock lock{mutex};
        if (measuring) {
            samples.push_back(sample);
        }
    }

    /// The front: `owner`, whose word landed at `landed`, goes on.
    void NoteResumed(s64 landed, const void* owner) {
        const s64 now = Now();
        const s64 waited = now - landed;
        std::array<s64, NumDoing> did{};
        if (waited > 1'000'000) {
            did = FrontLog::Get().Since(landed, now, owner);
        }
        std::scoped_lock lock{mutex};
        if (measuring) {
            resumed.push_back(waited);
            if (waited > 1'000'000) {
                long_resumes.Add(did);
            }
        }
    }

    void NoteFrame() {
        std::vector<Sample> done;
        std::vector<s64> waits;
        LongResumes longer;
        u64 count;
        const s64 now = Now();
        {
            std::scoped_lock lock{mutex};
            if (!measuring) {
                return;
            }
            ++frames;
            if (now - since < 10'000'000'000) {
                return;
            }
            done.swap(samples);
            waits.swap(resumed);
            longer = long_resumes;
            count = frames;
            Clear();
        }
        Parts parts = Split(done);
        LOG_INFO(HW_GPU,
                 "Release times | {:.1f} releases a frame waited for the host GPU ({} untimed) in "
                 "{} frames | {} | {} | {} | {:.1f} a frame resumed a channel, {}",
                 static_cast<double>(done.size()) / static_cast<double>(count), parts.untimed,
                 count, Describe("record to submit", std::move(parts.parts[0]), count),
                 Describe("submit to GPU done", std::move(parts.parts[1]), count),
                 Describe("GPU done to word", std::move(parts.parts[2]), count),
                 static_cast<double>(waits.size()) / static_cast<double>(count),
                 Describe("word to waiter", std::move(waits), count));
        LOG_INFO(HW_GPU, "Release times | of the resumed channels {}", longer.Describe(count));
    }

private:
    struct Stamp {
        std::atomic<u64> tick{};
        std::atomic<s64> ns{};
    };

    void Clear() {
        samples.clear();
        resumed.clear();
        long_resumes = {};
        frames = 0;
        since = Now();
    }

    std::array<Stamp, 1024> stamps{};
    std::mutex mutex;
    std::vector<Sample> samples;
    std::vector<s64> resumed;
    LongResumes long_resumes;
    u64 frames{};
    s64 since{Now()};
    bool measuring{true};
};

} // namespace VideoCommon::ReleaseTimes
