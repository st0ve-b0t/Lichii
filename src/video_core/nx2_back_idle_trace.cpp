// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <map>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "common/logging.h"
#include "core/core.h"
#include "video_core/gpu_split.h"
#include "video_core/nx2_back_idle_trace.h"
#include "video_core/nx2_profile.h"
#include "video_core/nx2_release_trace.h"

namespace VideoCommon::BackIdleTrace {

namespace {

constexpr size_t RingSize = 4096;
std::array<std::atomic<u64>, RingSize> ring{};
std::atomic<u64> head{}; ///< State changes written
FrontState front_state = FrontState::Parse;

constexpr u64 TimeOf(u64 change) {
    return change >> 3;
}

/// The last events of a kind, for the thread that reads them after a wait.
template <typename T>
class History {
public:
    void Push(const T& value) {
        std::scoped_lock lk{mutex};
        items[count++ % items.size()] = value;
    }
    /// Oldest first.
    void Copy(std::vector<T>& out) const {
        std::scoped_lock lk{mutex};
        out.clear();
        for (size_t i = count > items.size() ? count - items.size() : 0; i < count; ++i) {
            out.push_back(items[i % items.size()]);
        }
    }

private:
    mutable std::mutex mutex;
    std::array<T, 256> items{};
    size_t count{};
};

History<ProgressEvent> progress_events;
History<u64> guest_events;
History<u64> gpu_changes;
std::mutex gpu_mutex;
u64 gpu_sent{};
u64 gpu_done{};
bool gpu_busy{};

void UpdateGpuBusy() {
    if (const bool busy = gpu_sent > gpu_done; busy != gpu_busy) {
        gpu_busy = busy;
        gpu_changes.Push((Now() << 1) | (busy ? 1 : 0));
    }
}

/// Waits of the back at least this long are told apart by what ended them.
constexpr u64 LongWaitNs = 200'000;

struct WaitTotals {
    u64 count{};
    u64 ns{};
    u64 gpu_ns{};      ///< Of ns: the host GPU had work
    u64 guest_count{}; ///< Of count: a guest thread got a read-back or presented meanwhile
    u64 guest_ns{};    ///< ...and the time from the last such event to the end
};

struct LongWaits {
    std::array<WaitTotals, static_cast<size_t>(Progress::Count)> totals{};
    std::map<std::pair<u64, Progress>, WaitTotals> words;
    // The parts of a wait that only the front's own work (a fence kick) interrupted.
    u64 open_ns{};
    u64 open_gpu_ns{};
    u64 open_begin{};
    u64 kicks{};
    std::vector<ProgressEvent> progress;
    std::vector<u64> events;

    void Note(u64 begin, u64 end) {
        if (open_ns == 0 && end - begin < LongWaitNs) {
            return;
        }
        gpu_changes.Copy(events);
        open_begin = open_ns == 0 ? begin : open_begin;
        open_ns += end - begin;
        open_gpu_ns += BusyNs(events, begin, end);
        progress_events.Copy(progress);
        const auto ended = EndOf(progress, open_begin, end);
        if (!ended) {
            ++kicks;
            return;
        }
        WaitTotals wait{.count = 1, .ns = open_ns, .gpu_ns = open_gpu_ns};
        guest_events.Copy(events);
        const auto after = std::upper_bound(events.begin(), events.end(), end);
        if (after != events.begin() && *(after - 1) >= open_begin) {
            wait.guest_count = 1;
            wait.guest_ns = std::min(end - *(after - 1), wait.ns);
        }
        const auto add = [&wait](WaitTotals& total) {
            total.count += wait.count;
            total.ns += wait.ns;
            total.gpu_ns += wait.gpu_ns;
            total.guest_count += wait.guest_count;
            total.guest_ns += wait.guest_ns;
        };
        add(totals[static_cast<size_t>(ended->kind)]);
        if (ended->address != 0 && (words.size() < 256 || words.contains({ended->address, ended->kind}))) {
            add(words[{ended->address, ended->kind}]);
        }
        open_ns = 0;
        open_gpu_ns = 0;
    }

    void Log(u64 frames) {
        static constexpr std::array<const char*, static_cast<size_t>(Progress::Count)> names{
            "guest submission", "other guest command", "semaphore word in memory",
            "GPU release", "release sent, not landed", "list copy"};
        const auto per_frame = [frames](u64 ns) {
            return frames == 0 ? 0.0
                               : static_cast<double>(ns) / 1e6 / static_cast<double>(frames);
        };
        const auto text = [&per_frame](const WaitTotals& wait) {
            return fmt::format("{} {:.3f} {:.3f} {} {:.3f}", wait.count, per_frame(wait.ns),
                               per_frame(wait.gpu_ns), wait.guest_count, per_frame(wait.guest_ns));
        };
        std::string ends;
        for (size_t i = 0; i < names.size(); ++i) {
            ends += fmt::format("{} {} {}", i == 0 ? "" : ",", names[i], text(totals[i]));
        }
        std::vector<std::pair<std::pair<u64, Progress>, WaitTotals>> top{words.begin(),
                                                                         words.end()};
        std::ranges::sort(top, std::greater{}, [](const auto& word) { return word.second.ns; });
        top.resize(std::min<size_t>(top.size(), 6));
        std::string longest;
        for (const auto& [word, wait] : top) {
            longest += fmt::format("{} {:#x} ({}) {}", longest.empty() ? "" : ",", word.first,
                                   names[static_cast<size_t>(word.second)], text(wait));
        }
        LOG_INFO(HW_GPU,
                 "Back waits over 0.2 ms in 10 s by what ended them (count, ms/frame, of it "
                 "ms/frame with work on the host GPU, count with a guest read-back or present "
                 "meanwhile, ms/frame after the last of those):{}; {} parts ended by the front's "
                 "own fence kicks; longest words:{}",
                 ends, kicks, longest.empty() ? " none" : longest);
        totals = {};
        words.clear();
        kicks = 0;
    }
};

} // Anonymous namespace

std::optional<ProgressEvent> EndOf(std::span<const ProgressEvent> events, u64 begin, u64 end) {
    for (auto it = events.rbegin(); it != events.rend() && it->ns >= begin; ++it) {
        if (it->ns <= end) {
            return *it;
        }
    }
    return std::nullopt;
}

u64 BusyNs(std::span<const u64> changes, u64 begin, u64 end) {
    bool busy = !changes.empty() && (changes.front() & 1) == 0;
    u64 from = begin;
    u64 total = 0;
    for (const u64 change : changes) {
        const u64 at = std::clamp(change >> 1, from, std::max(from, end));
        total += busy ? at - from : 0;
        from = at;
        busy = (change & 1) != 0;
    }
    return total + (busy && end > from ? end - from : 0);
}

void NoteProgress(Progress kind, u64 address) {
    if (Enabled()) {
        progress_events.Push({Now(), address, kind});
    }
}

void NoteGpuWork(u64 tick) {
    if (Enabled()) {
        std::scoped_lock lk{gpu_mutex};
        // A lower tick is a new session's.
        gpu_done = tick < gpu_sent ? 0 : gpu_done;
        gpu_sent = tick;
        UpdateGpuBusy();
    }
}

void NoteGpuDone(u64 tick) {
    ReleaseTrace::NoteDone(tick);
    if (Enabled()) {
        std::scoped_lock lk{gpu_mutex};
        gpu_done = std::max(gpu_done, std::min(tick, gpu_sent));
        UpdateGpuBusy();
    }
}

void NoteGuestEvent() {
    if (Enabled()) {
        guest_events.Push(Now());
    }
}

void SplitIdle(std::span<const u64> changes, u64 begin, u64 end, StateNs& out) {
    FrontState state = FrontState::Unknown;
    u64 from = begin;
    for (const u64 change : changes) {
        const u64 at = TimeOf(change);
        if (at >= end) {
            break;
        }
        if (at > from) {
            out[static_cast<size_t>(state)] += at - from;
            from = at;
        }
        state = static_cast<FrontState>(change & 7);
    }
    if (end > from) {
        out[static_cast<size_t>(state)] += end - from;
    }
}

u64 Now() {
    return Nx2Profile::Now();
}

FrontState SwapFrontState(FrontState state) {
    if (!GpuSplit::OnGpuThread()) {
        return FrontState::Count;
    }
    const FrontState previous = front_state;
    if (state != previous) {
        front_state = state;
        const u64 index = head.load(std::memory_order_relaxed);
        ring[index % RingSize].store(Pack(Now(), state), std::memory_order_relaxed);
        head.store(index + 1, std::memory_order_release);
    }
    return previous;
}

void NoteBackIdle(u64 begin, u64 end) {
    static std::array<u64, RingSize> changes;
    static StateNs idle_ns{};
    static std::array<u64, 4> periods{};
    static u64 window_start{};
    static u64 window_presents{};
    static LongWaits long_waits;
    const u64 presents = Core::g_nx2_present_count.load(std::memory_order_relaxed);
    // A new window on the first period, and when a new session restarted the present count.
    if (window_start == 0 || presents < window_presents) {
        window_start = begin;
        window_presents = presents;
        idle_ns = {};
        periods = {};
        long_waits = {};
    }
    // Newest first, back to the change in effect at `begin`, into the end of `changes`.
    const u64 last = head.load(std::memory_order_acquire);
    size_t count = 0;
    for (u64 index = last; index > 0 && count < RingSize; --index) {
        const u64 change = ring[(index - 1) % RingSize].load(std::memory_order_acquire);
        changes[RingSize - 1 - count++] = change;
        if (TimeOf(change) <= begin) {
            break;
        }
    }
    // The front may have written over the oldest ones meanwhile.
    const u64 now_head = head.load(std::memory_order_acquire);
    if (now_head >= RingSize) {
        const u64 oldest = now_head - RingSize + 1;
        count = static_cast<size_t>(std::min<u64>(count, last > oldest ? last - oldest : 0));
    }
    SplitIdle(std::span{changes}.last(count), begin, end, idle_ns);
    long_waits.Note(begin, end);
    const u64 length = end - begin;
    ++periods[length < 100'000 ? 0 : length < 500'000 ? 1 : length < 2'000'000 ? 2 : 3];
    if (end - window_start < 10'000'000'000ULL) {
        return;
    }
    const double seconds = static_cast<double>(end - window_start) / 1e9;
    const u64 frames = presents - window_presents;
    const auto ms = [](u64 ns) { return static_cast<double>(ns) / 1e6; };
    const auto per_frame = [&](u64 ns) {
        return frames == 0 ? 0.0 : ms(ns) / static_cast<double>(frames);
    };
    static constexpr std::array<const char*, static_cast<size_t>(FrontState::Count)> names{
        "parse", "drain", "list writers", "semaphore", "list copy", "queue empty", "unknown"};
    u64 total = 0;
    std::string states;
    for (size_t i = 0; i < names.size(); ++i) {
        total += idle_ns[i];
        states += fmt::format("{} {} {:.2f} {:.3f}", i == 0 ? "" : ",", names[i],
                              ms(idle_ns[i]) / seconds, per_frame(idle_ns[i]));
    }
    LOG_INFO(HW_GPU,
             "Back idle in 10 s: {:.2f} ms/s, {:.3f} ms/frame over {} frames; by front state "
             "(ms/s, ms/frame):{}; idle periods: {} under 0.1 ms, {} 0.1-0.5 ms, {} 0.5-2 ms, {} "
             "over 2 ms",
             ms(total) / seconds, per_frame(total), frames, states, periods[0], periods[1],
             periods[2], periods[3]);
    long_waits.Log(frames);
    ReleaseTrace::Log(frames);
    idle_ns = {};
    periods = {};
    window_start = end;
    window_presents = presents;
}

} // namespace VideoCommon::BackIdleTrace
