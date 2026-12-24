// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "common/logging.h"
#include "video_core/nx2_back_idle_trace.h"
#include "video_core/nx2_release_trace.h"

namespace VideoCommon::ReleaseTrace {

Tracker::Tick& Tracker::At(u64 tick) {
    Tick& slot = ticks[tick % ticks.size()];
    if (slot.tick != tick) {
        slot = {.tick = tick};
    }
    return slot;
}

void Tracker::Fence(u64 tick) {
    last_fence = tick;
    for (auto& [id, pending] : reported) {
        if (std::exchange(pending, false)) {
            channel_ticks[id] = tick;
        }
    }
}

void Tracker::Release(u64 address, u64 now) {
    // One still open lands first; its time goes uncounted.
    open[address] = {.made = now, .channel = channel, .need = last_fence, .own = 0};
}

void Tracker::ReleaseFenced(u64 address) {
    const auto it = open.find(address);
    if (it == open.end()) {
        return; // It landed at once.
    }
    it->second.need = last_fence;
    const auto own = channel_ticks.find(it->second.channel);
    it->second.own = own != channel_ticks.end() ? own->second : 0;
}

void Tracker::Submitted(u64 tick, u64 now) {
    At(tick).submitted = now;
}

void Tracker::Done(u64 tick, u64 now) {
    // Several may end at once. After a gap (a new session) only the newest are of interest.
    const u64 first = tick > last_done && tick - last_done < ticks.size() ? last_done + 1 : tick;
    for (u64 done = first; done <= tick; ++done) {
        if (Tick& slot = At(done); slot.done == 0) {
            slot.done = now;
        }
    }
    last_done = tick;
}

void Tracker::Landed(u64 address, u64 now) {
    const auto it = open.find(address);
    if (it == open.end()) {
        return;
    }
    const Open release = it->second;
    open.erase(it);
    if (words.size() >= 256 && !words.contains(address)) {
        return;
    }
    const auto since = [now](u64 begin) { return now > begin ? now - begin : 0; };
    Totals& word = words[address];
    ++word.count;
    word.ns += since(release.made);
    if (release.need == 0) {
        return;
    }
    if (const Tick& need = ticks[release.need % ticks.size()];
        need.tick == release.need && need.submitted > release.made) {
        word.unsubmitted_ns += std::min(need.submitted, now) - release.made;
    }
    if (release.need <= release.own) {
        return;
    }
    u64 own_done = release.made;
    if (const Tick& own = ticks[release.own % ticks.size()];
        release.own != 0 && own.tick == release.own) {
        own_done = std::max(own_done, own.done != 0 ? own.done : now);
    }
    if (const u64 others = since(own_done); others != 0) {
        ++word.others_count;
        word.others_ns += others;
    }
}

namespace {
std::mutex tracker_mutex;
Tracker tracker;

template <typename Func>
void WithTracker(Func&& func) {
    if (BackIdleTrace::Enabled()) {
        std::scoped_lock lock{tracker_mutex};
        func(tracker);
    }
}
} // Anonymous namespace

void BindChannel(s32 id) {
    WithTracker([id](Tracker& trace) { trace.BindChannel(id); });
}

void NoteReport() {
    WithTracker([](Tracker& trace) { trace.Report(); });
}

void NoteFence(u64 tick) {
    WithTracker([tick](Tracker& trace) { trace.Fence(tick); });
}

void NoteRelease(u64 address) {
    WithTracker([address](Tracker& trace) { trace.Release(address, BackIdleTrace::Now()); });
}

void NoteReleaseFenced(u64 address) {
    WithTracker([address](Tracker& trace) { trace.ReleaseFenced(address); });
}

void NoteSubmitted(u64 tick) {
    WithTracker([tick](Tracker& trace) { trace.Submitted(tick, BackIdleTrace::Now()); });
}

void NoteDone(u64 tick) {
    WithTracker([tick](Tracker& trace) { trace.Done(tick, BackIdleTrace::Now()); });
}

void NoteLanded(u64 address) {
    WithTracker([address](Tracker& trace) { trace.Landed(address, BackIdleTrace::Now()); });
}

void Log(u64 frames) {
    std::vector<std::pair<u64, Totals>> top;
    {
        std::scoped_lock lock{tracker_mutex};
        top.assign(tracker.Words().begin(), tracker.Words().end());
        tracker.Clear();
    }
    std::ranges::sort(top, std::greater{}, [](const auto& word) { return word.second.ns; });
    top.resize(std::min<size_t>(top.size(), 10));
    const auto per_frame = [frames](u64 ns) {
        return frames == 0 ? 0.0 : static_cast<double>(ns) / 1e6 / static_cast<double>(frames);
    };
    std::string text;
    for (const auto& [address, word] : top) {
        text += fmt::format("{} {:#x} {} {:.3f} {:.3f} {} {:.3f}", text.empty() ? "" : ",", address,
                            word.count, per_frame(word.ns), per_frame(word.unsubmitted_ns),
                            word.others_count, per_frame(word.others_ns));
    }
    LOG_INFO(HW_GPU,
             "Fenced releases in 10 s by device address (count, ms/frame from fence to landing, of "
             "it ms/frame before the driver had the last work waited for, count and ms/frame "
             "waiting only for other channels' work):{}",
             text.empty() ? " none" : text);
}

} // namespace VideoCommon::ReleaseTrace
