// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <string>
#include <unordered_set>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"
#include "common/logging.h"

// EDEN_NX2_TIMELINE=1: what each GPU thread waited for and what ended the wait, in order, for three
// frames every 300 presents. Test branch only.
namespace VideoCommon::Nx2Timeline {

enum class Event : u32 {
    Present,      ///< The game presents (a: present count)
    AcquireBegin, ///< The front drains or suspends for an acquire (a: device address, b: value)
    AcquireEnd,   ///< That acquire is met (a: device address, b: value)
    WaitBegin,    ///< The front waits for its back (a: DrainSite, b: position)
    WaitEnd,      ///< (a: DrainSite)
    Sent,         ///< The front sent a release (a: device address, b: value)
    Landed,       ///< A release reached memory (a: device address, b: value)
    Submit,       ///< A host submission was handed to the Vulkan worker (b: tick)
    Syncpoint,    ///< A guest syncpoint moved (a: id, b: value)
    Count,
};

inline constexpr std::array<const char*, static_cast<size_t>(Event::Count)> names{
    "PRESENT", "acq", "met", "wait", "done", "sent", "land", "submit", "syncpt",
};

struct Entry {
    std::atomic<u64> time{};
    std::atomic<u64> a{};
    std::atomic<u64> b{};
    std::atomic<u32> event{};
};

inline constexpr size_t Size = size_t{1} << 17;
inline constexpr u64 Period = 300;
inline constexpr u64 Frames = 3;

inline bool Enabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("EDEN_NX2_TIMELINE");
        return value != nullptr && value[0] == '1';
    }();
    return enabled;
}

struct State {
    std::array<Entry, Size> ring{};
    std::atomic<u64> head{};
    std::atomic<bool> recording{};
    u64 first{}; ///< Present thread only
};

inline State& Get() {
    static State state;
    return state;
}

inline u64 Now() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
}

inline void Add(Event event, u64 a = 0, u64 b = 0) {
    if (!Enabled() || !Get().recording.load(std::memory_order_relaxed)) {
        return;
    }
    State& state = Get();
    Entry& entry = state.ring[state.head.fetch_add(1, std::memory_order_relaxed) % Size];
    entry.a.store(a, std::memory_order_relaxed);
    entry.b.store(b, std::memory_order_relaxed);
    entry.event.store(static_cast<u32>(event), std::memory_order_relaxed);
    entry.time.store(Now(), std::memory_order_release);
}

inline void Dump(u64 begin, u64 end) {
    State& state = Get();
    if (end - begin > Size) {
        LOG_INFO(HW_GPU, "Timeline: {} events, too many", end - begin);
        return;
    }
    // Releases into words no acquire waited for say nothing here.
    std::unordered_set<u64> waited;
    for (u64 i = begin; i < end; ++i) {
        const Entry& entry = state.ring[i % Size];
        if (entry.event.load(std::memory_order_relaxed) == static_cast<u32>(Event::AcquireBegin)) {
            waited.insert(entry.a.load(std::memory_order_relaxed));
        }
    }
    const u64 origin = state.ring[begin % Size].time.load(std::memory_order_acquire);
    std::string line;
    for (u64 i = begin; i < end; ++i) {
        const Entry& entry = state.ring[i % Size];
        const u64 time = entry.time.load(std::memory_order_acquire);
        const auto event = static_cast<Event>(entry.event.load(std::memory_order_relaxed));
        const u64 a = entry.a.load(std::memory_order_relaxed);
        if ((event == Event::Sent || event == Event::Landed) && !waited.contains(a)) {
            continue;
        }
        const double us = (static_cast<double>(time) - static_cast<double>(origin)) / 1000.0;
        line += fmt::format(" {:.0f}:{}:{:x}:{:x}", us, names[static_cast<size_t>(event)], a,
                            entry.b.load(std::memory_order_relaxed));
        if (line.size() > 1800) {
            LOG_INFO(HW_GPU, "Timeline:{}", line);
            line.clear();
        }
    }
    LOG_INFO(HW_GPU, "Timeline:{} END", line);
}

/// The present thread, at each present.
inline void OnPresent(u64 present) {
    if (!Enabled()) {
        return;
    }
    State& state = Get();
    const u64 phase = present % Period;
    if (phase == 0) {
        state.first = state.head.load(std::memory_order_relaxed);
        state.recording.store(true, std::memory_order_relaxed);
    }
    Add(Event::Present, present);
    if (phase == Frames && state.recording.exchange(false, std::memory_order_relaxed)) {
        Dump(state.first, state.head.load(std::memory_order_relaxed));
    }
}

} // namespace VideoCommon::Nx2Timeline
