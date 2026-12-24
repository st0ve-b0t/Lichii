// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <chrono>

#include "common/common_types.h"
#include "video_core/gpu_split.h"
#include "video_core/live_switch.h"

// EDEN_NX2_DELAY_<place>=1: makes one part of a frame slower by a known amount and nothing else, to
// see how much of it the frame time follows. Frames are made by threads waiting for each other, so
// a slower part only costs what it adds to the longest chain. As long as the threads take their
// work in the same order, the frame time is a convex function of each part's time: a part that
// costs s ms a frame for each ms added saves at most s ms for each ms taken away, and nothing at
// all where the frame does not change. Skips and reorders nothing, so the picture stays the same.
// Meant for EDEN_NX2_AB_CYCLE, whose "Times a frame" line has the microseconds really added.
namespace VideoCommon::DelayProbe {

enum class Place : u32 {
    Back,     ///< GPUBack, at every draw
    Render,   ///< GPURender, at every draw it records
    Front,    ///< The split's front, at every 32nd 3D macro
    Drains,   ///< The front, after each wait for the back other than for command lists
    Lists,    ///< The front, after each wait for what the back writes into command lists
    Releases, ///< The fencing thread, after each wait for the host GPU: semaphores it releases
    Reads,    ///< A guest thread, after each wait for a read-back
    Gpu,      ///< The host GPU, at the end of each submission (Vulkan::GpuDelay)
    Count,
};

inline constexpr size_t NumPlaces = static_cast<size_t>(Place::Count);

/// Nanoseconds each time. Ocarina of Time's Kokiri Forest has 2,240 draws, 34,000 macros and 42
/// submissions a frame: about 2 ms a frame for the back, GPURender, the front and the host GPU.
inline constexpr std::array<u32, NumPlaces> DelayNs{
    900, 900, 1'900, 200'000, 500'000, 200'000, 300'000, 48'000,
};
inline constexpr u32 MacrosPerDelay = 32;

inline constexpr std::array<const char*, NumPlaces> SwitchNames{
    "EDEN_NX2_DELAY_BACK",   "EDEN_NX2_DELAY_RENDER", "EDEN_NX2_DELAY_FRONT",
    "EDEN_NX2_DELAY_DRAINS", "EDEN_NX2_DELAY_LISTS",  "EDEN_NX2_DELAY_RELEASES",
    "EDEN_NX2_DELAY_READS",  "EDEN_NX2_DELAY_GPU",
};

template <Place place>
[[nodiscard]] inline LiveSwitch& Switch() {
    static LiveSwitch value{SwitchNames[static_cast<size_t>(place)]};
    return value;
}

/// What was added so far, by place.
inline std::array<std::atomic<u64>, NumPlaces> g_added_ns{};

inline void Add(Place place, u64 ns) noexcept {
    g_added_ns[static_cast<size_t>(place)].fetch_add(ns, std::memory_order_relaxed);
}

template <Place place>
[[nodiscard]] inline u64 AddedUs() {
    return g_added_ns[static_cast<size_t>(place)].load(std::memory_order_relaxed) / 1000;
}

/// Keeps the thread busy, as its own work would.
inline void Spin(Place place) noexcept {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    const auto end = start + std::chrono::nanoseconds{DelayNs[static_cast<size_t>(place)]};
    auto now = start;
    while (now < end) {
        now = Clock::now();
    }
    Add(place, static_cast<u64>(
                   std::chrono::duration_cast<std::chrono::nanoseconds>(now - start).count()));
}

template <Place place>
inline void At() {
    if (Switch<place>().On()) {
        Spin(place);
    }
}

/// The split's front, at every 3D macro.
inline void AtFrontMacro() {
    if (!Switch<Place::Front>().On()) {
        return;
    }
    static thread_local u32 macros = 0;
    if (++macros % MacrosPerDelay == 0) {
        Spin(Place::Front);
    }
}

/// The front's waits by place. Place::Count: a full ring, whose wait is no dependency.
[[nodiscard]] constexpr Place PlaceOf(DrainSite site) noexcept {
    switch (site) {
    case DrainSite::RingFull:
        return Place::Count;
    case DrainSite::ListWriters:
    case DrainSite::ListCopies:
    case DrainSite::ListSync:
    case DrainSite::ListFlush:
    case DrainSite::SafeRead:
        return Place::Lists;
    default:
        return Place::Drains;
    }
}

/// The split's front, when a wait for the back is over.
inline void AfterFrontWait(DrainSite site) {
    switch (PlaceOf(site)) {
    case Place::Drains:
        At<Place::Drains>();
        break;
    case Place::Lists:
        At<Place::Lists>();
        break;
    default:
        break;
    }
}

} // namespace VideoCommon::DelayProbe
