// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <chrono>

#include "common/common_types.h"
#include "video_core/live_switch.h"

namespace VideoCommon {

/// EDEN_NX2_FRONT_WAKE_DUE=1: the back and GPURender wake a sleeping front only once what it waits
/// for is (nearly) reached. Off, every packet GPURender plays wakes it: it looks, and sleeps again.
[[nodiscard]] inline LiveSwitch& FrontWakeDueSwitch() {
    static LiveSwitch value{"EDEN_NX2_FRONT_WAKE_DUE"};
    return value;
}
/// Wake-ups left out while the switch is on. Counted by the back and GPURender.
inline std::atomic<u64> g_front_wakes_spared{};

/// EDEN_NX2_FRONT_WAKE_ONCE=1, with EDEN_NX2_FRONT_WAKE_DUE: a front woken ahead of its target stays
/// awake for the last steps instead of sleeping again after each, which had the back and GPURender
/// wake it once a step (a system call each).
[[nodiscard]] inline LiveSwitch& FrontWakeOnceSwitch() {
    static LiveSwitch value{"EDEN_NX2_FRONT_WAKE_ONCE"};
    return value;
}
/// Sleeps of the front that ended without one (EDEN_NX2_FRONT_WAKE_ONCE).
inline std::atomic<u64> g_front_sleeps_spared{};

/// EDEN_NX2_VALVE_YIELD=1: the drain a waiting acquire makes once per 1 ms only to keep things
/// moving (Puller::CanResumeAcquire) ends early once a release reached any waiting channel, and the
/// front runs that channel. The back still submits where the drain would have made it.
[[nodiscard]] inline LiveSwitch& ValveYieldSwitch() {
    static LiveSwitch value{"EDEN_NX2_VALVE_YIELD"};
    return value;
}
inline std::atomic<u64> g_valve_yields{};
/// How many drains of one acquire may end early in a row: the next one is whole, for what only
/// that lands (reads of the caches, held fences, the report of waits over 2 s).
inline constexpr u32 MaxValveYields = 3;

/// Where the split's front sleeps until the ring reaches a position. One thread sleeps, any wakes.
///
/// Sleep stores what it waits for and that it waits, then looks at the progress. A waker stores
/// progress, then looks whether the front waits and for what. All seq_cst, so either the sleeper
/// sees the progress or the waker sees the sleeper, with this sleep's target or a later one's.
class FrontSleep {
public:
    /// How far before its target the front is woken, in ring words: from then on every step wakes
    /// it, as with the switch off, so that a core in a deep sleep state is up when it matters.
    static constexpr u64 Lead = 128;
    /// How long it stays awake there at most: Lead is about 10 packets of a few microseconds, but
    /// one of them can wait for the host GPU.
    static constexpr std::chrono::microseconds AwakeTime{50};

    struct For {
        u64 target;
        bool idle;      ///< ...and until the back is quiet
        bool on_engine; ///< the back's position rather than GPURender's
    };

    /// `over(For)`: whether the wait is over.
    template <typename Over>
    void Sleep(For wait, Over&& over) {
        target.store(Pack(wait), std::memory_order_seq_cst);
        waiting.store(true, std::memory_order_seq_cst);
        const u32 seen = wake.load(std::memory_order_seq_cst);
        if (!over(wait)) {
            wake.wait(seen, std::memory_order_seq_cst);
        }
        waiting.store(false, std::memory_order_relaxed);
    }

    /// Sleep for a front that may be near its target already, `is_near(For)`: it looks for a while
    /// before it sleeps. It isn't waiting meanwhile, so no one wakes it.
    template <typename Over, typename Near, typename Pause>
    void SleepUnlessNear(For wait, Over&& over, Near&& is_near, Pause&& pause) {
        if (FrontWakeOnceSwitch().On() && FrontWakeDueSwitch().On() && is_near(wait)) {
            const auto end = std::chrono::steady_clock::now() + AwakeTime;
            do {
                for (u32 i = 0; i < 32; ++i) {
                    if (over(wait)) {
                        g_front_sleeps_spared.fetch_add(1, std::memory_order_relaxed);
                        return;
                    }
                    pause();
                }
            } while (std::chrono::steady_clock::now() < end);
        }
        Sleep(wait, over);
    }

    /// After storing progress. `due(For)`: whether a front that waits for it should look again. It
    /// must be true for all progress that ends the wait. Returns whether it woke the front.
    template <typename Due>
    bool Notify(Due&& due) {
        if (!waiting.load(std::memory_order_seq_cst)) {
            return false;
        }
        if (FrontWakeDueSwitch().On() && !due(Unpack(target.load(std::memory_order_seq_cst)))) {
            g_front_wakes_spared.fetch_add(1, std::memory_order_relaxed);
            return false;
        }
        wake.fetch_add(1, std::memory_order_seq_cst);
        wake.notify_one();
        return true;
    }

    /// Sleep that a release to a waiting channel ends as well (InterruptSleeper): `over` must look
    /// at Nx2SemaphoreWaiters::AnyReady.
    template <typename Over>
    void SleepInterruptibly(For wait, Over&& over) {
        interruptible.store(this, std::memory_order_seq_cst);
        Sleep(wait, over);
        interruptible.store(nullptr, std::memory_order_relaxed);
    }

    /// Any thread, after a release made a waiting channel ready (seq_cst). Either `over` saw that,
    /// or this sees the sleeper and changes the word it sleeps on.
    static void InterruptSleeper() {
        if (FrontSleep* const sleeper = interruptible.load(std::memory_order_seq_cst)) {
            sleeper->WakeAll();
        }
    }

    /// The back ended: whatever the front waits for.
    void WakeAll() {
        wake.fetch_add(1, std::memory_order_seq_cst);
        wake.notify_all();
    }

    void Reset() {
        waiting.store(false, std::memory_order_relaxed);
    }

    /// Whether the front sleeps or is about to (tests).
    [[nodiscard]] bool Waiting() const {
        return waiting.load(std::memory_order_seq_cst);
    }

private:
    [[nodiscard]] static constexpr u64 Pack(const For& wait) {
        return wait.target << 2 | (wait.idle ? 2 : 0) | (wait.on_engine ? 1 : 0);
    }
    [[nodiscard]] static constexpr For Unpack(u64 packed) {
        return {packed >> 2, (packed & 2) != 0, (packed & 1) != 0};
    }

    /// Only the split's own, which lives as long as the process, or a test's.
    static inline std::atomic<FrontSleep*> interruptible{};

    std::atomic<bool> waiting{};
    std::atomic<u32> wake{};
    /// One word, so that a waker never pairs one sleep's target with another's flags.
    std::atomic<u64> target{};
};

} // namespace VideoCommon
