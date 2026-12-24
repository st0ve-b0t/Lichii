// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <new>
#include <vector>

#include "common/atomic_ref.h"
#include "common/common_types.h"
#include "common/critical_path.h"
#include "common/critical_path_analysis.h"

namespace Common::CriticalPath {

/// One thread's events, the newest over the oldest. Only that thread writes.
class EventRing {
public:
    static constexpr size_t Capacity = size_t{1} << 18;
    static constexpr size_t Words = 3;

    // Zeroed pages the OS hands out as they are written: most threads write few.
    EventRing() : words{static_cast<u64*>(std::calloc(Capacity * Words, sizeof(u64)))} {
        if (words == nullptr) {
            throw std::bad_alloc{};
        }
    }
    ~EventRing() {
        std::free(words);
    }
    EventRing(const EventRing&) = delete;
    EventRing& operator=(const EventRing&) = delete;

    void Push(const Event& event) noexcept {
        const u64 at = head.load(std::memory_order_relaxed);
        u64* const slot = words + (at % Capacity) * Words;
        // A reader that sees any of the new words also sees that the old event is gone (Read).
        std::atomic_thread_fence(std::memory_order_release);
        AtomicRef<u64>{slot[0]}.store(event.time, std::memory_order_relaxed);
        AtomicRef<u64>{slot[1]}.store(event.value, std::memory_order_relaxed);
        AtomicRef<u64>{slot[2]}.store(event.Pack(), std::memory_order_relaxed);
        head.store(at + 1, std::memory_order_release);
    }

    /// Any thread: the events from `begin` to `end`.
    void Read(u64 begin, u64 end, ThreadLog& log) const {
        const u64 count = head.load(std::memory_order_acquire);
        const u64 oldest = count > Capacity ? count - Capacity : 0;
        std::vector<Event> newest_first;
        u64 at = count;
        bool reached = false;
        while (at > oldest && !reached) {
            --at;
            u64* const slot = words + (at % Capacity) * Words;
            const u64 time = AtomicRef<u64>{slot[0]}.load(std::memory_order_relaxed);
            const u64 value = AtomicRef<u64>{slot[1]}.load(std::memory_order_relaxed);
            const u64 packed = AtomicRef<u64>{slot[2]}.load(std::memory_order_relaxed);
            reached = time < begin;
            newest_first.push_back(Event::Unpack(time, value, packed));
        }
        std::atomic_thread_fence(std::memory_order_acquire);
        // The writer may have gone on: the slot after its last event may be half written.
        const u64 now = head.load(std::memory_order_relaxed);
        const u64 intact = now >= Capacity ? now - Capacity + 1 : 0;
        const size_t whole =
            static_cast<size_t>(std::min<u64>(newest_first.size(), count - std::min(count, intact)));
        const bool overwritten = whole < newest_first.size() || (!reached && oldest != 0);
        newest_first.resize(whole);
        if (overwritten) {
            log.lost = std::max<u64>(1, now - window_head.load(std::memory_order_relaxed) - whole);
            log.valid_from = newest_first.empty() ? end : newest_first.back().time;
        }
        for (auto it = newest_first.rbegin(); it != newest_first.rend(); ++it) {
            if (it->time >= begin && it->time <= end) {
                log.events.push_back(*it);
            }
        }
    }

    void Mark() {
        window_head.store(head.load(std::memory_order_acquire), std::memory_order_relaxed);
    }

private:
    u64* words;
    alignas(64) std::atomic<u64> head{};
    std::atomic<u64> window_head{}; ///< At the recording's start
};

} // namespace Common::CriticalPath
