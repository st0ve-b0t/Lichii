// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>

#include "common/common_types.h"
#include "common/container/unordered_map.h"
#include "common/spin_recursive_mutex.h"

namespace VideoCommon {

/// The reports whose value is still to land, by the 16-byte slots of device memory they reach (a
/// value and its timestamp: 16 bytes from the report's address). Any thread.
class PendingReports {
public:
    static constexpr u64 PageBits = 12;
    static constexpr u64 PageMask = (u64{1} << PageBits) - 1;
    static constexpr u64 ReportSize = 16;

    void Note(DAddr addr) {
        const DAddr last = addr + ReportSize - 1;
        std::scoped_lock lock{mutex};
        Add(addr);
        if ((last >> SlotBits) != (addr >> SlotBits)) {
            Add(last);
        }
        total.store(total.load(std::memory_order_relaxed) + 1, std::memory_order_release);
    }

    /// False when no report was pending there (must not happen).
    bool Landed(DAddr addr) {
        const DAddr last = addr + ReportSize - 1;
        const bool two_slots = (last >> SlotBits) != (addr >> SlotBits);
        std::scoped_lock lock{mutex};
        if (!Holds(addr) || (two_slots && !Holds(last))) {
            return false;
        }
        Remove(addr);
        if (two_slots) {
            Remove(last);
        }
        total.store(total.load(std::memory_order_relaxed) - 1, std::memory_order_release);
        return true;
    }

    /// Whether a report that reaches into [addr, addr + size) is still to land.
    [[nodiscard]] bool Any(DAddr addr, u64 size) {
        if (size == 0 || total.load(std::memory_order_acquire) == 0) {
            return false;
        }
        const DAddr last = addr + size - 1;
        const DAddr first_page = addr >> PageBits;
        const DAddr last_page = last >> PageBits;
        const auto overlaps = [&](DAddr page, const Page& entry) {
            const u32 first_slot = page == first_page ? SlotOf(addr) : 0;
            const u32 last_slot = page == last_page ? SlotOf(last) : SlotsPerPage - 1;
            for (u32 word = first_slot / 64; word <= last_slot / 64; ++word) {
                u64 wanted = ~u64{0};
                if (word == first_slot / 64) {
                    wanted &= ~u64{0} << (first_slot % 64);
                }
                if (word == last_slot / 64) {
                    wanted &= ~u64{0} >> (63 - last_slot % 64);
                }
                if ((entry.mask[word] & wanted) != 0) {
                    return true;
                }
            }
            return false;
        };
        std::scoped_lock lock{mutex};
        if (last_page - first_page < pages.size()) {
            for (DAddr page = first_page; page <= last_page; ++page) {
                if (const auto it = pages.find(page);
                    it != pages.end() && overlaps(page, it->second)) {
                    return true;
                }
            }
            return false;
        }
        return std::ranges::any_of(pages, [&](const auto& entry) {
            return entry.first >= first_page && entry.first <= last_page &&
                   overlaps(entry.first, entry.second);
        });
    }

private:
    static constexpr u64 SlotBits = 4;
    static constexpr u32 SlotsPerPage = 1U << (PageBits - SlotBits);
    /// Pages kept once their reports landed: a game's reports go to the same few again and again.
    static constexpr size_t KeptPages = 64;

    struct Page {
        std::array<u64, SlotsPerPage / 64> mask{};
        std::array<u32, SlotsPerPage> counts{};
        u32 reports{};
    };

    static u32 SlotOf(DAddr addr) {
        return static_cast<u32>((addr & PageMask) >> SlotBits);
    }

    void Add(DAddr addr) {
        Page& page = pages[addr >> PageBits];
        const u32 slot = SlotOf(addr);
        if (++page.counts[slot] == 1) {
            page.mask[slot / 64] |= u64{1} << (slot % 64);
        }
        ++page.reports;
    }

    bool Holds(DAddr addr) const {
        const auto it = pages.find(addr >> PageBits);
        return it != pages.end() && it->second.counts[SlotOf(addr)] != 0;
    }

    void Remove(DAddr addr) {
        const auto it = pages.find(addr >> PageBits);
        Page& page = it->second;
        const u32 slot = SlotOf(addr);
        if (--page.counts[slot] == 0) {
            page.mask[slot / 64] &= ~(u64{1} << (slot % 64));
        }
        if (--page.reports == 0 && pages.size() > KeptPages) {
            pages.erase(it);
        }
    }

    /// Held for nanoseconds by the back and GPURender for every report: it spins before it sleeps.
    ::Common::SpinRecursiveMutex mutex;
    ::Common::unordered_map<DAddr, Page> pages;
    std::atomic<u32> total{}; ///< Written with the mutex held
};

} // namespace VideoCommon
