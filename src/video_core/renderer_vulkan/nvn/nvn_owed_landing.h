// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <utility>
#include <vector>

#include "common/common_types.h"

namespace Vulkan::Nvn {

/// Guest memory that a mirror owes to the guest. The GPU writes whole buffers that the guest hardly
/// looks at (one page of each in Ocarina of Time, 63 MB a frame), so only pages that the guest has
/// touched are landed. The others stay trapped, and the first access copies them from the mirror,
/// which the CPU can read, before it goes on.
class OwedLanding {
public:
    static constexpr u64 PageSize = 4096;
    /// The guest reads some buffers from end to end: more pages at once from the second in a row.
    static constexpr u64 ReadAhead = 32;
    /// Pages that were touched once would be landed forever, so they have to prove it again.
    static constexpr u32 RelearnLandings = 512;

    using Range = std::pair<u64, u64>;

    struct Hooks {
        /// Copies [begin, end) of the pool from the mirror to guest memory.
        std::function<void(u64 begin, u64 end)> copy;
        std::function<void(u64 begin, u64 end)> arm;
        std::function<void(u64 begin, u64 end)> disarm;
    };

    struct Stats {
        std::atomic<u64> owed_bytes{};
        std::atomic<u64> landed_bytes{};
        std::atomic<u64> touches{};
        std::atomic<u64> touch_bytes{};
        std::atomic<u64> touch_ns{};
        std::atomic<u64> late_pages{};
        std::atomic<u64> host_bytes{};
        std::atomic<u64> host_ns{};
        std::atomic<u64> dropped_bytes{};
        std::atomic<u64> refused_pools{};
    };

    OwedLanding(u64 size_, Hooks hooks_)
        : size{size_}, hooks{std::move(hooks_)}, pages((size_ + PageSize - 1) / PageSize) {}

    /// Replay thread. The submission seq wrote the whole pages [begin, end). Appends what the GPU
    /// has to land to land, and owes the rest. may_owe tells whether the mirror is right about a
    /// page, which is only so when the guest hasn't written to it since.
    template <typename MayOwe>
    void Land(u64 begin, u64 end, u64 seq, MayOwe&& may_owe, std::vector<Range>& land) {
        std::scoped_lock lock{mutex};
        if (!refused && ++landings % RelearnLandings == 0) {
            for (Page& page : pages) {
                page.wanted = false;
            }
        }
        u64 arm_begin = 0;
        u64 arm_end = 0;
        const auto flush_arm = [&] {
            if (arm_begin != arm_end) {
                hooks.arm(arm_begin, arm_end);
            }
            arm_begin = arm_end = 0;
        };
        const auto add = [](std::vector<Range>& ranges, u64 from, u64 to) {
            if (!ranges.empty() && ranges.back().second == from) {
                ranges.back().second = to;
            } else {
                ranges.emplace_back(from, to);
            }
        };
        for (u64 index = begin / PageSize; index * PageSize < end; ++index) {
            Page& page = pages[index];
            const u64 from = index * PageSize;
            const u64 to = (std::min)(from + PageSize, end);
            if (refused || page.wanted || !may_owe(index)) {
                add(land, from, to);
                continue;
            }
            if (page.owed == 0) {
                ++owed_pages;
            }
            page.owed = seq + 1;
            if (!page.armed) {
                page.armed = true;
                if (arm_end != from) {
                    flush_arm();
                    arm_begin = from;
                }
                arm_end = to;
            }
        }
        flush_arm();
        any.store(owed_pages != 0, std::memory_order_release);
    }

    /// Any thread that is about to access guest memory. True when something was copied.
    /// With learn, these pages are landed from now on.
    bool Touch(u64 begin, u64 end, bool learn) {
        std::scoped_lock lock{mutex};
        u64 first = begin / PageSize;
        u64 last = (std::min<u64>)((end + PageSize - 1) / PageSize, pages.size());
        if (first >= last) {
            return false;
        }
        if (learn) {
            for (u64 index = first; index < last; ++index) {
                // The trap goes away right after this.
                pages[index].wanted = true;
                pages[index].armed = false;
            }
            if (first != 0 && pages[first - 1].wanted) {
                const u64 ahead = (std::min<u64>)(last + ReadAhead, pages.size());
                const u64 from = last;
                while (last < ahead && pages[last].armed && pages[last].owed != 0) {
                    pages[last].wanted = true;
                    pages[last].armed = false;
                    ++last;
                }
                if (from != last) {
                    // Copied before the guest can get past the trap.
                    CopyOwed(from, last);
                    hooks.disarm(from * PageSize, (std::min)(last * PageSize, size));
                    last = from;
                }
            }
        }
        const bool copied = CopyOwed(first, last);
        any.store(owed_pages != 0, std::memory_order_release);
        return copied;
    }

    /// The thread that sees submissions finish, before the guest does. Returns how many pages were
    /// touched too early and got their data now.
    u64 Complete(u64 seq) {
        std::scoped_lock lock{mutex};
        completed = (std::max)(completed, seq + 1);
        u64 copied = 0;
        std::erase_if(late, [&](const auto& entry) {
            if (entry.second > completed) {
                return false;
            }
            const u64 begin = entry.first * PageSize;
            hooks.copy(begin, (std::min)(begin + PageSize, size));
            ++copied;
            return true;
        });
        return copied;
    }

    /// Something else than the mirror writes there, too: land everything from now on.
    void Refuse() {
        std::scoped_lock lock{mutex};
        refused = true;
        CopyOwed(0, pages.size());
        any.store(false, std::memory_order_release);
    }

    /// The pool goes away, and the mirror with it. Returns the bytes that nobody asked for.
    u64 Drop() {
        std::scoped_lock lock{mutex};
        const u64 bytes = owed_pages * PageSize;
        refused = true;
        for (Page& page : pages) {
            page.owed = 0;
        }
        late.clear();
        owed_pages = 0;
        any.store(false, std::memory_order_release);
        return bytes;
    }

    [[nodiscard]] bool Any() const {
        return any.load(std::memory_order_acquire);
    }

    [[nodiscard]] u64 OwedPages() const {
        std::scoped_lock lock{mutex};
        return owed_pages;
    }

    [[nodiscard]] u64 WantedPages() const {
        std::scoped_lock lock{mutex};
        return static_cast<u64>(
            std::ranges::count_if(pages, [](const Page& page) { return page.wanted; }));
    }

private:
    struct Page {
        /// One more than the last submission whose writes the guest doesn't have, or 0.
        u64 owed{};
        bool armed{};
        bool wanted{};
    };

    bool CopyOwed(u64 first, u64 last) {
        bool copied = false;
        u64 run = first;
        const auto flush = [&](u64 index) {
            if (run != index) {
                hooks.copy(run * PageSize, (std::min)(index * PageSize, size));
                copied = true;
            }
        };
        for (u64 index = first; index < last; ++index) {
            Page& page = pages[index];
            if (page.owed == 0) {
                flush(index);
                run = index + 1;
                continue;
            }
            if (page.owed > completed) {
                // Still being written. The guest gets what there is, and the rest in Complete.
                late.emplace_back(index, page.owed);
            }
            page.owed = 0;
            --owed_pages;
        }
        flush(last);
        return copied;
    }

    const u64 size;
    const Hooks hooks;
    mutable std::mutex mutex;
    std::vector<Page> pages;
    std::vector<std::pair<u64, u64>> late;
    u64 owed_pages{};
    u64 completed{};
    u32 landings{};
    bool refused{};
    std::atomic<bool> any{};
};

/// Finds the pools that owe something in a range of guest memory, for readers inside the emulator:
/// they don't go through the traps.
class OwedIndex {
public:
    void Add(u64 begin, u64 end, std::shared_ptr<OwedLanding> owed) {
        std::unique_lock lock{mutex};
        const auto at = std::ranges::upper_bound(entries, begin, {}, &Entry::begin);
        entries.insert(at, {begin, end, std::move(owed)});
        largest = (std::max)(largest, end - begin);
        count.store(entries.size(), std::memory_order_release);
    }

    void Remove(const OwedLanding* owed) {
        std::unique_lock lock{mutex};
        std::erase_if(entries, [owed](const Entry& entry) { return entry.owed.get() == owed; });
        count.store(entries.size(), std::memory_order_release);
    }

    /// except is the pool that the caller is dealing with itself.
    void HostAccess(u64 va, u64 size, const OwedLanding* except = nullptr) const {
        if (count.load(std::memory_order_acquire) == 0 || size == 0) {
            return;
        }
        std::shared_lock lock{mutex};
        for (auto it = std::ranges::lower_bound(entries, va + size, {}, &Entry::begin);
             it != entries.begin();) {
            --it;
            if (it->begin + largest <= va) {
                break;
            }
            if (it->end > va && it->owed.get() != except && it->owed->Any()) {
                it->owed->Touch((std::max)(va, it->begin) - it->begin,
                                (std::min)(va + size, it->end) - it->begin, false);
            }
        }
    }

private:
    struct Entry {
        u64 begin;
        u64 end;
        std::shared_ptr<OwedLanding> owed;
    };

    mutable std::shared_mutex mutex;
    std::vector<Entry> entries;
    u64 largest{};
    std::atomic<size_t> count{};
};

} // namespace Vulkan::Nvn
