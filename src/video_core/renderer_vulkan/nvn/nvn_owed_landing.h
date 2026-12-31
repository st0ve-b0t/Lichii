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
/// looks at, so only pages that the guest has touched are landed. The others stay trapped, and the
/// first access copies them from the mirror, which the CPU can read, before it goes on.
class OwedLanding {
public:
    static constexpr u64 PageSize = 4096;
    /// The guest reads some buffers from end to end: more pages at once from the second in a row.
    static constexpr u64 ReadAhead = 32;
    /// Pages that were touched once would be landed forever, so they have to prove it again.
    static constexpr u32 RelearnLandings = 512;

    using Range = std::pair<u64, u64>;

    /// All of them take [begin, end) of the pool and run under this object's lock.
    struct Hooks {
        /// Copies from the mirror to guest memory.
        std::function<void(u64 begin, u64 end)> copy;
        std::function<void(u64 begin, u64 end)> arm;
        std::function<void(u64 begin, u64 end)> disarm;
    };

    struct Stats {
        std::atomic<u64> owed_bytes{};
        std::atomic<u64> landed_bytes{};
        std::atomic<u64> touches{};
        std::atomic<u64> copied_bytes{};
        std::atomic<u64> copy_ns{};
        std::atomic<u64> late_pages{};
        std::atomic<u64> released_bytes{};
        std::atomic<u64> refused_pools{};
    };

    OwedLanding(u64 size_, Hooks hooks_)
        : size{size_}, hooks{std::move(hooks_)}, pages((size_ + PageSize - 1) / PageSize) {}

    /// Replay thread, before the submission seq that writes the whole pages [begin, end). Appends
    /// what the GPU has to land to land, and owes the rest. may_owe tells whether the mirror is
    /// right about a page and nobody else has its memory.
    template <typename MayOwe>
    void Land(u64 begin, u64 end, u64 seq, MayOwe&& may_owe, std::vector<Range>& land) {
        std::scoped_lock lock{mutex};
        NoteSubmission(seq);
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
        for (u64 index = begin / PageSize; index * PageSize < end; ++index) {
            Page& page = pages[index];
            const u64 from = index * PageSize;
            const u64 to = (std::min)(from + PageSize, end);
            if (refused || page.wanted || page.late != 0 || !may_owe(index)) {
                FollowPage(index, seq);
                if (!land.empty() && land.back().second == from) {
                    land.back().second = to;
                } else {
                    land.emplace_back(from, to);
                }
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

    /// Replay thread. The submission seq writes the whole pages [begin, end), however they land. A
    /// copy of what was owed or late there could put older bytes on top, so it has to come after.
    void Follow(u64 begin, u64 end, u64 seq) {
        std::scoped_lock lock{mutex};
        NoteSubmission(seq);
        if (owed_pages == 0 && late.empty()) {
            return;
        }
        for (u64 index = begin / PageSize; index * PageSize < end && index < pages.size(); ++index) {
            FollowPage(index, seq);
        }
    }

    /// Replay thread, before a submission that writes parts of pages in [begin, end). Copying these
    /// pages after it would undo what the guest writes next to those parts, so it's done now.
    /// Appends the pages that come with an earlier submission: the CPU has to land there.
    void Settle(u64 begin, u64 end, std::vector<u64>& waiting) {
        std::scoped_lock lock{mutex};
        const u64 first = begin / PageSize;
        const u64 last = (std::min<u64>)((end + PageSize - 1) / PageSize, pages.size());
        CopyOwed(first, last);
        any.store(owed_pages != 0, std::memory_order_release);
        for (const u64 index : late) {
            if (first <= index && index < last) {
                waiting.push_back(index);
            }
        }
    }

    /// Any thread that is about to access guest memory. True when something was copied.
    /// With learn, these pages are landed from now on, and the caller drops their traps.
    bool Touch(u64 begin, u64 end, bool learn) {
        std::scoped_lock lock{mutex};
        const u64 first = begin / PageSize;
        const u64 last = (std::min<u64>)((end + PageSize - 1) / PageSize, pages.size());
        if (first >= last) {
            return false;
        }
        if (learn) {
            for (u64 index = first; index < last; ++index) {
                pages[index].wanted = true;
                pages[index].armed = false;
            }
            if (first != 0 && pages[first - 1].wanted) {
                const u64 limit = (std::min<u64>)(last + ReadAhead, pages.size());
                u64 ahead = last;
                while (ahead < limit && pages[ahead].armed && pages[ahead].owed != 0) {
                    pages[ahead].wanted = true;
                    pages[ahead].armed = false;
                    ++ahead;
                }
                if (ahead != last) {
                    // Copied before the guest can get past the trap.
                    CopyOwed(last, ahead);
                    hooks.disarm(last * PageSize, (std::min)(ahead * PageSize, size));
                }
            }
        }
        const bool copied = CopyOwed(first, last);
        any.store(owed_pages != 0, std::memory_order_release);
        return copied;
    }

    /// The thread that sees submissions finish, before the guest does. Pages that were touched too
    /// early get their data now. Returns how many.
    u64 Complete(u64 seq) {
        std::scoped_lock lock{mutex};
        completed = (std::max)(completed, seq + 1);
        const u64 copied = late.size();
        for (const u64 index : late) {
            // Also while a later submission writes it: this one's data is due now.
            const u64 begin = index * PageSize;
            hooks.copy(begin, (std::min)(begin + PageSize, size));
        }
        std::erase_if(late, [this](u64 index) {
            if (pages[index].late > completed) {
                return false;
            }
            pages[index].late = 0;
            return true;
        });
        trailing.store(refused && !late.empty(), std::memory_order_release);
        return copied;
    }

    /// Replay thread. The submission seq failed after Land or Follow, so it never gets to Complete.
    /// Its pages are owed by the submission before it again.
    void Abandon(u64 seq) {
        std::scoped_lock lock{mutex};
        if (newest != seq + 1) {
            return;
        }
        for (Page& page : pages) {
            if (page.owed == newest) {
                page.owed = previous;
                owed_pages -= previous == 0 ? 1 : 0;
            }
            if (page.late == newest) {
                page.late = previous > completed ? previous : 0;
            }
        }
        std::erase_if(late, [this](u64 index) { return pages[index].late == 0; });
        newest = previous;
        trailing.store(refused && !late.empty(), std::memory_order_release);
        any.store(owed_pages != 0, std::memory_order_release);
    }

    /// Hands over everything that is owed, and lands normally from now on. What the GPU still
    /// writes comes with Complete. Returns whether this is the first time, and how many bytes were
    /// owed.
    std::pair<bool, u64> Refuse() {
        std::scoped_lock lock{mutex};
        const u64 bytes = owed_pages * PageSize;
        const bool first = !refused;
        refused = true;
        CopyOwed(0, pages.size());
        trailing.store(!late.empty(), std::memory_order_release);
        any.store(false, std::memory_order_release);
        return {first, bytes};
    }

    /// Guest memory or the mirror is gone: no hook runs after this.
    void Drop() {
        std::scoped_lock lock{mutex};
        refused = true;
        for (Page& page : pages) {
            page.owed = 0;
            page.late = 0;
        }
        late.clear();
        owed_pages = 0;
        trailing.store(false, std::memory_order_release);
        any.store(false, std::memory_order_release);
    }

    [[nodiscard]] bool Any() const {
        return any.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool Refused() const {
        std::scoped_lock lock{mutex};
        return refused;
    }

    /// Refused, but some pages still come with Complete. Until then the GPU must not land there.
    [[nodiscard]] bool Trailing() const {
        return trailing.load(std::memory_order_acquire);
    }

    [[nodiscard]] u64 OwedPages() const {
        std::scoped_lock lock{mutex};
        return owed_pages;
    }

private:
    struct Page {
        /// One more than the last submission whose writes the guest doesn't have, or 0.
        u64 owed{};
        /// The same for a page that was copied while that submission was still to come, or 0.
        u64 late{};
        bool armed{};
        bool wanted{};
    };

    void NoteSubmission(u64 seq) {
        if (newest != seq + 1) {
            previous = newest;
            newest = seq + 1;
        }
    }

    void FollowPage(u64 index, u64 seq) {
        Page& page = pages[index];
        if (page.owed != 0) {
            page.owed = seq + 1;
        }
        if (page.late != 0) {
            page.late = seq + 1;
        }
    }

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
                if (page.late == 0) {
                    late.push_back(index);
                }
                page.late = page.owed;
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
    /// The pages with late set.
    std::vector<u64> late;
    u64 owed_pages{};
    u64 completed{};
    /// One more than the last two submissions that write here.
    u64 newest{};
    u64 previous{};
    u32 landings{};
    bool refused{};
    std::atomic<bool> any{};
    std::atomic<bool> trailing{};
};

/// Finds the pools that owe something in a range of guest memory, for the emulator's own accesses:
/// they don't go through the traps.
class OwedIndex {
public:
    /// backing is where the pool's memory lies in guest memory's backing.
    void Add(u64 begin, u64 end, std::shared_ptr<OwedLanding> owed,
             std::vector<OwedLanding::Range> backing = {}) {
        std::unique_lock lock{mutex};
        const auto at = std::ranges::upper_bound(entries, begin, {}, &Entry::begin);
        entries.insert(at, {begin, end, std::move(owed), std::move(backing)});
        largest = (std::max)(largest, end - begin);
        count.store(entries.size(), std::memory_order_release);
    }

    void Remove(const OwedLanding* owed) {
        std::unique_lock lock{mutex};
        std::erase_if(entries, [owed](const Entry& entry) { return entry.owed.get() == owed; });
        count.store(entries.size(), std::memory_order_release);
    }

    [[nodiscard]] bool Empty() const {
        return count.load(std::memory_order_acquire) == 0;
    }

    /// Appends the backing of the pools that were refused while pages of theirs are still to come.
    void AppendTrailing(std::vector<OwedLanding::Range>& ranges) const {
        if (Empty()) {
            return;
        }
        std::shared_lock lock{mutex};
        for (const Entry& entry : entries) {
            if (entry.owed->Trailing()) {
                ranges.insert(ranges.end(), entry.backing.begin(), entry.backing.end());
            }
        }
    }

    [[nodiscard]] size_t Size() const {
        return count.load(std::memory_order_acquire);
    }

    void HostAccess(u64 va, u64 size) const {
        ForEach(va, size, [](OwedLanding& owed, u64 begin, u64 end) {
            if (owed.Any()) {
                owed.Touch(begin, end, false);
            }
        });
    }

    /// Calls func(owed, begin, end) with the part of each pool that lies in the range.
    template <typename Func>
    void ForEach(u64 va, u64 size, Func&& func) const {
        if (Empty() || size == 0) {
            return;
        }
        std::shared_lock lock{mutex};
        for (auto it = std::ranges::lower_bound(entries, va + size, {}, &Entry::begin);
             it != entries.begin();) {
            --it;
            if (it->begin + largest <= va) {
                break;
            }
            if (it->end > va) {
                func(*it->owed, (std::max)(va, it->begin) - it->begin,
                     (std::min)(va + size, it->end) - it->begin);
            }
        }
    }

    void DropAll() {
        std::unique_lock lock{mutex};
        for (const Entry& entry : entries) {
            entry.owed->Drop();
        }
        entries.clear();
        count.store(0, std::memory_order_release);
    }

private:
    struct Entry {
        u64 begin;
        u64 end;
        std::shared_ptr<OwedLanding> owed;
        std::vector<OwedLanding::Range> backing;
    };

    mutable std::shared_mutex mutex;
    std::vector<Entry> entries;
    u64 largest{};
    std::atomic<size_t> count{};
};

/// How many live pools have each page of guest memory's backing. A trap only covers the address of
/// its own pool, so pages that another pool has as well always land. Replay thread only.
class BackingPages {
public:
    using Range = std::pair<u64, u64>;

    /// True when a page has more than one pool now.
    bool Add(const std::vector<Range>& ranges) {
        bool shared = false;
        ForEach(ranges, [&](u64 page) {
            if (page >= counts.size()) {
                counts.resize(page + 1);
            }
            shared |= ++counts[page] > 1;
        });
        return shared;
    }

    void Remove(const std::vector<Range>& ranges) {
        ForEach(ranges, [&](u64 page) { --counts[page]; });
    }

    [[nodiscard]] bool Shared(u64 offset) const {
        const u64 page = offset / OwedLanding::PageSize;
        return page < counts.size() && counts[page] > 1;
    }

    [[nodiscard]] static bool Overlap(const std::vector<Range>& a, const std::vector<Range>& b) {
        return std::ranges::any_of(a, [&](const Range& x) {
            return std::ranges::any_of(b, [&](const Range& y) {
                return First(x) < Last(y) && First(y) < Last(x);
            });
        });
    }

private:
    static u64 First(const Range& range) {
        return range.first / OwedLanding::PageSize;
    }
    static u64 Last(const Range& range) {
        return (range.second + OwedLanding::PageSize - 1) / OwedLanding::PageSize;
    }

    template <typename Func>
    static void ForEach(const std::vector<Range>& ranges, Func&& func) {
        for (const Range& range : ranges) {
            for (u64 page = First(range); page < Last(range); ++page) {
                func(page);
            }
        }
    }

    std::vector<u16> counts;
};

} // namespace Vulkan::Nvn
