// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <iterator>
#include <map>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/common_types.h"

namespace Vulkan::Nvn {

/// A write to a mirrored pool that has to reach guest memory. With row_count set, only the rows.
struct ReadbackWrite {
    u64 pool;
    u64 begin;
    u64 end;
    u64 row_bytes{0};
    u64 row_stride{0};
    u32 row_count{0};

    bool operator==(const ReadbackWrite&) const = default;
};

/// Drops what a later write to the same pool covers, and joins neighbours. Two pools can share
/// guest memory, so every byte keeps the place of its pool's last write to it: landed in this
/// order, the newest bytes end up on top.
inline void KeepLastWrites(std::vector<ReadbackWrite>& writes) {
    std::vector<ReadbackWrite> kept;
    std::vector<ReadbackWrite> rows;
    // By pool: begin and end of what later writes cover. A map, as reports come in ascending order
    // and this walks backwards: a sorted vector would move all of them for each one.
    std::unordered_map<u64, std::map<u64, u64>> covered;
    for (auto write = writes.rbegin(); write != writes.rend(); ++write) {
        if (write->begin >= write->end) {
            continue;
        }
        std::map<u64, u64>& later = covered[write->pool];
        auto it = later.upper_bound(write->begin);
        if (it != later.begin() && std::prev(it)->second >= write->begin) {
            --it;
        }
        if (write->row_count != 0) {
            const bool hidden =
                it != later.end() && it->first <= write->begin && write->end <= it->second;
            if (!hidden && std::ranges::find(rows, *write) == rows.end()) {
                rows.push_back(*write);
                kept.push_back(*write);
            }
            continue;
        }
        u64 begin = write->begin;
        u64 end = write->end;
        u64 done = begin;
        while (it != later.end() && it->first <= write->end) {
            if (done < it->first) {
                kept.push_back({write->pool, done, it->first});
            }
            done = (std::max)(done, it->second);
            begin = (std::min)(begin, it->first);
            end = (std::max)(end, it->second);
            it = later.erase(it);
        }
        if (done < write->end) {
            kept.push_back({write->pool, done, write->end});
        }
        later.emplace(begin, end);
    }
    std::ranges::reverse(kept);

    writes.clear();
    for (size_t i = 0; i < kept.size();) {
        const auto joins = [&](const ReadbackWrite& other) {
            return other.pool == kept[i].pool && other.row_count == 0;
        };
        if (kept[i].row_count != 0) {
            writes.push_back(kept[i++]);
            continue;
        }
        // No other pool wrote in between, so their order doesn't matter.
        const auto first = kept.begin() + static_cast<std::ptrdiff_t>(i);
        const auto last = std::find_if_not(first, kept.end(), joins);
        std::sort(first, last,
                  [](const ReadbackWrite& a, const ReadbackWrite& b) { return a.begin < b.begin; });
        const size_t run = writes.size();
        for (auto write = first; write != last; ++write) {
            if (writes.size() > run && write->begin <= writes.back().end) {
                writes.back().end = (std::max)(writes.back().end, write->end);
            } else {
                writes.push_back(*write);
            }
        }
        i = static_cast<size_t>(last - kept.begin());
    }
}

/// Before KeepLastWrites. Nobody else has the memory of pools that alone accepts, so other pools'
/// writes in between don't have to split up their ranges.
template <typename Alone>
void GroupWrites(std::vector<ReadbackWrite>& writes, Alone&& alone) {
    std::unordered_map<u64, bool> known;
    std::vector<ReadbackWrite> grouped;
    std::vector<ReadbackWrite> ordered;
    grouped.reserve(writes.size());
    for (const ReadbackWrite& write : writes) {
        const auto [it, first] = known.try_emplace(write.pool);
        if (first) {
            it->second = alone(write.pool);
        }
        (it->second ? grouped : ordered).push_back(write);
    }
    std::ranges::stable_sort(grouped, {}, &ReadbackWrite::pool);
    grouped.insert(grouped.end(), ordered.begin(), ordered.end());
    writes = std::move(grouped);
}

} // namespace Vulkan::Nvn
