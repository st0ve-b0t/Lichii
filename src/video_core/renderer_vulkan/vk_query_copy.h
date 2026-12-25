// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <iterator>
#include <map>
#include <span>
#include <utility>
#include <vector>
#include <vulkan/vulkan_core.h>

namespace Vulkan {

// Pending query writes are ordered. Keep the last writer of each byte, since a single
// vkCmdCopyBuffer must not contain overlapping destination regions.
inline std::vector<VkBufferCopy> NonOverlappingQueryCopies(std::span<const VkBufferCopy> copies) {
    std::map<VkDeviceSize, VkDeviceSize> covered;
    std::vector<VkBufferCopy> result;
    result.reserve(copies.size());
    for (auto copy = copies.rbegin(); copy != copies.rend(); ++copy) {
        const VkDeviceSize end = copy->dstOffset + copy->size;
        VkDeviceSize cursor = copy->dstOffset;
        auto next = covered.lower_bound(cursor);
        if (next != covered.begin() && std::prev(next)->second > cursor) {
            --next;
        }
        const auto append = [&](VkDeviceSize begin, VkDeviceSize finish) {
            if (begin < finish) {
                result.push_back({copy->srcOffset + begin - copy->dstOffset, begin, finish - begin});
            }
        };
        for (; next != covered.end() && next->first < end; ++next) {
            append(cursor, std::min(end, next->first));
            cursor = std::max(cursor, next->second);
        }
        append(cursor, end);

        VkDeviceSize begin = copy->dstOffset;
        VkDeviceSize finish = end;
        next = covered.lower_bound(begin);
        if (next != covered.begin() && std::prev(next)->second >= begin) {
            --next;
        }
        while (next != covered.end() && next->first <= finish) {
            begin = std::min(begin, next->first);
            finish = std::max(finish, next->second);
            next = covered.erase(next);
        }
        covered.emplace_hint(next, begin, finish);
    }
    return result;
}

/// EDEN_NX2_LEAN_REPORTS: appends what NonOverlappingQueryCopies gives for copies that don't
/// overlap (all of them, the last first) without its map. False with nothing appended when they
/// do, or one is empty. `scratch` is only there to keep its memory.
template <typename Copies>
bool AppendDisjointQueryCopies(std::span<const VkBufferCopy> copies, Copies& out,
                               std::vector<std::pair<VkDeviceSize, VkDeviceSize>>& scratch) {
    bool ascending = true;
    VkDeviceSize reached = 0;
    for (const VkBufferCopy& copy : copies) {
        if (copy.size == 0) {
            return false;
        }
        ascending = ascending && copy.dstOffset >= reached;
        reached = copy.dstOffset + copy.size;
    }
    if (!ascending) {
        scratch.clear();
        for (const VkBufferCopy& copy : copies) {
            scratch.emplace_back(copy.dstOffset, copy.dstOffset + copy.size);
        }
        std::ranges::sort(scratch);
        for (size_t i = 1; i < scratch.size(); ++i) {
            if (scratch[i].first < scratch[i - 1].second) {
                return false;
            }
        }
    }
    out.insert(out.end(), copies.rbegin(), copies.rend());
    return true;
}

} // namespace Vulkan
