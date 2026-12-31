// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <optional>
#include <vector>

#include "common/common_types.h"

namespace Vulkan::Nvn {

/// Which parts of a pool's sparse buffer have memory. Memory stays until the pool goes, so a range
/// that was handed out never loses it.
class PoolChunks {
public:
    static constexpr u64 ChunkBytes = u64{2} << 20;
    /// 8 MiB, the most that MemoryAllocator puts into the shared blocks for sparse memory.
    static constexpr u64 MaxRun = 4;

    struct Run {
        u64 first;
        u64 count;
        bool operator==(const Run&) const = default;
    };

    explicit PoolChunks(u64 size)
        : committed(static_cast<size_t>((size + ChunkBytes - 1) / ChunkBytes)) {}

    [[nodiscard]] u64 Size() const noexcept {
        return committed.size() * ChunkBytes;
    }

    /// The lowest chunks of [offset, offset + size) without memory, at most MaxRun of them.
    [[nodiscard]] std::optional<Run> FirstMissing(u64 offset, u64 size) const {
        if (size == 0 || offset >= Size()) {
            return std::nullopt;
        }
        const u64 end = (offset + (std::min)(size, Size() - offset) - 1) / ChunkBytes + 1;
        u64 first = offset / ChunkBytes;
        while (first < end && committed[static_cast<size_t>(first)]) {
            ++first;
        }
        if (first == end) {
            return std::nullopt;
        }
        u64 last = first + 1;
        while (last < end && last - first < MaxRun && !committed[static_cast<size_t>(last)]) {
            ++last;
        }
        return Run{first, last - first};
    }

    void Commit(Run run) {
        std::fill_n(committed.begin() + static_cast<std::ptrdiff_t>(run.first), run.count, true);
    }

private:
    std::vector<bool> committed;
};

} // namespace Vulkan::Nvn
