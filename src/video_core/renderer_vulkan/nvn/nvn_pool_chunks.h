// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <vector>

#include "common/common_types.h"

namespace Vulkan::Nvn {

/// Which parts of a pool's sparse buffer have memory. Memory is added on first use and stays until
/// the pool goes, so a buffer range that was ever handed out never loses its memory.
class PoolChunks {
public:
    static constexpr u64 ChunkBytes = u64{2} << 20;

    explicit PoolChunks(u64 size)
        : committed_(static_cast<size_t>((size + ChunkBytes - 1) / ChunkBytes)) {}

    [[nodiscard]] u64 Size() const noexcept {
        return committed_.size() * ChunkBytes;
    }
    [[nodiscard]] u64 CommittedBytes() const noexcept {
        return committed_count_ * ChunkBytes;
    }

    /// Calls missing(chunk) for each chunk of [offset, offset + size) without memory, lowest first.
    template <typename Fn>
    void ForEachMissing(u64 offset, u64 size, Fn&& missing) const {
        if (size == 0 || offset >= Size()) {
            return;
        }
        const u64 last = (offset + (std::min)(size, Size() - offset) - 1) / ChunkBytes;
        for (u64 chunk = offset / ChunkBytes; chunk <= last; ++chunk) {
            if (!committed_[static_cast<size_t>(chunk)]) {
                missing(chunk);
            }
        }
    }

    void Commit(u64 chunk) {
        auto&& bit = committed_[static_cast<size_t>(chunk)];
        committed_count_ += bit ? 0 : 1;
        bit = true;
    }

private:
    std::vector<bool> committed_;
    u64 committed_count_{};
};

} // namespace Vulkan::Nvn
