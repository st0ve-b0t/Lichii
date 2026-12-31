// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "core/memory.h"

namespace Core::Memory {

class PageTracker {
public:
    using AccessCallback = std::function<void(u64 va, u64 size)>;

    explicit PageTracker(Memory::Impl& impl_) : impl{impl_} {}
    PageTracker(const PageTracker&) = delete;
    PageTracker& operator=(const PageTracker&) = delete;

    u64 Register(u64 va, u64 size, bool armed = true);
    void Unregister(u64 id);
    void Arm(u64 id, u64 va, u64 size);
    void CollectDirty(u64 id, u64 va, u64 size, std::vector<std::pair<u64, u64>>& runs);
    void PeekDirty(u64 id, u64 va, u64 size, std::vector<std::pair<u64, u64>>& runs);
    void CollectDirtyAndDisarm(u64 id, u64 va, u64 size, std::vector<std::pair<u64, u64>>& runs);
    [[nodiscard]] bool AnyDirty(u64 id, u64 va, u64 size);
    [[nodiscard]] std::shared_ptr<const std::atomic<u64>> WriteEpoch(u64 id);
    bool WatchWriteMask(u64 id, std::shared_ptr<std::atomic<u64>> mask, u64 bit);

    void SetAccessCallback(u64 id, AccessCallback callback);
    /// Called before a mapping or its permissions change in the owner's range, without locks of the
    /// tracker, and before a device gets to see that memory.
    void SetRemapCallback(u64 id, AccessCallback callback);
    void ArmAccessTrap(u64 id, u64 va, u64 size);
    void DisarmAccessTrap(u64 id, u64 va, u64 size);

private:
    Memory::Impl& impl;
};

}
