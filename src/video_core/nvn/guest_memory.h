// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <cstddef>
#include <memory>
#include <utility>
#include <functional>
#include <vector>

#include "common/common_types.h"

namespace Common {
class HostMemory;
}

namespace VideoCommon::Nvn {

class GuestMemory {
public:
    virtual ~GuestMemory() = default;

    virtual bool Read(u64 va, void* dst, size_t size) = 0;
    virtual bool Write(u64 va, const void* src, size_t size) = 0;
    virtual u8* Pointer(u64 va) = 0;
    /// Where the bytes are, for a caller that doesn't need what the GPU still owes there.
    [[nodiscard]] virtual u8* RawPointer(u64 va) {
        return Pointer(va);
    }
    /// Called before the emulator itself accesses guest memory through this. Can be set once.
    void SetHostAccessHook(std::function<void(u64 va, u64 size)> hook) {
        host_access = std::move(hook);
        host_access_set.store(true, std::memory_order_release);
    }
    [[nodiscard]] virtual u8* GetSpan(u64, size_t) {
        return nullptr;
    }

    [[nodiscard]] virtual Common::HostMemory* HostMemoryBacking() {
        return nullptr;
    }

    virtual u64 Track(u64 va, u64 size) {
        static_cast<void>(va);
        static_cast<void>(size);
        return 0;
    }
    virtual void Untrack(u64 id) {
        static_cast<void>(id);
    }
    virtual void Arm(u64 id, u64 va, u64 size) {
        static_cast<void>(id);
        static_cast<void>(va);
        static_cast<void>(size);
    }
    virtual void TakeWritten(u64 id, u64 va, u64 size, std::vector<std::pair<u64, u64>>& runs) {
        static_cast<void>(id);
        static_cast<void>(va);
        static_cast<void>(size);
        static_cast<void>(runs);
    }
    virtual void PeekWritten(u64 id, u64 va, u64 size, std::vector<std::pair<u64, u64>>& runs) {
        TakeWritten(id, va, size, runs);
    }
    [[nodiscard]] virtual bool SupportsDisarmWritten() const {
        return false;
    }
    virtual void DisarmWritten(u64 id, u64 va, u64 size, std::vector<std::pair<u64, u64>>& runs) {
        TakeWritten(id, va, size, runs);
    }
    [[nodiscard]] virtual bool AnyWritten(u64 id, u64 va, u64 size) {
        static_cast<void>(id);
        static_cast<void>(va);
        static_cast<void>(size);
        return false;
    }

    [[nodiscard]] virtual std::shared_ptr<const std::atomic<u64>> WriteEpoch(u64 id) {
        static_cast<void>(id);
        return nullptr;
    }

    virtual bool WatchWriteMask(u64 id, std::shared_ptr<std::atomic<u64>> mask, u64 bit) {
        static_cast<void>(id);
        static_cast<void>(mask);
        static_cast<void>(bit);
        return false;
    }

    [[nodiscard]] virtual bool SupportsAccessTraps() const {
        return false;
    }
    virtual void SetAccessCallback(u64 id, std::function<void(u64 va, u64 size)> callback) {
        static_cast<void>(id);
        static_cast<void>(callback);
    }
    /// Called before a mapping, its permissions or its device addresses change, from any thread.
    virtual void SetRemapCallback(u64 id, std::function<void(u64 va, u64 size)> callback) {
        static_cast<void>(id);
        static_cast<void>(callback);
    }
    /// Whether something besides the guest's CPU can reach this memory, past access traps.
    [[nodiscard]] virtual bool SeenByDevice(u64, u64) {
        return true;
    }
    virtual void ArmAccessTrap(u64 id, u64 va, u64 size) {
        static_cast<void>(id);
        static_cast<void>(va);
        static_cast<void>(size);
    }
    virtual void DisarmAccessTrap(u64 id, u64 va, u64 size) {
        static_cast<void>(id);
        static_cast<void>(va);
        static_cast<void>(size);
    }

    virtual void HintCold(u64 va, u64 size) {
        static_cast<void>(va);
        static_cast<void>(size);
    }
    [[nodiscard]] virtual bool TryReadNormalPage(u64, void*, size_t) {
        return false;
    }

protected:
    void HostAccess(u64 va, u64 size) const {
        if (host_access_set.load(std::memory_order_acquire)) {
            host_access(va, size);
        }
    }

private:
    std::function<void(u64 va, u64 size)> host_access;
    std::atomic<bool> host_access_set{};
};

enum class ObjectKind : u32 {
    Invalid = 0,
    Device = 1,
    Queue = 2,
    CommandBuffer = 3,
    MemoryPool = 4,
    TexturePool = 5,
    SamplerPool = 6,
    Texture = 7,
    Sampler = 8,
    Buffer = 9,
    Program = 10,
    Sync = 11,
    Event = 12,
    Window = 13,
};

inline constexpr u32 GUEST_TAG_MAGIC = 0x564E4445;

struct GuestTag {
    u32 magic;
    u32 kind;
    u64 serial;
};
static_assert(sizeof(GuestTag) == 16);

}
