// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <functional>
#include <memory>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "core/memory/read_traps.h"

namespace Core::Memory {

struct PageClaim {
    bool device{};
    bool write{};
    bool access{};

    [[nodiscard]] bool Cached() const {
        return device || write || access;
    }
    bool operator==(const PageClaim&) const = default;
};

class PageClaimSink {
public:
    virtual ~PageClaimSink() = default;
    virtual void ApplyClaim(u64 page_begin, u64 page_end, PageClaim claim) = 0;
    [[nodiscard]] virtual bool DeviceCached(u64 page) const = 0;
};

class PageTrackerState {
public:
    using AccessCallback = std::function<void(u64 va, u64 size)>;

    struct AccessHit {
        std::shared_ptr<const AccessCallback> callback;
        u64 owner{};
        u64 page_begin{};
        u64 page_end{};
        u64 generation{};
    };

    explicit PageTrackerState(PageClaimSink& sink_) : sink{sink_} {}
    ~PageTrackerState();

    PageTrackerState(const PageTrackerState&) = delete;
    PageTrackerState& operator=(const PageTrackerState&) = delete;

    [[nodiscard]] bool Empty() const {
        return owner_count.load(std::memory_order_acquire) == 0;
    }
    [[nodiscard]] bool HasAccessTraps() const {
        return access_pages.load(std::memory_order_acquire) != 0;
    }

    [[nodiscard]] bool CanSkipAccess(u64 page) const {
        if (Empty()) {
            return false;
        }
        const u64 tag = (*access_cache)[page % access_cache->size()].load(std::memory_order_acquire);
        return tag != 0 && tag - 1 == page;
    }

    u64 Register(u64 page_begin, u64 page_end, bool armed);
    void Unregister(u64 id);
    void Arm(u64 id, u64 page_begin, u64 page_end);
    void CollectDirty(u64 id, u64 page_begin, u64 page_end, std::vector<std::pair<u64, u64>>& runs);
    void PeekDirty(u64 id, u64 page_begin, u64 page_end, std::vector<std::pair<u64, u64>>& runs) const;
    void CollectDirtyAndDisarm(u64 id, u64 page_begin, u64 page_end,
                               std::vector<std::pair<u64, u64>>& runs);
    [[nodiscard]] bool AnyDirty(u64 id, u64 page_begin, u64 page_end) const;
    [[nodiscard]] std::shared_ptr<const std::atomic<u64>> WriteEpoch(u64 id) const;
    bool WatchWriteMask(u64 id, std::shared_ptr<std::atomic<u64>> mask, u64 bit);

    void SetAccessCallback(u64 id, AccessCallback callback);
    void SetRemapCallback(u64 id, AccessCallback callback);
    void CollectRemapCallbacks(u64 page_begin, u64 page_end,
                               std::vector<std::shared_ptr<const AccessCallback>>& callbacks) const;
    void ArmAccess(u64 id, u64 page_begin, u64 page_end);
    void DisarmAccess(u64 id, u64 page_begin, u64 page_end);
    bool CollectAccessHits(u64 page_begin, u64 page_end, std::vector<AccessHit>& hits) const;
    void FinishAccess(std::span<const AccessHit> hits);
    [[nodiscard]] bool AccessArmed(u64 page) const;

    bool OnWrite(u64 page_begin, u64 page_end);
    [[nodiscard]] bool NeedsDevicePath(u64 page_begin, u64 page_end) const;

    void SetDeviceCached(u64 page_begin, u64 page_end, bool cached);
    void OnRemap(u64 page_begin, u64 page_end, bool mapped);

private:
    struct Owner {
        u64 id{};
        u64 page_begin{};
        u64 page_end{};
        std::vector<u64> armed;
        std::vector<u64> dirty;
        std::vector<u64> device;
        size_t dirty_count{};
        std::shared_ptr<std::atomic<u64>> epoch{std::make_shared<std::atomic<u64>>(0)};
        std::shared_ptr<std::atomic<u64>> watched_mask;
        u64 watched_bit{};
        void NoteWrite() {
            ++dirty_count;
            epoch->fetch_add(1, std::memory_order_release);
            if (watched_mask) {
                watched_mask->fetch_or(watched_bit, std::memory_order_release);
            }
        }
        ReadTraps access;
        std::shared_ptr<const AccessCallback> callback;
        std::shared_ptr<const AccessCallback> remap_callback;
    };

    class RunEmitter {
    public:
        explicit RunEmitter(PageClaimSink& sink_) : sink{sink_} {}
        ~RunEmitter() {
            Flush();
        }
        void Add(u64 page, PageClaim claim);
        void AddRun(u64 run_begin, u64 run_end, PageClaim claim);
        void Flush();

    private:
        PageClaimSink& sink;
        u64 begin{};
        u64 end{};
        PageClaim claim{};
    };

    Owner* Find(u64 id);
    const Owner* Find(u64 id) const;
    PageClaim ClaimOf(u64 page, bool& tracked) const;
    void RebuildOwnerBlockEnds(size_t first) noexcept;
    void ForgetAccess(u64 page);
    void TrackedSpans(u64 page_begin, u64 page_end);

    template <typename Func>
    void ForEachOwner(u64 page_begin, u64 page_end, Func&& func) const;

    static constexpr size_t OwnerBlockSize = 16;
    struct OwnerBlockEnd {
        u64 max_end{};
        u64 prefix_max_end{};
    };

    PageClaimSink& sink;
    std::vector<std::unique_ptr<Owner>> owners;
    std::unordered_map<u64, Owner*> owners_by_id;
    std::vector<OwnerBlockEnd> owner_block_ends;
    u64 next_id{1};
    std::vector<std::pair<u64, u64>> spans;
    std::atomic<size_t> owner_count{};
    std::atomic<size_t> access_pages{};
    using AccessCache = std::array<std::atomic<u64>, 512>;
    std::unique_ptr<AccessCache> access_cache;
};

}
