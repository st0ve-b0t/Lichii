// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "common/logging.h"
#include "video_core/nvn/guest_memory.h"

namespace Vulkan::Nvn {

/// Test build only. Whether the guest ever touches what the GPU lands in its memory: 68 MB in each
/// frame of Ocarina of Time. EDEN_NX2_NVN_READ_WATCH=1 counts, 2 also stops landing in pools that
/// stayed untouched. The first touch after that sees old data, so 2 only measures the speed.
class ReadWatch {
public:
    static constexpr u64 PageSize = 4096;
    static constexpr u32 QuietLandings = 120;
    /// Each touched page is a fault, so a pool that the guest does read is left alone after this.
    static constexpr u32 EnoughTouches = 256;

    static int Mode() {
        static const int mode = [] {
            const char* const value = std::getenv("EDEN_NX2_NVN_READ_WATCH");
            return value != nullptr ? std::atoi(value) : 0;
        }();
        return mode;
    }

    /// Replay thread. The track has to be the pool's own, so it ends with the pool.
    static std::shared_ptr<ReadWatch> Create(VideoCommon::Nvn::GuestMemory& memory, u64 track,
                                             u64 address, u64 size, u32 flags) {
        auto watch = std::make_shared<ReadWatch>();
        watch->track = track;
        watch->address = address;
        watch->size = size;
        watch->flags = flags;
        memory.SetAccessCallback(
            track, [watch, replay = std::this_thread::get_id()](u64 va, u64 length) {
                watch->disturbed.store(true, std::memory_order_release);
                if (std::this_thread::get_id() == replay) {
                    watch->own_pages.fetch_add(length / PageSize, std::memory_order_relaxed);
                    return;
                }
                watch->pages.fetch_add(length / PageSize, std::memory_order_relaxed);
                const u32 slot = watch->hits.fetch_add(1, std::memory_order_acq_rel);
                if (slot < watch->first.size()) {
                    watch->first[slot].store(va - watch->address, std::memory_order_relaxed);
                }
                if (watch->skipping.load(std::memory_order_acquire)) {
                    watch->stale.fetch_add(1, std::memory_order_relaxed);
                }
            });
        std::scoped_lock lock{RegistryMutex()};
        Registry().push_back(watch);
        return watch;
    }

    /// Replay thread, for each landing in [begin, end) of the pool. True when nobody would miss it.
    bool Landing(VideoCommon::Nvn::GuestMemory& memory, u64 begin, u64 end) {
        landed_bytes += end - begin;
        ++landings;
        const u32 seen = hits.load(std::memory_order_acquire);
        if (seen > EnoughTouches) {
            return false;
        }
        if (disturbed.exchange(false, std::memory_order_acq_rel)) {
            armed.clear();
        }
        const bool covered = std::ranges::any_of(armed, [begin, end](const auto& range) {
            return range.first <= begin && end <= range.second;
        });
        if (!covered) {
            memory.ArmAccessTrap(track, address + begin, end - begin);
            armed.emplace_back(begin, end);
        }
        const bool skip = Mode() == 2 && seen == 0 && covered && landings > QuietLandings;
        skipping.store(skip, std::memory_order_release);
        return skip;
    }

    void NoteSkipped(u64 bytes) {
        skipped_bytes += bytes;
    }

    /// Replay thread.
    static void Report(u64 submissions) {
        std::vector<std::shared_ptr<ReadWatch>> watches;
        {
            std::scoped_lock lock{RegistryMutex()};
            // One owner is the registry, one the pool or its callback.
            std::erase_if(Registry(), [](const auto& watch) { return watch.use_count() == 1; });
            watches = Registry();
        }
        u64 landed{}, untouched{}, skipped{}, stale{};
        std::ranges::sort(watches, std::greater{},
                          [](const auto& watch) { return watch->landed_bytes; });
        size_t shown = 0;
        for (const auto& watch : watches) {
            const u32 touches = watch->hits.load(std::memory_order_relaxed);
            landed += watch->landed_bytes;
            untouched += touches == 0 ? watch->landed_bytes : 0;
            skipped += watch->skipped_bytes;
            stale += watch->stale.load(std::memory_order_relaxed);
            if (watch->landed_bytes != 0 && shown < 40) {
                ++shown;
                LOG_INFO(Render_Vulkan,
                         "[nvn] read watch pool {:#x} size {:#x} flags {:#x}: landed {} KiB, "
                         "skipped {} KiB, touched {} times ({} pages), by the replay {} pages, "
                         "first at {:#x} {:#x}",
                         watch->address, watch->size, watch->flags, watch->landed_bytes >> 10,
                         watch->skipped_bytes >> 10, touches,
                         watch->pages.load(std::memory_order_relaxed),
                         watch->own_pages.load(std::memory_order_relaxed),
                         watch->first[0].load(std::memory_order_relaxed),
                         watch->first[1].load(std::memory_order_relaxed));
            }
            watch->landed_bytes = 0;
            watch->skipped_bytes = 0;
        }
        LOG_INFO(Render_Vulkan,
                 "[nvn] read watch total: mode {}, {} submissions, landings {} KiB, of it {} KiB "
                 "in pools never touched, {} KiB skipped, {} touches of skipped data",
                 Mode(), submissions, landed >> 10, untouched >> 10, skipped >> 10, stale);
    }

private:
    static std::mutex& RegistryMutex() {
        static std::mutex mutex;
        return mutex;
    }
    static std::vector<std::shared_ptr<ReadWatch>>& Registry() {
        static std::vector<std::shared_ptr<ReadWatch>> registry;
        return registry;
    }

    u64 track{};
    u64 address{};
    u64 size{};
    u32 flags{};
    std::vector<std::pair<u64, u64>> armed;
    u64 landed_bytes{};
    u64 skipped_bytes{};
    u64 landings{};
    std::atomic<u32> hits{};
    std::atomic<u64> pages{};
    std::atomic<u64> own_pages{};
    std::atomic<u64> stale{};
    std::atomic<bool> disturbed{};
    std::atomic<bool> skipping{};
    std::array<std::atomic<u64>, 2> first{};
};

} // namespace Vulkan::Nvn
