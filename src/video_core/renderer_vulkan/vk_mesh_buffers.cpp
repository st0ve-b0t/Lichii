// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <iterator>
#include <string>
#include <utility>

#include <fmt/format.h>

#include "common/logging.h"
#include "video_core/renderer_vulkan/mesh_fallback.h"
#include "video_core/renderer_vulkan/vk_mesh_buffers.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

namespace Vulkan {
namespace {
/// Each refused request waits for the GPU and frees the idle staging buffers.
constexpr u64 RetryFrames = 60;

/// The smallest arena worth a try: the draws that don't fit in it are cut off.
constexpr u64 MinArenaSize = 16ULL << 20;

/// An arena no draw used for this long is freed. Less would free and allocate in turns for a scene
/// that needs it every few seconds.
constexpr u64 IdleFrames = 300;
} // Anonymous namespace

MeshBuffers::MeshBuffers(const Device& device_, MemoryAllocator& memory_allocator_,
                         Scheduler& scheduler_, StagingBufferPool& staging_pool_)
    : device{device_}, memory_allocator{memory_allocator_}, scheduler{scheduler_},
      staging_pool{staging_pool_} {}

void MeshBuffers::TickFrame(u64 frame) {
    ReadDemand(frame);
    if (frame >= shrink_frame) {
        const u64 size{(std::max)(ArenaSizeFor(peak_demand), DefaultArenaSize)};
        if (size < arena_size) {
            LOG_INFO(Render_Vulkan, "Mesh emulation: no submission needed more than {} MiB of "
                                    "output in {} frames, arenas shrink to {} MiB",
                     peak_demand >> 20, shrink_frames, size >> 20);
            arena_size = size;
            shrink_frames *= 2;
        }
        peak_demand = 0;
        shrink_frame = frame + shrink_frames;
    }
    std::erase_if(arenas, [&](const MeshArena& arena) {
        return arena.counted && frame - arena.frame >= IdleFrames;
    });
}

const MeshArena* MeshBuffers::AcquireArena(u64 frame) {
    const u64 tick{scheduler.CurrentTick()};
    if (const auto it{std::ranges::find(arenas, tick, &MeshArena::tick)}; it != arenas.end()) {
        current_arena = static_cast<size_t>(std::distance(arenas.begin(), it));
        arena_used = true;
        return &*it;
    }
    auto& semaphore{scheduler.GetMasterSemaphore()};
    semaphore.Refresh();
    auto it{FindIdleArena(frame)};
    // A GPU this far behind has work left while the oldest submission is waited for.
    const auto too_many = [&] {
        u64 memory{arena_size};
        for (const MeshArena& arena : arenas) {
            memory += arena.size;
        }
        return arenas.size() >= 2 && memory > device.GetDeviceLocalMemory() / 6;
    };
    while (it == arenas.end() && too_many()) {
        semaphore.Wait(std::ranges::min_element(arenas, {}, &MeshArena::tick)->tick);
        it = FindIdleArena(frame);
    }
    if (it == arenas.end() && frame >= arena_retry_frame) {
        if (TryCreateArena(arena_size)) {
            it = std::prev(arenas.end());
            if (arenas.size() > most_arenas) {
                most_arenas = arenas.size();
                LOG_INFO(Render_Vulkan, "Mesh emulation: {} arenas of up to {} MiB in use",
                         most_arenas, arena_size >> 20);
            }
        } else {
            arena_retry_frame = frame + RetryFrames;
            RecoverArena();
            it = arenas.end();
        }
    }
    if (it == arenas.end()) {
        if (arenas.empty()) {
            return nullptr;
        }
        // No memory for another one: wait for the one the GPU is done with first.
        it = std::ranges::min_element(arenas, {}, &MeshArena::tick);
        semaphore.Wait(it->tick);
        arena_size = it->size;
    }
    // The GPU is done with this arena, and this submission's commands have not been sent yet.
    const u32 zero{};
    std::memcpy(it->counter.Mapped().data(), &zero, sizeof(zero));
    it->counter.Flush();
    it->tick = tick;
    it->frame = frame;
    it->counted = false;
    current_arena = static_cast<size_t>(std::distance(arenas.begin(), it));
    arena_used = true;
    return &*it;
}

u64 MeshBuffers::ArenaSizeFor(u64 needed) const {
    return (std::min)(std::bit_ceil(needed + needed / 4),
                      MeshFallbackBufferLimit(device.GetMaxStorageBufferRange()));
}

void MeshBuffers::ReadDemand(u64 frame) {
    for (MeshArena& arena : arenas) {
        if (arena.counted || !scheduler.IsFree(arena.tick)) {
            continue;
        }
        arena.counted = true;
        arena.counter.Invalidate();
        u32 words;
        std::memcpy(&words, arena.counter.Mapped().data(), sizeof(words));
        // A finished submission's counter holds the words its draws asked for, including those
        // that did not fit: grow later arenas to hold them.
        const u64 needed{u64{words} * 4};
        peak_demand = (std::max)(peak_demand, needed);
        const u64 size{ArenaSizeFor(needed)};
        if (frame >= arena_retry_frame && needed > arena_size && size > arena_size) {
            arena_size = size;
            LOG_INFO(Render_Vulkan, "Mesh emulation: a submission needed {} MiB of output, arenas "
                                    "grow to {} MiB",
                     needed >> 20, arena_size >> 20);
        }
        if (size >= arena_size) {
            peak_demand = 0;
            shrink_frame = frame + shrink_frames;
        }
    }
}

std::vector<MeshArena>::iterator MeshBuffers::FindIdleArena(u64 frame) {
    ReadDemand(frame);
    if (frame >= arena_retry_frame) {
        std::erase_if(arenas, [&](const MeshArena& arena) {
            return arena.counted && arena.size != arena_size;
        });
    }
    return std::ranges::find_if(arenas, &MeshArena::counted);
}

bool MeshBuffers::TryCreateArena(u64 size) {
    const auto make_buffer = [&](u64 bytes, MemoryUsage usage) {
        return memory_allocator.TryCreateBuffer(
            VkBufferCreateInfo{
                .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                .pNext = nullptr,
                .flags = 0,
                .size = bytes,
                .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
                .queueFamilyIndexCount = 0,
                .pQueueFamilyIndices = nullptr,
            },
            usage);
    };
    vk::Buffer buffer{make_buffer(size, MemoryUsage::DeviceLocal)};
    if (!buffer) {
        return false;
    }
    vk::Buffer counter{make_buffer(sizeof(u32), MemoryUsage::Download)};
    if (!counter) {
        return false;
    }
    arenas.push_back(MeshArena{
        .buffer = std::move(buffer),
        .counter = std::move(counter),
        .size = size,
    });
    return true;
}

void MeshBuffers::RecoverArena() {
    static std::atomic<u32> logged{};
    const u32 failures{logged.fetch_add(1, std::memory_order_relaxed)};
    if (failures == 0) {
        LogMemoryTrace(device);
    }
    staging_pool.ReleaseMemory();
    const size_t existing{arenas.size()};
    for (u64 size = arena_size; arenas.empty() && size >= MinArenaSize; size /= 2) {
        TryCreateArena(size);
    }
    if (failures < 32) {
        LOG_WARNING(Render_Vulkan,
                    "Mesh emulation: no memory for a {} MiB arena with {} in use; {}",
                    arena_size >> 20, existing,
                    existing != 0     ? "waiting for one of those"
                    : arenas.empty() ? "leaving its draws out"
                                     : fmt::format("using {} MiB", arenas.back().size >> 20));
    }
}

std::optional<StagingBufferRef> MeshBuffers::Request(size_t size, MemoryUsage usage, u64 frame) {
    if (frame >= staging_retry_frame) {
        refused_size = ~size_t{};
    }
    if (size >= refused_size) {
        return std::nullopt;
    }
    const auto ref{staging_pool.TryRequest(size, usage, true)};
    if (ref) {
        draw_buffers.push_back(*ref);
        return ref;
    }
    refused_size = size;
    staging_retry_frame = frame + RetryFrames;
    static std::atomic<u32> logged{};
    if (logged.fetch_add(1, std::memory_order_relaxed) < 32) {
        LOG_WARNING(Render_Vulkan,
                    "Mesh emulation: no memory for a {} byte buffer; leaving its draws out", size);
    }
    return std::nullopt;
}

void MeshBuffers::Release() {
    for (StagingBufferRef& ref : draw_buffers) {
        staging_pool.FreeDeferred(ref);
    }
    draw_buffers.clear();
    if (arena_used) {
        arena_used = false;
        arenas[current_arena].tick = scheduler.CurrentTick();
    }
}

} // namespace Vulkan
