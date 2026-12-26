// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <optional>
#include <vector>

#include <boost/container/small_vector.hpp>

#include "common/common_types.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class MemoryAllocator;
class Scheduler;

/// Mesh emulation with a task program: the output arena every task draw of a submission
/// allocates its mesh workgroups from, and its host-visible counter of allocated words.
struct MeshArena {
    vk::Buffer buffer;
    vk::Buffer counter;
    u64 size{};
    u64 tick{};
    u64 frame{};    ///< of its last draw
    bool counted{}; ///< the counter of its last submission was read
};

/// The buffers emulated mesh draws write their output and task data to.
class MeshBuffers {
public:
    explicit MeshBuffers(const Device& device, MemoryAllocator& memory_allocator,
                         Scheduler& scheduler, StagingBufferPool& staging_pool);

    /// Frees the arenas no draw needed for a while, and lets the next ones be smaller again after a
    /// while without a submission that needs the larger size.
    void TickFrame(u64 frame);

    /// The current submission's arena, after its counter is reset. With a sixth of the device's
    /// memory in arenas, or without memory for another one, one of an earlier submission once the
    /// GPU is done with it, or a smaller one. Null when there is none of those either: the draw is
    /// left out.
    const MeshArena* AcquireArena(u64 frame);

    /// A staging buffer for the draw being prepared. Nothing when there is no memory for it, nor for
    /// one as large in the next frames: the draw is left out.
    std::optional<StagingBufferRef> Request(size_t size, MemoryUsage usage, u64 frame);

    /// Gives back what the draw held, once its commands are recorded.
    void Release();

private:
    static constexpr u64 DefaultArenaSize = 64ULL << 20;

    /// The arena size for a submission that needs that much, with room to spare.
    u64 ArenaSizeFor(u64 needed) const;

    /// Reads the counters of the arenas the GPU is done with.
    void ReadDemand(u64 frame);

    /// An arena the GPU is done with, after those of an outdated size are freed.
    std::vector<MeshArena>::iterator FindIdleArena(u64 frame);

    bool TryCreateArena(u64 size);

    /// After a refused arena: frees what can be freed, then makes the largest arena there is memory
    /// for, unless an earlier submission's can be reused.
    void RecoverArena();

    const Device& device;
    MemoryAllocator& memory_allocator;
    Scheduler& scheduler;
    StagingBufferPool& staging_pool;

    std::vector<MeshArena> arenas;
    size_t current_arena{~size_t{}};
    u64 arena_size{DefaultArenaSize};
    u64 arena_retry_frame{};
    u64 peak_demand{}; ///< of the submissions since the last that needed the arena size
    u64 shrink_frame{};
    u64 shrink_frames{600}; ///< doubled each time: the next larger submission is cut off
    size_t most_arenas{1};
    size_t refused_size{~size_t{}}; ///< of a staging buffer, until staging_retry_frame
    u64 staging_retry_frame{};
    /// The draw's staging buffers, held until its commands are recorded. Configure can submit (an
    /// ASTC decode, a full descriptor buffer ring), so the tick when they were requested may be
    /// older than the submission that writes them.
    boost::container::small_vector<StagingBufferRef, 4> draw_buffers;
    bool arena_used{};
};

} // namespace Vulkan
