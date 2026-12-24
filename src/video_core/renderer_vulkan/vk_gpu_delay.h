// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>

#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;

/// EDEN_NX2_DELAY_GPU (video_core/nx2_delay_probe.h): keeps the host GPU busy at the end of each
/// submission by filling a buffer nothing reads. Timestamps around the fills tell how long they
/// took, and with that how large the next ones have to be. Not in that time: the barrier before
/// them, which lets nothing overlap the end of the submission, and what they evict from the GPU's
/// caches. The Vulkan worker's, once made.
class GpuDelay {
public:
    static constexpr VkDeviceSize BufferBytes = VkDeviceSize{64} << 20;
    static constexpr VkDeviceSize MinBytes = VkDeviceSize{64} << 10;

    explicit GpuDelay(const Device& device, MemoryAllocator& allocator);

    /// While the switch is on. Outside a render pass, with nothing after it in the submission.
    /// `tick`: the submission's; `passed`: the last one the host GPU is known to have finished.
    void Record(vk::CommandBuffer cmdbuf, u64 tick, u64 passed);

    /// The last submission that uses its objects, 0 for none.
    [[nodiscard]] u64 LastTick() const {
        return last_tick;
    }

    /// How much to fill for `target_ns` when `bytes` took `took_ns`: at most four times more or
    /// less than before, in whole words.
    [[nodiscard]] static VkDeviceSize NextBytes(VkDeviceSize bytes, double took_ns,
                                                double target_ns);

private:
    /// More submissions than are ever on their way at once. One that finds none free is not
    /// delayed.
    static constexpr u32 Slots = 256;

    /// Reads the timestamps of the submissions up to `passed`. Those of later ones may still be
    /// what the slot's submission before wrote.
    void Collect(u64 passed);

    struct Fill {
        VkDeviceSize bytes;
        u64 tick;
    };

    const Device& device;
    vk::Buffer buffer;
    vk::QueryPool queries;
    u64 timestamp_mask;
    double ns_per_tick;
    VkDeviceSize bytes{VkDeviceSize{4} << 20};
    std::array<Fill, Slots> fills{};
    u32 recorded{}; ///< Fills so far
    u32 collected{};
    u64 last_tick{};
};

} // namespace Vulkan
