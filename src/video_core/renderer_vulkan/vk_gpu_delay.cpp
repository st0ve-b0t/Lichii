// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>

#include "video_core/nx2_delay_probe.h"
#include "video_core/renderer_vulkan/vk_gpu_delay.h"
#include "video_core/vulkan_common/vulkan_device.h"

namespace Vulkan {

namespace {

namespace Probe = VideoCommon::DelayProbe;

constexpr double TargetNs = Probe::DelayNs[static_cast<size_t>(Probe::Place::Gpu)];

constexpr VkMemoryBarrier FullBarrier{
    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
    .pNext = nullptr,
    .srcAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
    .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
};

} // Anonymous namespace

GpuDelay::GpuDelay(const Device& device_, MemoryAllocator& allocator) : device{device_} {
    const auto physical = device.GetPhysical();
    const u32 bits =
        physical.GetQueueFamilyProperties().at(device.GetGraphicsFamily()).timestampValidBits;
    timestamp_mask = bits == 0 ? 0 : ~u64{0} >> (64 - std::min(bits, 64U));
    ns_per_tick = physical.GetProperties().limits.timestampPeriod;
    buffer = allocator.CreateBuffer(
        {
            .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .pNext = nullptr,
            .flags = 0,
            .size = BufferBytes,
            .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
            .queueFamilyIndexCount = 0,
            .pQueueFamilyIndices = nullptr,
        },
        MemoryUsage::DeviceLocal);
    queries = device.GetLogical().CreateQueryPool({
        .sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .queryType = VK_QUERY_TYPE_TIMESTAMP,
        .queryCount = Slots * 2,
        .pipelineStatistics = 0,
    });
}

VkDeviceSize GpuDelay::NextBytes(VkDeviceSize bytes, double took_ns, double target_ns) {
    const double factor = took_ns > 0.0 ? std::clamp(target_ns / took_ns, 0.25, 4.0) : 4.0;
    const auto next = static_cast<VkDeviceSize>(static_cast<double>(bytes) * factor);
    return std::clamp(next, MinBytes, BufferBytes) & ~VkDeviceSize{3};
}

void GpuDelay::Collect(u64 passed) {
    while (collected != recorded && fills[collected % Slots].tick <= passed) {
        const u32 slot = collected % Slots;
        std::array<u64, 2> stamps{};
        if (device.GetLogical().GetQueryResults(*queries, slot * 2, 2, sizeof(stamps),
                                                stamps.data(), sizeof(u64),
                                                VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) {
            return;
        }
        ++collected;
        const double took_ns =
            static_cast<double>((stamps[1] - stamps[0]) & timestamp_mask) * ns_per_tick;
        Probe::Add(Probe::Place::Gpu, static_cast<u64>(took_ns));
        // Half way: one fill among other work of the GPU can take far longer than the rest.
        bytes = (bytes + NextBytes(fills[slot].bytes, took_ns, TargetNs)) / 2 & ~VkDeviceSize{3};
    }
}

void GpuDelay::Record(vk::CommandBuffer cmdbuf, u64 tick, u64 passed) {
    if (!Probe::Switch<Probe::Place::Gpu>().On() || timestamp_mask == 0) {
        return;
    }
    Collect(passed);
    if (recorded - collected == Slots) {
        return;
    }
    const u32 slot = recorded++ % Slots;
    fills[slot] = {bytes, tick};
    last_tick = tick;
    cmdbuf.ResetQueryPool(*queries, slot * 2, 2);
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                           0, FullBarrier);
    cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, *queries, slot * 2);
    cmdbuf.FillBuffer(*buffer, 0, bytes, slot);
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                           FullBarrier);
    cmdbuf.WriteTimestamp(VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, *queries, slot * 2 + 1);
}

} // namespace Vulkan
