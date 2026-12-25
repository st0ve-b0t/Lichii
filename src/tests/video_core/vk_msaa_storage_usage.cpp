// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/vk_state_tracker.h"

#include "tests/video_core/vulkan_test_device.h"
#include "video_core/renderer_vulkan/blit_image.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_render_pass_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

namespace {

// A 2D A8B8G8R8 render target of `samples` samples: its guest format has compatible view
// formats, so its image is mutable, and some of them support storage.
VideoCommon::ImageInfo RenderTarget(u32 samples) {
    VideoCommon::ImageInfo info;
    info.format = VideoCore::Surface::PixelFormat::A8B8G8R8_UNORM;
    info.type = VideoCommon::ImageType::e2D;
    info.size = {64, 64, 1};
    info.resources = {1, 1};
    info.num_samples = samples;
    return info;
}

} // Anonymous namespace

TEST_CASE("A multisampled mutable image has storage usage only where the device stores to it",
          "[video_core][vulkan][texture_cache][msaa_storage_usage]") {
    VideoCore::Tests::VulkanTestDevice test;
    auto& device = *test.device;
    Vulkan::MemoryAllocator allocator(device);
    Vulkan::StateTracker tracker;
    Vulkan::Scheduler scheduler(device, tracker);
    Vulkan::StagingBufferPool staging(device, allocator, scheduler, nullptr, 8);
    Vulkan::DescriptorPool descriptors(device, scheduler);
    Vulkan::BlitImageHelper blit(device, scheduler, tracker, descriptors);
    Vulkan::RenderPassCache render_passes(device);
    Vulkan::UpdateDescriptorQueue queue(device,
                                        Vulkan::UpdateDescriptorQueue::COMPUTE_FRAME_PAYLOAD_SIZE);
    Vulkan::TextureCacheRuntime runtime(device, scheduler, allocator, staging, blit, render_passes,
                                        descriptors, queue);
    if (runtime.ViewFormats(VideoCore::Surface::PixelFormat::A8B8G8R8_UNORM).size() <= 1) {
        SKIP("Images of this format are not mutable on this device");
    }

    // Single-sampled, the image keeps the storage usage its storage-capable view formats give it.
    Vulkan::Image single(runtime, RenderTarget(1), 0x100000, 0);
    REQUIRE_FALSE(single.OutOfMemory());
    CHECK((single.UsageFlags() & VK_IMAGE_USAGE_STORAGE_BIT) != 0);

    // Multisampled, it has storage usage only with shaderStorageImageMultisample: without it the
    // usage is invalid (VUID-VkImageCreateInfo-usage-00968).
    Vulkan::Image multi(runtime, RenderTarget(4), 0x200000, 0);
    REQUIRE_FALSE(multi.OutOfMemory());
    const bool storage = (multi.UsageFlags() & VK_IMAGE_USAGE_STORAGE_BIT) != 0;
    INFO("shaderStorageImageMultisample: " << device.IsStorageImageMultisampleSupported());
    CHECK(storage == device.IsStorageImageMultisampleSupported());
}
