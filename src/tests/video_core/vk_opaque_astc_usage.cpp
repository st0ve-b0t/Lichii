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

TEST_CASE("Opaque ASTC kept as BC1 is not created for storage",
          "[video_core][vulkan][texture_cache][astc_bc1_usage]") {
    VideoCore::Tests::VulkanTestDevice test;
    auto& device = *test.device;
    if (!device.IsFormatSupported(VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
                                  VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT,
                                  Vulkan::FormatType::Optimal)) {
        SKIP("No BC1 images on this device");
    }
    if (device.IsFormatSupported(VK_FORMAT_BC1_RGBA_UNORM_BLOCK,
                                 VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT,
                                 Vulkan::FormatType::Optimal)) {
        SKIP("BC1 supports storage on this device");
    }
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

    VideoCommon::ImageInfo info;
    info.type = VideoCommon::ImageType::e2D;
    info.size = {64, 64, 1};
    info.resources = {1, 1};
    info.layer_stride = (64 / 4) * (64 / 4) * 16;
    info.astc_opaque = true;
    for (const auto format : {VideoCore::Surface::PixelFormat::ASTC_2D_4X4_UNORM,
                              VideoCore::Surface::PixelFormat::ASTC_2D_4X4_SRGB}) {
        info.format = format;
        Vulkan::Image image(runtime, info, 0x100000, 0);
        REQUIRE_FALSE(image.OutOfMemory());
        CHECK((image.UsageFlags() & VK_IMAGE_USAGE_STORAGE_BIT) == 0);
        CHECK((image.UsageFlags() & VK_IMAGE_USAGE_SAMPLED_BIT) != 0);
        CHECK((image.UsageFlags() & VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0);
    }
}
