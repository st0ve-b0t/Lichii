// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <bit>
#include <cstring>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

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

using VideoCore::Surface::PixelFormat;

constexpr u32 WIDTH = 24;
constexpr u32 HEIGHT = 10;

struct Harness {
    Harness()
        : allocator(*test.device), scheduler(*test.device, tracker),
          staging(*test.device, allocator, scheduler, nullptr, 8),
          descriptors(*test.device, scheduler),
          blit(*test.device, scheduler, tracker, descriptors), render_passes(*test.device),
          queue(*test.device, Vulkan::UpdateDescriptorQueue::COMPUTE_FRAME_PAYLOAD_SIZE),
          runtime(*test.device, scheduler, allocator, staging, blit, render_passes, descriptors,
                  queue) {}

    VideoCore::Tests::VulkanTestDevice test;
    Vulkan::MemoryAllocator allocator;
    Vulkan::StateTracker tracker;
    Vulkan::Scheduler scheduler;
    Vulkan::StagingBufferPool staging;
    Vulkan::DescriptorPool descriptors;
    Vulkan::BlitImageHelper blit;
    Vulkan::RenderPassCache render_passes;
    Vulkan::UpdateDescriptorQueue queue;
    Vulkan::TextureCacheRuntime runtime;
};

VideoCommon::ImageInfo Info(PixelFormat format, u32 layers) {
    VideoCommon::ImageInfo info;
    info.format = format;
    info.type = VideoCommon::ImageType::e2D;
    info.size = {WIDTH, HEIGHT, 1};
    info.resources = {1, static_cast<s32>(layers)};
    return info;
}

VkBufferImageCopy Region(VkDeviceSize offset, VkImageAspectFlags aspect, u32 layers) {
    return {
        .bufferOffset = offset,
        .bufferRowLength = 0,
        .bufferImageHeight = 0,
        .imageSubresource = {aspect, 0, 0, layers},
        .imageOffset = {0, 0, 0},
        .imageExtent = {WIDTH, HEIGHT, 1},
    };
}

void Barrier(Vulkan::vk::CommandBuffer cmdbuf, VkImage image, VkImageAspectFlags aspects,
             VkImageLayout old_layout) {
    cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                           0,
                           VkImageMemoryBarrier{
                               .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                               .pNext = nullptr,
                               .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
                               .dstAccessMask =
                                   VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
                               .oldLayout = old_layout,
                               .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .image = image,
                               .subresourceRange = {aspects, 0, 1, 0, VK_REMAINING_ARRAY_LAYERS},
                           });
}

/// Fills src's copy_aspect with `words`, reinterprets it as dst, and returns dst's copy_aspect.
std::vector<u32> Reinterpret(Harness& h, Vulkan::Image& src, VkImageAspectFlags src_aspect,
                             Vulkan::Image& dst, VkImageAspectFlags dst_aspect, u32 layers,
                             std::span<const u32> words, size_t result_words) {
    auto upload = h.staging.Request(words.size_bytes(), Vulkan::MemoryUsage::Upload);
    std::memcpy(upload.mapped_span.data(), words.data(), words.size_bytes());
    auto download =
        h.staging.Request(result_words * sizeof(u32), Vulkan::MemoryUsage::Download);
    h.scheduler.RequestOutsideRenderPassOperationContext();
    h.scheduler.Record([src_aspect, layers, buffer = upload.buffer,
                        offset = upload.offset, src_image = src.Handle(),
                        dst_image = dst.Handle(), src_aspects = src.AspectMask(),
                        dst_aspects = dst.AspectMask()](Vulkan::vk::CommandBuffer cmdbuf) {
        Barrier(cmdbuf, src_image, src_aspects, VK_IMAGE_LAYOUT_UNDEFINED);
        Barrier(cmdbuf, dst_image, dst_aspects, VK_IMAGE_LAYOUT_UNDEFINED);
        cmdbuf.CopyBufferToImage(buffer, src_image, VK_IMAGE_LAYOUT_GENERAL,
                                 Region(offset, src_aspect, layers));
        Barrier(cmdbuf, src_image, src_aspects, VK_IMAGE_LAYOUT_GENERAL);
    });

    const VideoCommon::SubresourceLayers subresource{
        .base_level = 0,
        .base_layer = 0,
        .num_layers = static_cast<s32>(layers),
    };
    const std::array copies{VideoCommon::ImageCopy{
        .src_subresource = subresource,
        .dst_subresource = subresource,
        .src_offset = {0, 0, 0},
        .dst_offset = {0, 0, 0},
        .extent = {WIDTH, HEIGHT, 1},
    }};
    h.runtime.ReinterpretImage(dst, src, copies);

    h.scheduler.RequestOutsideRenderPassOperationContext();
    h.scheduler.Record([dst_aspect, layers, buffer = download.buffer, offset = download.offset,
                        dst_image = dst.Handle(),
                        dst_aspects = dst.AspectMask()](Vulkan::vk::CommandBuffer cmdbuf) {
        Barrier(cmdbuf, dst_image, dst_aspects, VK_IMAGE_LAYOUT_GENERAL);
        cmdbuf.CopyImageToBuffer(dst_image, VK_IMAGE_LAYOUT_GENERAL, buffer,
                                 Region(offset, dst_aspect, layers));
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                               VkMemoryBarrier{
                                   .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                                   .pNext = nullptr,
                                   .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                                   .dstAccessMask = VK_ACCESS_HOST_READ_BIT,
                               });
    });
    h.scheduler.Finish();
    std::vector<u32> result(result_words);
    std::memcpy(result.data(), download.mapped_span.data(), result.size() * sizeof(u32));
    return result;
}

/// A different depth between 0 and 1 for every texel.
u32 TexelDepth(size_t texel) {
    return std::bit_cast<u32>(static_cast<f32>(texel + 1) / 1024.0f);
}

} // Anonymous namespace

TEST_CASE("Reinterpreting D32S8 keeps every depth at its texel",
          "[video_core][vulkan][texture_cache]") {
    const u32 layers = GENERATE(1U, 3U);
    CAPTURE(layers);
    Harness h;
    const size_t texels = size_t{WIDTH} * HEIGHT * layers;
    Vulkan::Image depth(h.runtime, Info(PixelFormat::D32_FLOAT_S8_UINT, layers), 0x100000, 0);
    Vulkan::Image color(h.runtime, Info(PixelFormat::R32G32_FLOAT, layers), 0x200000, 0);
    std::vector<u32> plane(texels);
    std::vector<u32> packed(texels * 2);
    for (size_t i = 0; i < texels; ++i) {
        plane[i] = TexelDepth(i);
        packed[i * 2] = TexelDepth(i);
    }
    SECTION("as a colour format of the same size") {
        CHECK(Reinterpret(h, depth, VK_IMAGE_ASPECT_DEPTH_BIT, color, VK_IMAGE_ASPECT_COLOR_BIT,
                          layers, plane, packed.size()) == packed);
    }
    SECTION("from a colour format of the same size") {
        CHECK(Reinterpret(h, color, VK_IMAGE_ASPECT_COLOR_BIT, depth, VK_IMAGE_ASPECT_DEPTH_BIT,
                          layers, packed, plane.size()) == plane);
    }
}
