// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <bit>
#include <cstring>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "video_core/renderer_vulkan/vk_state_tracker.h"

#include "common/settings.h"
#include "video_core/renderer_vulkan/blit_image.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_render_pass_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "tests/video_core/vulkan_test_device.h"

namespace {

using VideoCore::Surface::PixelFormat;

struct ResolutionGuard {
    explicit ResolutionGuard(Settings::ResolutionSetup setup)
        : previous{Settings::values.resolution_setup.GetValue()} {
        Settings::values.resolution_setup.SetValue(setup);
        Settings::values.UpdateRescalingInfo(0);
    }
    ~ResolutionGuard() {
        Settings::values.resolution_setup.SetValue(previous);
        Settings::values.UpdateRescalingInfo(0);
    }
    Settings::ResolutionSetup previous;
};

/// A device, with the depth formats of AMD's drivers if asked: no 24-bit depth, and no blits into
/// D32S8, so depth with stencil is scaled with a draw.
struct RescaleDevice : VideoCore::Tests::VulkanTestDevice {
    explicit RescaleDevice(bool amd_depth) {
        if (!amd_depth) {
            return;
        }
        static PFN_vkGetPhysicalDeviceFormatProperties original;
        const VkPhysicalDevice physical = device->GetPhysical();
        device.reset();
        original = dld.vkGetPhysicalDeviceFormatProperties;
        dld.vkGetPhysicalDeviceFormatProperties = [](VkPhysicalDevice gpu, VkFormat format,
                                                     VkFormatProperties* properties) {
            original(gpu, format, properties);
            if (format == VK_FORMAT_D24_UNORM_S8_UINT || format == VK_FORMAT_X8_D24_UNORM_PACK32) {
                *properties = {};
            } else if (format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
                properties->optimalTilingFeatures &=
                    ~VkFormatFeatureFlags{VK_FORMAT_FEATURE_BLIT_DST_BIT};
            }
        };
        device.emplace(**instance, Vulkan::vk::PhysicalDevice(physical, dld), VK_NULL_HANDLE, dld);
        REQUIRE_FALSE(device->SupportsD24DepthBuffer());
        REQUIRE_FALSE(device->IsBlitDepth32Stencil8Supported());
    }
};

struct Harness {
    explicit Harness(bool amd_depth) : test{amd_depth} {}

    RescaleDevice test;
    Vulkan::MemoryAllocator allocator{*test.device};
    Vulkan::StateTracker tracker;
    Vulkan::Scheduler scheduler{*test.device, tracker};
    Vulkan::StagingBufferPool staging{*test.device, allocator, scheduler, nullptr, 8};
    Vulkan::DescriptorPool descriptors{*test.device, scheduler};
    Vulkan::BlitImageHelper blit{*test.device, scheduler, tracker, descriptors};
    Vulkan::RenderPassCache render_passes{*test.device};
    Vulkan::UpdateDescriptorQueue queue{*test.device,
                                        Vulkan::UpdateDescriptorQueue::COMPUTE_FRAME_PAYLOAD_SIZE};
    Vulkan::TextureCacheRuntime runtime{*test.device, scheduler,     allocator,   staging,
                                        blit,         render_passes, descriptors, queue};
};

constexpr u32 Width = 64;
constexpr u32 Height = 32;
constexpr size_t Bytes = size_t{Width} * Height * sizeof(u32);
constexpr VideoCommon::BufferImageCopy WholeImage{
    .buffer_offset = 0,
    .buffer_size = Bytes,
    .buffer_row_length = Width,
    .buffer_image_height = Height,
    .image_subresource = {0, 0, 1},
    .image_offset = {0, 0, 0},
    .image_extent = {Width, Height, 1},
};

VideoCommon::ImageInfo Info(PixelFormat format, u32 samples) {
    VideoCommon::ImageInfo info;
    info.format = format;
    info.type = VideoCommon::ImageType::e2D;
    info.size = {Width, Height, 1};
    info.resources = {1, 1};
    info.num_samples = samples;
    return info;
}

std::vector<u32> Read(Harness& h, Vulkan::Image& image) {
    const VkBufferCreateInfo ci{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .flags = 0,
        .size = Bytes,
        .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                 VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    Vulkan::vk::Buffer download = h.allocator.CreateBuffer(ci, Vulkan::MemoryUsage::Download);
    std::ranges::fill(download.Mapped().first(Bytes), u8{0});
    download.Flush();
    image.DownloadMemory(*download, 0, std::span{&WholeImage, 1});
    h.scheduler.Finish();
    download.Invalidate();
    std::vector<u32> texels(size_t{Width} * Height);
    std::memcpy(texels.data(), download.Mapped().data(), Bytes);
    return texels;
}

} // Anonymous namespace

// Metroid Prime 4's scan visor reads its D24S8 pick target back while it renders at a higher
// resolution, so the scaled-down copy must hold what was drawn at the scaled size. AMD's driver
// has no blit destination for D32_SFLOAT_S8_UINT, which takes the shader path (#3222).
TEST_CASE("A rescaled D24S8 image reads back what was drawn at the scaled size",
          "[video_core][vulkan][rescale]") {
    const bool amd_depth = GENERATE(false, true);
    CAPTURE(amd_depth);
    const ResolutionGuard resolution{Settings::ResolutionSetup::Res2X};
    Harness h{amd_depth};
    if (amd_depth && !h.test.device->IsExtShaderStencilExportSupported()) {
        return; // The draw can't write stencil.
    }
    Vulkan::Image image(h.runtime, Info(PixelFormat::S8_UINT_D24_UNORM, 1), 0x10000000, 0);
    h.runtime.TransitionImageLayout(image);
    REQUIRE(image.ScaleUp(true));

    // The guest draws into the scaled image, after ScaleUp filled it: depth 0.75 (0xBFFFFF in
    // D24) and stencil 0x5A.
    h.scheduler.RequestOutsideRenderPassOperationContext();
    h.scheduler.Record([target = image.Handle()](Vulkan::vk::CommandBuffer cmdbuf) {
        const VkImageSubresourceRange range{
            .aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
            .baseMipLevel = 0,
            .levelCount = 1,
            .baseArrayLayer = 0,
            .layerCount = 1,
        };
        VkImageMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_GENERAL,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = target,
            .subresourceRange = range,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, 0, barrier);
        cmdbuf.ClearDepthStencilImage(target, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                      VkClearDepthStencilValue{0.75f, 0x5a}, range);
        barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, barrier);
    });

    const std::vector<u32> words = Read(h, image);
    constexpr u32 expected = (0xbfffffU << 8) | 0x5aU;
    const auto wrong = std::ranges::count_if(words, [](u32 word) { return word != expected; });
    UNSCOPED_INFO("first word " << std::hex << words.front());
    CHECK(wrong == 0);
}

// The Duskbloods' half-size depth was replaced by its own top left quarter, twice as large and in
// squares, each time it was scaled up on RADV (#3478).
TEST_CASE("Scaling an image up and down carries its contents both ways",
          "[video_core][vulkan][rescale]") {
    const auto format = GENERATE(PixelFormat::A8B8G8R8_UNORM, PixelFormat::D32_FLOAT,
                                 PixelFormat::S8_UINT_D24_UNORM);
    const u32 samples = GENERATE(1U, 4U);
    const bool amd_depth = GENERATE(false, true);
    const auto setup = GENERATE(Settings::ResolutionSetup::Res3_2X,
                                Settings::ResolutionSetup::Res2X, Settings::ResolutionSetup::Res3X);
    const bool is_color = format == PixelFormat::A8B8G8R8_UNORM;
    if (is_color && (samples == 1 || amd_depth)) {
        return; // One sample is scaled with a linear filter, which doesn't return the same texels.
    }
    CAPTURE(static_cast<int>(format), samples, amd_depth, static_cast<int>(setup));
    const ResolutionGuard resolution{setup};
    Harness h{amd_depth};
    if (samples == 1 && format == PixelFormat::S8_UINT_D24_UNORM &&
        h.test.device->SupportsD24DepthBuffer()) {
        return; // The driver's own blit, which may round a D24 depth.
    }
    if (format == PixelFormat::S8_UINT_D24_UNORM &&
        !h.test.device->IsExtShaderStencilExportSupported()) {
        return; // The draw can't write stencil.
    }
    Vulkan::Image image(h.runtime, Info(format, samples), 0x10000000, 0);
    h.runtime.TransitionImageLayout(image);
    std::vector<u32> pattern(size_t{Width} * Height);
    for (u32 i = 0; i < pattern.size(); ++i) {
        const u32 value = 0x010203 * (i % 61 + 1); // Low enough for D24 to survive float32
        pattern[i] = format == PixelFormat::D32_FLOAT
                         ? std::bit_cast<u32>(static_cast<f32>(i + 1) / 4096.0f)
                     : is_color ? value | 0xff000000
                                : (value << 8) | (i % 249 + 1);
    }
    const Vulkan::StagingBufferRef upload = h.staging.Request(Bytes, Vulkan::MemoryUsage::Upload);
    std::memcpy(upload.mapped_span.data(), pattern.data(), Bytes);
    image.UploadMemory(upload, std::span{&WholeImage, 1});

    const std::vector<u32> before = Read(h, image);
    REQUIRE(std::ranges::count(before, before.front()) < std::ssize(before));

    const VkImage original = image.Handle();
    REQUIRE(image.ScaleUp());
    REQUIRE(image.Handle() != original);
    // What is left in the original must not be what comes back.
    h.scheduler.RequestOutsideRenderPassOperationContext();
    h.scheduler.Record([original, is_color, format](Vulkan::vk::CommandBuffer cmdbuf) {
        const VkImageAspectFlags aspect =
            is_color ? VkImageAspectFlags{VK_IMAGE_ASPECT_COLOR_BIT}
                     : VkImageAspectFlags{VK_IMAGE_ASPECT_DEPTH_BIT} |
                           (format == PixelFormat::S8_UINT_D24_UNORM
                                ? VkImageAspectFlags{VK_IMAGE_ASPECT_STENCIL_BIT}
                                : VkImageAspectFlags{});
        const VkImageSubresourceRange range{aspect, 0, 1, 0, 1};
        const VkMemoryBarrier barrier{
            .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            .pNext = nullptr,
            .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
        };
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, barrier);
        if (is_color) {
            cmdbuf.ClearColorImage(original, VK_IMAGE_LAYOUT_GENERAL, VkClearColorValue{}, range);
        } else {
            cmdbuf.ClearDepthStencilImage(original, VK_IMAGE_LAYOUT_GENERAL,
                                          VkClearDepthStencilValue{}, range);
        }
        cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                               VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, barrier);
    });

    // Not compared as a whole: a failure would print every texel.
    const std::vector<u32> after = Read(h, image);
    CHECK(std::ranges::equal(before, after));
}
