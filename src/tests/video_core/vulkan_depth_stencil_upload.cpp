// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstring>
#include <memory>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/vk_state_tracker.h"

#include "tests/video_core/vulkan_test_device.h"
#include "video_core/renderer_vulkan/blit_image.h"
#include "video_core/renderer_vulkan/maxwell_to_vk.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_render_pass_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

namespace {

using VideoCore::Surface::PixelFormat;

// Made on the heap: Windows' main stack is 1 MiB.
struct UploadHarness {
    VideoCore::Tests::VulkanTestDevice test;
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

} // Anonymous namespace

// A depth buffer the guest wrote back and the host reads again (written back by the collector, or
// read by a DMA copy into another image) must come back as the same packed words: every D24 code
// and stencil value, in both guest byte orders, on D24S8 hosts and D32S8 ones (AMD).
TEST_CASE("Packed D24S8 words survive an upload and a download", "[video_core][vulkan][d24s8]") {
    const auto h = std::make_unique<UploadHarness>();
    const Vulkan::Device& device = *h->test.device;
    const VkFormat host = Vulkan::MaxwellToVK::SurfaceFormat(device, Vulkan::FormatType::Optimal,
                                                             false, PixelFormat::S8_UINT_D24_UNORM)
                              .format;
    if (host != VK_FORMAT_D24_UNORM_S8_UINT && host != VK_FORMAT_D32_SFLOAT_S8_UINT) {
        SKIP("No D24S8 or D32S8 depth buffers");
    }

    // 4096x4096 holds every D24 code once.
    constexpr u32 width = 4096;
    constexpr u32 height = 4096;
    constexpr size_t texels = size_t{width} * height;
    constexpr size_t bytes = texels * 4;
    const VideoCommon::BufferImageCopy copy{
        .buffer_offset = 0,
        .buffer_size = bytes,
        .buffer_row_length = width,
        .buffer_image_height = height,
        .image_subresource = {0, 0, 1},
        .image_offset = {0, 0, 0},
        .image_extent = {width, height, 1},
    };
    for (const PixelFormat format :
         {PixelFormat::S8_UINT_D24_UNORM, PixelFormat::D24_UNORM_S8_UINT}) {
        const bool stencil_low = format == PixelFormat::S8_UINT_D24_UNORM;
        std::vector<u32> words(texels);
        for (u32 i = 0; i < texels; ++i) {
            const u32 depth = i;
            const u32 stencil = (i * 37 + (i >> 12)) & 0xff;
            words[i] = stencil_low ? (depth << 8) | stencil : depth | (stencil << 24);
        }

        VideoCommon::ImageInfo info;
        info.format = format;
        info.type = VideoCommon::ImageType::e2D;
        info.size = {width, height, 1};
        info.resources = {1, 1};
        const auto image = std::make_unique<Vulkan::Image>(h->runtime, info, 0x10000000, 0);

        const auto upload = h->staging.Request(bytes, Vulkan::MemoryUsage::Upload);
        std::memcpy(upload.mapped_span.data(), words.data(), bytes);
        image->UploadMemory(upload, std::span{&copy, 1});
        const auto download = h->staging.Request(bytes, Vulkan::MemoryUsage::Download);
        image->DownloadMemory(download.buffer, download.offset, std::span{&copy, 1});
        h->scheduler.Finish();

        std::vector<u32> read(texels);
        std::memcpy(read.data(), download.mapped_span.data(), bytes);
        size_t wrong = 0;
        for (size_t i = 0; i < texels; ++i) {
            if (read[i] != words[i]) {
                if (wrong++ == 0) {
                    UNSCOPED_INFO("texel " << i << std::hex << " wrote " << words[i] << ", read "
                                           << read[i]);
                }
            }
        }
        INFO("format " << static_cast<int>(format));
        CHECK(wrong == 0);
    }
}
