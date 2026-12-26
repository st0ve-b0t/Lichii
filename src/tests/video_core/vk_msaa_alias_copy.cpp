// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cstring>
#include <memory>
#include <optional>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "video_core/texture_cache/image_base.h"
#include "video_core/texture_cache/util.h"

// Last: on Linux the Vulkan headers bring Xlib's macros, which break enumerators in the others.
#include "tests/video_core/vulkan_test_device.h"
#include "video_core/renderer_vulkan/blit_image.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_render_pass_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

namespace {

constexpr u32 Width = 64;
constexpr u32 TextureHeight = 60;
constexpr GPUVAddr Address = 0x100000;

// Made on the heap: Windows' main stack is 1 MiB.
struct Harness {
    /// Every texel of the grid of samples gets a value of its own.
    void Fill(Vulkan::Image& image, u32 first) {
        const auto copies = VideoCommon::FullDownloadCopies(image.info);
        REQUIRE(copies.size() == 1);
        const u32 texels = Width * image.info.size.height;
        const auto map = staging.Request(texels * sizeof(u32), Vulkan::MemoryUsage::Upload);
        std::vector<u32> data(texels);
        for (u32 i = 0; i < texels; ++i) {
            data[i] = first + i;
        }
        std::memcpy(map.mapped_span.data(), data.data(), texels * sizeof(u32));
        image.UploadMemory(map, copies);
    }

    std::vector<u32> Read(Vulkan::Image& image) {
        const auto copies = VideoCommon::FullDownloadCopies(image.info);
        std::vector<u32> data(Width * image.info.size.height);
        const auto map = staging.Request(data.size() * sizeof(u32), Vulkan::MemoryUsage::Download);
        image.DownloadMemory(map, copies);
        scheduler.Finish();
        std::memcpy(data.data(), map.mapped_span.data(), data.size() * sizeof(u32));
        return data;
    }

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

TEST_CASE("A multisampled target and a shorter texture of its samples hold the same texels",
          "[video_core][vulkan][msaa_alias]") {
    using namespace VideoCommon;
    const u32 samples = GENERATE(2u, 4u);
    const bool to_texture = GENERATE(true, false);
    CAPTURE(samples, to_texture);
    const auto h = std::make_unique<Harness>();
    // lavapipe has no 2 samples.
    if ((h->test.device->GetPhysical().GetProperties().limits.framebufferColorSampleCounts &
         samples) == 0) {
        SKIP("The device has no targets of this many samples");
    }

    ImageInfo target_info{};
    target_info.format = VideoCore::Surface::PixelFormat::A8B8G8R8_UNORM;
    target_info.type = ImageType::e2D;
    target_info.size = {Width, 64, 1};
    target_info.block = {0, 3, 0};
    target_info.num_samples = samples;
    ImageInfo texture_info = target_info;
    texture_info.size.height = TextureHeight;
    texture_info.num_samples = 1;
    Vulkan::Image target{h->runtime, target_info, Address, 0};
    Vulkan::Image texture{h->runtime, texture_info, Address, 0};
    REQUIRE_FALSE(target.OutOfMemory());
    REQUIRE_FALSE(texture.OutOfMemory());
    REQUIRE(AddImageAlias(target, texture, ImageId{1}, ImageId{2}));

    h->runtime.TransitionImageLayout(target);
    h->Fill(target, 0x10000000);
    h->Fill(texture, 0x20000000);
    Vulkan::Image& src = to_texture ? target : texture;
    Vulkan::Image& dst = to_texture ? texture : target;
    const auto before = h->Read(dst);
    const auto source = h->Read(src);
    REQUIRE(source.front() == (to_texture ? 0x10000000 : 0x20000000));
    REQUIRE(source.back() == source.front() + source.size() - 1);
    h->runtime.CopyImageMSAA(dst, src, dst.aliased_images.front().copies);

    const auto after = h->Read(dst);
    constexpr size_t shared = Width * TextureHeight;
    CHECK(std::ranges::equal(after.begin(), after.begin() + shared, source.begin(),
                             source.begin() + shared));
    CHECK(std::ranges::equal(after.begin() + shared, after.end(), before.begin() + shared,
                             before.end()));
}
