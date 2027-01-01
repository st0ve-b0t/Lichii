// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "common/scope_exit.h"
#include "common/settings.h"
#include "video_core/texture_cache/util.h"

// Last: on Linux the Vulkan headers bring Xlib's macros, which break enumerators in the others.
#include "tests/video_core/vulkan_test_device.h"
#include "video_core/renderer_vulkan/blit_image.h"
#include "video_core/renderer_vulkan/maxwell_to_vk.h"
#include "video_core/renderer_vulkan/vk_compute_pass.h"
#include "video_core/renderer_vulkan/vk_depth_stencil_download.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_render_pass_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

namespace {

using VideoCore::Surface::PixelFormat;

constexpr u32 Width = 20;
constexpr u32 Height = 12;

struct Texel {
    u32 depth; ///< The bits of the float for D32, the 24-bit code for D24
    u8 stencil;

    bool operator==(const Texel&) const = default;
};

constexpr VkMemoryBarrier AllBarrier{
    .sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
    .pNext = nullptr,
    .srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT,
    .dstAccessMask = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT,
};

// While set, the device has no memory for new buffers.
std::atomic<bool> no_memory{};
std::atomic<u32> refusals{};
PFN_vkGetDeviceProcAddr get_device_proc_addr{};
PFN_vkCreateBuffer create_buffer{};
// Where a download goes, the copies into it, and the barriers after the last one that let the host
// read what was written before them.
std::atomic<VkBuffer> download_buffer{};
std::atomic<u32> download_copies{};
std::atomic<u32> host_read_barriers{};
PFN_vkCmdPipelineBarrier pipeline_barrier{};
PFN_vkCmdCopyBuffer copy_buffer{};
PFN_vkCmdCopyImageToBuffer copy_image_to_buffer{};

void NoteCopy(VkBuffer destination) {
    if (destination == download_buffer) {
        ++download_copies;
        host_read_barriers = 0;
    }
}

VKAPI_ATTR void VKAPI_CALL CmdCopyBuffer(VkCommandBuffer cmdbuf, VkBuffer src, VkBuffer dst,
                                         u32 num_regions, const VkBufferCopy* regions) {
    NoteCopy(dst);
    copy_buffer(cmdbuf, src, dst, num_regions, regions);
}

VKAPI_ATTR void VKAPI_CALL CmdCopyImageToBuffer(VkCommandBuffer cmdbuf, VkImage src,
                                                VkImageLayout layout, VkBuffer dst,
                                                u32 num_regions,
                                                const VkBufferImageCopy* regions) {
    NoteCopy(dst);
    copy_image_to_buffer(cmdbuf, src, layout, dst, num_regions, regions);
}

VKAPI_ATTR VkResult VKAPI_CALL CreateBuffer(VkDevice device, const VkBufferCreateInfo* info,
                                            const VkAllocationCallbacks* callbacks,
                                            VkBuffer* buffer) {
    if (no_memory) {
        ++refusals;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    return create_buffer(device, info, callbacks, buffer);
}

VKAPI_ATTR void VKAPI_CALL CmdPipelineBarrier(
    VkCommandBuffer cmdbuf, VkPipelineStageFlags src_stages, VkPipelineStageFlags dst_stages,
    VkDependencyFlags flags, u32 num_memory, const VkMemoryBarrier* memory, u32 num_buffers,
    const VkBufferMemoryBarrier* buffers, u32 num_images, const VkImageMemoryBarrier* images) {
    if ((src_stages & VK_PIPELINE_STAGE_TRANSFER_BIT) != 0 &&
        (dst_stages & VK_PIPELINE_STAGE_HOST_BIT) != 0 &&
        std::ranges::any_of(std::span{memory, num_memory}, [](const VkMemoryBarrier& barrier) {
            return (barrier.dstAccessMask & VK_ACCESS_HOST_READ_BIT) != 0;
        })) {
        ++host_read_barriers;
    }
    pipeline_barrier(cmdbuf, src_stages, dst_stages, flags, num_memory, memory, num_buffers,
                     buffers, num_images, images);
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetDeviceProcAddr(VkDevice device, const char* name) {
    // Without these every barrier goes through vkCmdPipelineBarrier.
    if (std::strcmp(name, "vkCmdPipelineBarrier2") == 0 ||
        std::strcmp(name, "vkCmdPipelineBarrier2KHR") == 0) {
        return nullptr;
    }
    const PFN_vkVoidFunction function = get_device_proc_addr(device, name);
    if (std::strcmp(name, "vkCreateBuffer") == 0) {
        create_buffer = reinterpret_cast<PFN_vkCreateBuffer>(function);
        return reinterpret_cast<PFN_vkVoidFunction>(&CreateBuffer);
    }
    if (std::strcmp(name, "vkCmdPipelineBarrier") == 0) {
        pipeline_barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(function);
        return reinterpret_cast<PFN_vkVoidFunction>(&CmdPipelineBarrier);
    }
    if (std::strcmp(name, "vkCmdCopyBuffer") == 0) {
        copy_buffer = reinterpret_cast<PFN_vkCmdCopyBuffer>(function);
        return reinterpret_cast<PFN_vkVoidFunction>(&CmdCopyBuffer);
    }
    if (std::strcmp(name, "vkCmdCopyImageToBuffer") == 0) {
        copy_image_to_buffer = reinterpret_cast<PFN_vkCmdCopyImageToBuffer>(function);
        return reinterpret_cast<PFN_vkVoidFunction>(&CmdCopyImageToBuffer);
    }
    return function;
}

// The memory allocator takes the device's functions when the device is made: this one's are the
// functions above.
struct TestDevice : VideoCore::Tests::VulkanTestDevice {
    TestDevice() {
        const VkPhysicalDevice physical = device->GetPhysical();
        get_device_proc_addr = dld.vkGetDeviceProcAddr;
        watched.vkGetDeviceProcAddr = &GetDeviceProcAddr;
        device.emplace(**instance, Vulkan::vk::PhysicalDevice(physical, watched), VK_NULL_HANDLE,
                       watched);
    }
    ~TestDevice() {
        no_memory = false;
        device.reset();
    }
    Vulkan::vk::InstanceDispatch watched{dld};
};

// Runs `func` with no memory for its scratch buffer, or with it.
template <typename Func>
void Transfer(bool without_memory, Func&& func) {
    refusals = 0;
    no_memory = without_memory;
    func();
    no_memory = false;
    CHECK((refusals != 0) == without_memory);
}

// Made on the heap: Windows' main stack is 1 MiB.
struct Harness {
    explicit Harness(PixelFormat format_, u32 layers_) : format{format_}, layers{layers_} {
        info.format = format;
        info.type = VideoCommon::ImageType::e2D;
        info.size = {Width, Height, 1};
        info.resources = {1, static_cast<s32>(layers)};
        image.emplace(runtime, info, 0x100000, 0);
        REQUIRE_FALSE(image->OutOfMemory());
        const VkFormat host = Vulkan::MaxwellToVK::SurfaceFormat(
                                  *test.device, Vulkan::FormatType::Optimal, false, format)
                                  .format;
        float_host = host == VK_FORMAT_D32_SFLOAT_S8_UINT;
        if (!float_host && host != VK_FORMAT_D24_UNORM_S8_UINT) {
            SKIP("No D24S8 or D32S8 depth buffers");
        }
        for (u32 i = 0; i < Texels(); ++i) {
            // Every power of two is among the 24-bit codes: their floats are the hardest to round.
            const u32 code = i < 24 ? 1u << i : (i + 1) * 0x3001;
            const u32 depth =
                Wide() ? std::bit_cast<u32>(static_cast<float>(i + 1) / 1024.0f) : code;
            expected.push_back({depth, static_cast<u8>(i * 7 + 3)});
        }
    }

    u32 Texels() const {
        return Width * Height * layers;
    }
    /// Whether a guest texel has 8 bytes: a float, then the stencil in the low byte of a word.
    bool Wide() const {
        return format == PixelFormat::D32_FLOAT_S8_UINT;
    }

    // One aspect of the image, tightly packed at `offset` of a buffer.
    VkBufferImageCopy Plane(VkImageAspectFlags aspect, VkDeviceSize offset) const {
        return {
            .bufferOffset = offset,
            .bufferRowLength = 0,
            .bufferImageHeight = 0,
            .imageSubresource = {aspect, 0, 0, layers},
            .imageOffset = {},
            .imageExtent = {Width, Height, 1},
        };
    }

    u32 HostDepth(const Texel& texel) const {
        return Wide() || !float_host
                   ? texel.depth
                   : std::bit_cast<u32>(
                         static_cast<float>(static_cast<double>(texel.depth) / 0xFFFFFF));
    }

    // The expected texels as the host's image holds them.
    std::vector<Texel> HostTexels() const {
        auto texels = expected;
        for (Texel& texel : texels) {
            texel.depth = HostDepth(texel);
        }
        return texels;
    }

    // Writes the expected texels to the image, one aspect at a time.
    void FillImage() {
        const auto map = staging.Request(Texels() * 8, Vulkan::MemoryUsage::Upload);
        for (u32 i = 0; i < Texels(); ++i) {
            const u32 depth = HostDepth(expected[i]);
            std::memcpy(map.mapped_span.data() + i * 4, &depth, 4);
            map.mapped_span[Texels() * 4 + i] = expected[i].stencil;
        }
        scheduler.RequestOutsideRenderPassOperationContext();
        scheduler.Record([buffer = map.buffer, handle = image->Handle(), layer_count = layers,
                          copies = std::array{Plane(VK_IMAGE_ASPECT_DEPTH_BIT, map.offset),
                                              Plane(VK_IMAGE_ASPECT_STENCIL_BIT,
                                                    map.offset + Texels() * 4)}](
                             Vulkan::vk::CommandBuffer cmdbuf) {
            const VkImageMemoryBarrier to_general{
                .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
                .pNext = nullptr,
                .srcAccessMask = 0,
                .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                .image = handle,
                .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1,
                                     0, layer_count},
            };
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT, 0, to_general);
            cmdbuf.CopyBufferToImage(buffer, handle, VK_IMAGE_LAYOUT_GENERAL, copies);
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT,
                                   VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, AllBarrier);
        });
    }

    // The texels of the image, read one aspect at a time.
    std::vector<Texel> ReadImage() {
        const auto map = staging.Request(Texels() * 8, Vulkan::MemoryUsage::Download);
        scheduler.RequestOutsideRenderPassOperationContext();
        scheduler.Record([buffer = map.buffer, handle = image->Handle(),
                          copies = std::array{Plane(VK_IMAGE_ASPECT_DEPTH_BIT, map.offset),
                                              Plane(VK_IMAGE_ASPECT_STENCIL_BIT,
                                                    map.offset + Texels() * 4)}](
                             Vulkan::vk::CommandBuffer cmdbuf) {
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                   VK_PIPELINE_STAGE_TRANSFER_BIT, 0, AllBarrier);
            cmdbuf.CopyImageToBuffer(handle, VK_IMAGE_LAYOUT_GENERAL, buffer, copies);
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0,
                                   AllBarrier);
        });
        scheduler.Finish();
        std::vector<Texel> texels(Texels());
        for (u32 i = 0; i < Texels(); ++i) {
            std::memcpy(&texels[i].depth, map.mapped_span.data() + i * 4, 4);
            texels[i].stencil = map.mapped_span[Texels() * 4 + i];
            if (!Wide() && !float_host) {
                texels[i].depth &= 0xFFFFFF;
            }
        }
        return texels;
    }

    // Calls `func` with each texel's index and its place in the guest's linear layout.
    template <typename Func>
    void ForEachGuestTexel(std::span<const VideoCommon::BufferImageCopy> copies, Func&& func) {
        const u32 bytes = Wide() ? 8 : 4;
        for (const auto& copy : copies) {
            for (u32 layer = 0; layer < static_cast<u32>(copy.image_subresource.num_layers);
                 ++layer) {
                for (u32 y = 0; y < Height; ++y) {
                    for (u32 x = 0; x < Width; ++x) {
                        const u32 slice =
                            static_cast<u32>(copy.image_subresource.base_layer) + layer;
                        const size_t row = size_t{layer} * copy.buffer_image_height + y;
                        const size_t place = row * copy.buffer_row_length + x;
                        func((slice * Height + y) * Width + x, copy.buffer_offset + place * bytes);
                    }
                }
            }
        }
    }

    size_t GuestSize(std::span<const VideoCommon::BufferImageCopy> copies) const {
        size_t size = 0;
        for (const auto& copy : copies) {
            size = std::max(size, copy.buffer_offset + copy.buffer_size);
        }
        return size;
    }

    Texel LoadGuest(const u8* data) const {
        std::array<u32, 2> words{};
        std::memcpy(words.data(), data, Wide() ? 8 : 4);
        if (Wide()) {
            return {words[0], static_cast<u8>(words[1])};
        }
        return format == PixelFormat::S8_UINT_D24_UNORM
                   ? Texel{words[0] >> 8, static_cast<u8>(words[0])}
                   : Texel{words[0] & 0xFFFFFF, static_cast<u8>(words[0] >> 24)};
    }

    void StoreGuest(u8* data, const Texel& texel) const {
        std::array<u32, 2> words{texel.depth, texel.stencil};
        if (format == PixelFormat::S8_UINT_D24_UNORM) {
            words[0] = texel.depth << 8 | texel.stencil;
        } else if (!Wide()) {
            words[0] = texel.depth | u32{texel.stencil} << 24;
        }
        std::memcpy(data, words.data(), Wide() ? 8 : 4);
    }

    const PixelFormat format;
    const u32 layers;
    bool float_host{};
    std::vector<Texel> expected;
    VideoCommon::ImageInfo info;

    TestDevice test;
    Vulkan::MemoryAllocator allocator{*test.device};
    Vulkan::StateTracker tracker;
    Vulkan::Scheduler scheduler{*test.device, tracker};
    Vulkan::StagingBufferPool staging{*test.device, allocator, scheduler, nullptr, 8};
    Vulkan::DescriptorPool descriptors{*test.device, scheduler};
    Vulkan::BlitImageHelper blit{*test.device, scheduler, tracker, descriptors};
    Vulkan::RenderPassCache render_passes{*test.device};
    Vulkan::UpdateDescriptorQueue queue{*test.device,
                                        Vulkan::UpdateDescriptorQueue::COMPUTE_FRAME_PAYLOAD_SIZE};
    Vulkan::TextureCacheRuntime runtime{*test.device,  scheduler,   allocator, staging, blit,
                                        render_passes, descriptors, queue};
    std::optional<Vulkan::Image> image;
};

// How many texels have the wrong depth and the wrong stencil.
std::pair<size_t, size_t> Wrong(const std::vector<Texel>& texels,
                                const std::vector<Texel>& expected) {
    std::pair<size_t, size_t> wrong{};
    for (size_t i = 0; i < expected.size(); ++i) {
        wrong.first += texels[i].depth != expected[i].depth;
        wrong.second += texels[i].stencil != expected[i].stencil;
    }
    return wrong;
}

} // Anonymous namespace

TEST_CASE("The scratch of a depth and stencil transfer keeps its parts aligned and apart",
          "[video_core][depth_stencil_transfer]") {
    const VkDeviceSize alignment = GENERATE(4, 16, 256);
    const VkDeviceSize texel_size = GENERATE(4, 8);
    CAPTURE(alignment, texel_size);
    // Sizes that end the planes at every place a word can be.
    std::vector<VkBufferImageCopy> copies;
    for (u32 width = 1; width <= 9; ++width) {
        copies.push_back({.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1},
                          .imageExtent = {width, 1, 1}});
    }
    const auto [planes, guest_offsets, size] =
        Vulkan::LayOutDepthStencilScratch(copies, alignment, texel_size);
    REQUIRE(planes.size() == copies.size());
    REQUIRE(guest_offsets.size() == copies.size());
    VkDeviceSize end = 0;
    for (size_t i = 0; i < planes.size(); ++i) {
        const VkDeviceSize depth = planes[i].copies[0].bufferOffset;
        const VkDeviceSize stencil = planes[i].copies[1].bufferOffset;
        CHECK(depth >= end);
        CHECK(depth % alignment == 0);
        CHECK(stencil >= depth + planes[i].texels * 4);
        CHECK(stencil % alignment == 0);
        end = planes[i].End();
        if (texel_size == 4) {
            CHECK(guest_offsets[i] == depth);
        } else {
            CHECK(guest_offsets[i] >= end);
            CHECK(guest_offsets[i] % std::max(alignment, texel_size) == 0);
            end = guest_offsets[i] + planes[i].texels * texel_size;
        }
    }
    CHECK(size == end);
}

TEST_CASE("A depth and stencil download writes the guest's texels",
          "[video_core][vulkan][depth_stencil_transfer]") {
    const auto format = GENERATE(PixelFormat::D32_FLOAT_S8_UINT, PixelFormat::S8_UINT_D24_UNORM,
                                 PixelFormat::D24_UNORM_S8_UINT);
    const u32 layers = GENERATE(1u, 3u);
    // D24S8 downloads still need their scratch.
    const bool without_memory =
        format == PixelFormat::D32_FLOAT_S8_UINT ? GENERATE(false, true) : false;
    CAPTURE(static_cast<u32>(format), layers, without_memory);
    const auto h = std::make_unique<Harness>(format, layers);
    h->FillImage();
    // The copies of the test itself are right.
    REQUIRE(Wrong(h->ReadImage(), h->HostTexels()) == std::pair<size_t, size_t>{});
    const auto copies = VideoCommon::FullDownloadCopies(h->info);
    const auto map = h->staging.Request(h->GuestSize(copies), Vulkan::MemoryUsage::Download);
    download_buffer = map.buffer;
    download_copies = 0;
    host_read_barriers = 0;
    Transfer(without_memory, [&] { h->image->DownloadMemory(map, copies); });
    h->scheduler.Finish();
    download_buffer = VK_NULL_HANDLE;
    CHECK(download_copies != 0);
    CHECK(host_read_barriers != 0);

    std::vector<Texel> texels(h->Texels());
    h->ForEachGuestTexel(copies, [&](u32 index, size_t offset) {
        texels[index] = h->LoadGuest(map.mapped_span.data() + offset);
    });
    const auto [depth, stencil] = Wrong(texels, h->expected);
    CHECK(depth == 0);
    CHECK(stencil == 0);
}

TEST_CASE("A depth and stencil upload reads the guest's texels",
          "[video_core][vulkan][depth_stencil_transfer]") {
    const auto format = GENERATE(PixelFormat::D32_FLOAT_S8_UINT, PixelFormat::S8_UINT_D24_UNORM,
                                 PixelFormat::D24_UNORM_S8_UINT);
    const u32 layers = GENERATE(1u, 3u);
    // D24S8 uploads need their scratch: the next test.
    const bool without_memory =
        format == PixelFormat::D32_FLOAT_S8_UINT ? GENERATE(false, true) : false;
    CAPTURE(static_cast<u32>(format), layers, without_memory);
    const auto h = std::make_unique<Harness>(format, layers);
    const auto copies = VideoCommon::FullDownloadCopies(h->info);
    const auto map = h->staging.Request(h->GuestSize(copies), Vulkan::MemoryUsage::Upload);
    h->ForEachGuestTexel(copies, [&](u32 index, size_t offset) {
        h->StoreGuest(map.mapped_span.data() + offset, h->expected[index]);
    });
    Transfer(without_memory, [&] { h->image->UploadMemory(map, copies); });

    const auto [depth, stencil] = Wrong(h->ReadImage(), h->HostTexels());
    CHECK(depth == 0);
    CHECK(stencil == 0);
}

TEST_CASE("A depth and stencil scratch the staging pool can't hold is refused",
          "[video_core][vulkan][depth_stencil_transfer]") {
    // The pool would make a buffer of the size's low 32 bits: 4 KiB for these.
    constexpr VkDeviceSize TooBig = (VkDeviceSize{1} << 32) + 0x1000;
    CHECK(Vulkan::FitsStagingPool(0xFFFFFFFF));
    CHECK_FALSE(Vulkan::FitsStagingPool(VkDeviceSize{1} << 32));
    CHECK_FALSE(Vulkan::FitsStagingPool(TooBig));
    const auto h = std::make_unique<Harness>(PixelFormat::D32_FLOAT_S8_UINT, 1);
    const bool interleaved = GENERATE(false, true);
    CHECK_FALSE(h->runtime.TryDepthStencilScratch(TooBig, interleaved));
    CHECK(h->runtime.TryDepthStencilScratch(0x1000, interleaved));
}

TEST_CASE("A D24S8 upload without memory leaves the image as it was for a later one",
          "[video_core][vulkan][depth_stencil_transfer]") {
    const auto format = GENERATE(PixelFormat::S8_UINT_D24_UNORM, PixelFormat::D24_UNORM_S8_UINT);
    const bool rescaled = GENERATE(false, true);
    CAPTURE(static_cast<u32>(format), rescaled);
    const auto resolution = Settings::values.resolution_info;
    SCOPE_EXIT {
        Settings::values.resolution_info = resolution;
    };
    if (rescaled) {
        Settings::values.resolution_info = {
            .up_scale = 2, .up_factor = 2.0f, .down_factor = 0.5f, .active = true};
    }
    const auto h = std::make_unique<Harness>(format, 1);
    if (rescaled) {
        h->FillImage();
        static_cast<void>(h->image->ExchangeInitialization());
        REQUIRE(h->image->ScaleUp());
    }
    const VkImage handle = h->image->Handle();
    const auto flags = h->image->flags;
    const auto copies = VideoCommon::FullDownloadCopies(h->info);
    const auto map = h->staging.Request(h->GuestSize(copies), Vulkan::MemoryUsage::Upload);
    h->ForEachGuestTexel(copies, [&](u32 index, size_t offset) {
        h->StoreGuest(map.mapped_span.data() + offset, h->expected[index]);
    });
    Transfer(true, [&] { CHECK_THROWS_AS(h->image->UploadMemory(map, copies), std::bad_alloc); });
    CHECK(h->image->Handle() == handle);
    CHECK(h->image->flags == flags);
    CHECK(h->image->IsInitialized() == rescaled);

    Transfer(false, [&] { h->image->UploadMemory(map, copies); });
    if (rescaled) {
        CHECK(h->image->ScaleDown(true));
    }
    CHECK(Wrong(h->ReadImage(), h->HostTexels()) == std::pair<size_t, size_t>{});
}

TEST_CASE("A depth and stencil conversion in several dispatches joins and splits every texel",
          "[video_core][vulkan][depth_stencil_transfer]") {
    const auto h = std::make_unique<Harness>(PixelFormat::D32_FLOAT_S8_UINT, 3);
    const u32 texels = h->Texels();
    const VkDeviceSize part =
        std::max(h->test.device->GetStorageBufferAlignment(), VkDeviceSize{256});
    REQUIRE(texels > part);
    const VkBufferImageCopy whole{.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1},
                                  .imageExtent = {texels, 1, 1}};
    const auto layout = Vulkan::LayOutDepthStencilScratch(
        std::array{whole}, h->test.device->GetStorageBufferAlignment(), 8);
    const VkDeviceSize depth = layout.planes[0].copies[0].bufferOffset;
    const VkDeviceSize stencil = layout.planes[0].copies[1].bufferOffset;
    const VkDeviceSize guest = layout.guest_offsets[0];
    const auto map = h->staging.Request(layout.size, Vulkan::MemoryUsage::Download, true);
    u8* const data = map.mapped_span.data();
    const auto convert = [&](bool split) {
        h->scheduler.RequestOutsideRenderPassOperationContext();
        h->runtime.DepthStencilInterleave().Convert(map.buffer, map.offset + guest,
                                                    map.offset + depth, map.offset + stencil,
                                                    texels, split, part);
        h->scheduler.Record([](Vulkan::vk::CommandBuffer cmdbuf) {
            cmdbuf.PipelineBarrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                   0, AllBarrier);
        });
        h->scheduler.Finish();
    };
    for (u32 i = 0; i < texels; ++i) {
        h->StoreGuest(data + guest + i * 8, h->expected[i]);
    }
    convert(true);
    std::vector<Texel> split(texels);
    for (u32 i = 0; i < texels; ++i) {
        std::memcpy(&split[i].depth, data + depth + i * 4, 4);
        split[i].stencil = data[stencil + i];
    }
    CHECK(Wrong(split, h->expected) == std::pair<size_t, size_t>{});
    std::memset(data + guest, 0xEE, texels * 8);
    convert(false);
    std::vector<Texel> joined(texels);
    for (u32 i = 0; i < texels; ++i) {
        joined[i] = h->LoadGuest(data + guest + i * 8);
    }
    CHECK(Wrong(joined, h->expected) == std::pair<size_t, size_t>{});
    auto done = map;
    h->staging.FreeDeferred(done);
}

// Copies of part of the image: some rows and columns of the last two layers, with padding after
// each row and slice of the guest's side.
TEST_CASE("Partial depth and stencil copies leave everything else alone",
          "[video_core][vulkan][depth_stencil_transfer]") {
    constexpr u32 X = 3;
    constexpr u32 Y = 2;
    constexpr u32 PartWidth = 9;
    constexpr u32 PartHeight = 5;
    constexpr u32 Row = 13;
    constexpr u32 Rows = 7;
    constexpr u8 Padding = 0xEE;
    const auto format = GENERATE(PixelFormat::D32_FLOAT_S8_UINT, PixelFormat::S8_UINT_D24_UNORM,
                                 PixelFormat::D24_UNORM_S8_UINT);
    // D24S8 copies need their scratch.
    const bool without_memory =
        format == PixelFormat::D32_FLOAT_S8_UINT ? GENERATE(false, true) : false;
    CAPTURE(static_cast<u32>(format), without_memory);
    const auto h = std::make_unique<Harness>(format, 3);
    const u32 bytes = h->Wide() ? 8 : 4;
    const VideoCommon::BufferImageCopy copy{
        .buffer_offset = 24,
        .buffer_size = Row * Rows * 2 * bytes,
        .buffer_row_length = Row,
        .buffer_image_height = Rows,
        .image_subresource = {.base_level = 0, .base_layer = 1, .num_layers = 2},
        .image_offset = {static_cast<s32>(X), static_cast<s32>(Y), 0},
        .image_extent = {PartWidth, PartHeight, 1},
    };
    const size_t size = copy.buffer_offset + copy.buffer_size;
    const auto for_each_texel = [&](auto&& func) {
        for (u32 layer = 0; layer < 2; ++layer) {
            for (u32 y = 0; y < PartHeight; ++y) {
                for (u32 x = 0; x < PartWidth; ++x) {
                    func(((layer + 1) * Height + Y + y) * Width + X + x,
                         copy.buffer_offset + ((layer * Rows + y) * Row + x) * bytes);
                }
            }
        }
    };
    h->FillImage();

    SECTION("download to two buffers") {
        std::vector<u8> guest(size, Padding);
        for_each_texel([&](u32 index, size_t offset) {
            h->StoreGuest(guest.data() + offset, h->expected[index]);
        });
        const std::array maps{h->staging.Request(size, Vulkan::MemoryUsage::Download),
                              h->staging.Request(size + 64, Vulkan::MemoryUsage::Download)};
        std::ranges::fill(maps[0].mapped_span.first(size), Padding);
        std::ranges::fill(maps[1].mapped_span.first(size + 64), Padding);
        std::array buffers{maps[0].buffer, maps[1].buffer};
        std::array offsets{static_cast<size_t>(maps[0].offset),
                           static_cast<size_t>(maps[1].offset) + 64};
        Transfer(without_memory,
                 [&] { h->image->DownloadMemory(buffers, offsets, std::span{&copy, 1}); });
        h->scheduler.Finish();
        CHECK(std::ranges::equal(maps[0].mapped_span.first(size), guest));
        CHECK(std::ranges::equal(maps[1].mapped_span.subspan(64, size), guest));
        CHECK(std::ranges::all_of(maps[1].mapped_span.first(64),
                                  [](u8 value) { return value == Padding; }));
    }
    SECTION("upload") {
        auto expected = h->expected;
        const auto map = h->staging.Request(size, Vulkan::MemoryUsage::Upload);
        std::ranges::fill(map.mapped_span.first(size), Padding);
        for_each_texel([&](u32 index, size_t offset) {
            expected[index] = {h->Wide() ? std::bit_cast<u32>(0.5f) : 0xC0'0000 + index,
                               static_cast<u8>(index)};
            h->StoreGuest(map.mapped_span.data() + offset, expected[index]);
            if (h->Wide()) {
                // The guest's word can hold anything above the stencil.
                map.mapped_span[offset + 5] = 0x77;
            }
        });
        // The image has its first contents, and the copy must keep the rest of them.
        static_cast<void>(h->image->ExchangeInitialization());
        Transfer(without_memory, [&] { h->image->UploadMemory(map, std::span{&copy, 1}); });
        for (Texel& texel : expected) {
            texel.depth = h->HostDepth(texel);
        }
        CHECK(Wrong(h->ReadImage(), expected) == std::pair<size_t, size_t>{});
    }
}

TEST_CASE("Every level of a depth and stencil image gets its own texels",
          "[video_core][vulkan][depth_stencil_transfer]") {
    const auto format = GENERATE(PixelFormat::D32_FLOAT_S8_UINT, PixelFormat::S8_UINT_D24_UNORM,
                                 PixelFormat::D24_UNORM_S8_UINT);
    CAPTURE(static_cast<u32>(format));
    const auto h = std::make_unique<Harness>(format, 2);
    auto info = h->info;
    info.resources.levels = 3;
    const auto image = std::make_unique<Vulkan::Image>(h->runtime, info, 0x200000, 0);
    REQUIRE_FALSE(image->OutOfMemory());
    const auto copies = VideoCommon::FullDownloadCopies(info);
    REQUIRE(copies.size() == 3);
    const size_t size = h->GuestSize(copies);
    const u32 bytes = h->Wide() ? 8 : 4;
    const auto upload = h->staging.Request(size, Vulkan::MemoryUsage::Upload);
    std::ranges::fill(upload.mapped_span.first(size), u8{});
    for (u32 i = 0; i < size / bytes; ++i) {
        // Values that differ in every level
        h->StoreGuest(upload.mapped_span.data() + i * bytes,
                      {h->Wide() ? std::bit_cast<u32>(static_cast<float>(i + 1) / 4096.0f)
                                 : (i + 1) * 0x1001,
                       static_cast<u8>(i * 5 + 1)});
    }
    image->UploadMemory(upload, copies);
    // One at a time, each into its place: a level that got another's texels shows
    const auto download = h->staging.Request(size, Vulkan::MemoryUsage::Download);
    std::ranges::fill(download.mapped_span.first(size), u8{0xEE});
    for (const auto& copy : copies) {
        image->DownloadMemory(download, std::span{&copy, 1});
    }
    h->scheduler.Finish();
    for (const auto& copy : copies) {
        CAPTURE(copy.image_subresource.base_level);
        CHECK(std::ranges::equal(
            download.mapped_span.subspan(copy.buffer_offset, copy.buffer_size),
            upload.mapped_span.subspan(copy.buffer_offset, copy.buffer_size)));
    }
}
