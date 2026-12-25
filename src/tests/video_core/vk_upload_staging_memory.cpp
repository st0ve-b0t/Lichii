// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstring>
#include <memory>
#include <new>
#include <optional>
#include <random>
#include <span>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <fmt/format.h>

// Before the Vulkan headers: Xlib defines Success, which NvResult (nvdata.h) declares.
#include "video_core/renderer_vulkan/vk_state_tracker.h"

#include "common/alignment.h"
#include "common/logging.h"
#include "common/page_table.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/device_memory.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/kernel.h"
#include "core/memory.h"
#include "video_core/control/channel_state.h"
#include "video_core/gpu.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/memory_manager.h"
#include "video_core/renderer_null/null_rasterizer.h"
#include "video_core/texture_cache/image_info.h"
#include "video_core/texture_cache/image_view_info.h"
#include "video_core/texture_cache/util.h"

#include "tests/common/test_log.h"
#include "tests/core/system_test_context.h"
#include "tests/video_core/vulkan_test_device.h"
#include "video_core/renderer_vulkan/blit_image.h"
#include "video_core/renderer_vulkan/vk_compute_pass.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_render_pass_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

namespace VideoCommon {

struct UploadMemoryTestAccess {
    static ImageId Insert(Vulkan::TextureCache& cache, const ImageInfo& info, GPUVAddr gpu_addr,
                          DAddr cpu_addr) {
        const ImageId id = cache.slot_images.insert(cache.runtime, info, gpu_addr, cpu_addr);
        cache.RegisterImage(id);
        return id;
    }
    static Vulkan::Image& Get(Vulkan::TextureCache& cache, ImageId id) {
        return cache.slot_images[id];
    }
    static void Refresh(Vulkan::TextureCache& cache, ImageId id) {
        cache.RefreshContents(cache.slot_images[id], id);
    }
    static u64 Uploads(const Vulkan::TextureCache& cache) {
        return cache.images_uploaded;
    }
    /// As when the cache makes it. The cache only deletes images it knows this way.
    static void RegisterAllocation(Vulkan::TextureCache& cache, ImageId id) {
        const auto alloc = cache.slot_image_allocs.insert();
        cache.slot_image_allocs[alloc].images.push_back(id);
        cache.image_allocs_table.emplace(cache.slot_images[id].gpu_addr, alloc);
    }
    /// As after a draw to all of it.
    static void MarkDrawn(Vulkan::TextureCache& cache, ImageId id) {
        Vulkan::Image& image = cache.slot_images[id];
        image.flags &= ~ImageFlagBits::CpuModified;
        cache.MarkModification(image);
    }
    /// One collector run as if device memory had run out, past the eviction age of every image.
    static void Collect(Vulkan::TextureCache& cache) {
        cache.frame_tick += 1000;
        cache.RunGarbageCollector(true, false);
    }
    static bool Contains(const Vulkan::TextureCache& cache, ImageId id) {
        return cache.slot_images.contains(id);
    }
    static u64 ImageBytes(Vulkan::TextureCache& cache, ImageId id) {
        return cache.ImageMemoryBytes(cache.slot_images[id]);
    }
    static auto& Regs(Vulkan::TextureCache& cache) {
        return cache.maxwell3d->regs;
    }
    /// The framebuffer of a draw whose targets are looked up from the registers.
    static Vulkan::Framebuffer& Draw(Vulkan::TextureCache& cache) {
        auto& flags = cache.maxwell3d->dirty.flags;
        flags[Dirty::RenderTargets] = true;
        flags[Dirty::RenderTargetControl] = true;
        cache.UpdateRenderTargets(false);
        return *cache.GetFramebuffer();
    }
    static std::vector<Vulkan::Image*> BoundImages(Vulkan::TextureCache& cache) {
        std::vector<Vulkan::Image*> images;
        const auto add = [&](ImageViewId view) {
            if (view) {
                images.push_back(&cache.slot_images[cache.slot_image_views[view].image_id]);
            }
        };
        add(cache.render_targets.color_buffer_ids[0]);
        add(cache.render_targets.depth_buffer_id);
        return images;
    }
};

} // namespace VideoCommon

namespace {

// The device under test refuses memory, or loses itself when it makes a buffer. The memory
// allocator reports any failed vkAllocateMemory as a lack of memory, so the other error comes from
// the buffer.
std::atomic<bool> no_memory{};
std::atomic<bool> lost_device{};
std::atomic<u32> refusals{};
// Buffers over this size find no memory.
std::atomic<VkDeviceSize> largest_buffer{VK_WHOLE_SIZE};
// So do images only used for storage, as the ones ASTC is decoded into.
std::atomic<bool> no_storage_images{};
// So do images of this format that are larger than a render target of the guest.
constexpr u32 TargetSize = 512;
std::atomic<VkFormat> no_scaled_copies{};
PFN_vkGetDeviceProcAddr get_device_proc_addr{};
PFN_vkAllocateMemory allocate_memory{};
// Image views destroyed: a decode image's go with it.
std::atomic<u32> views_destroyed{};
PFN_vkCreateBuffer create_buffer{};
PFN_vkCreateImage create_image{};
PFN_vkDestroyImageView destroy_image_view{};
PFN_vkCmdPipelineBarrier pipeline_barrier{};
PFN_vkCmdCopyBufferToImage copy_buffer_to_image{};
PFN_vkGetPhysicalDeviceFeatures2 get_features{};

// The layout each level and layer of one image is in, from the barriers recorded for it, and how
// many layers each copy of a buffer into it wrote.
struct LayoutWatch {
    VkImage image{};
    u32 levels{};
    u32 layers{};
    std::vector<VkImageLayout> layouts;
    u32 barriers{};
    u32 wrong{};
    std::vector<u32> copied_layers;
};
LayoutWatch watch;

VKAPI_ATTR VkResult VKAPI_CALL AllocateMemory(VkDevice device, const VkMemoryAllocateInfo* info,
                                              const VkAllocationCallbacks* callbacks,
                                              VkDeviceMemory* memory) {
    if (no_memory) {
        ++refusals;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    return allocate_memory(device, info, callbacks, memory);
}

VKAPI_ATTR VkResult VKAPI_CALL CreateBuffer(VkDevice device, const VkBufferCreateInfo* info,
                                            const VkAllocationCallbacks* callbacks,
                                            VkBuffer* buffer) {
    if (lost_device) {
        ++refusals;
        return VK_ERROR_DEVICE_LOST;
    }
    if (info->size > largest_buffer) {
        ++refusals;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    return create_buffer(device, info, callbacks, buffer);
}

VKAPI_ATTR VkResult VKAPI_CALL CreateImage(VkDevice device, const VkImageCreateInfo* info,
                                           const VkAllocationCallbacks* callbacks, VkImage* image) {
    if ((no_storage_images && info->usage == VK_IMAGE_USAGE_STORAGE_BIT) ||
        (info->format == no_scaled_copies && info->extent.width > TargetSize)) {
        ++refusals;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    return create_image(device, info, callbacks, image);
}

VKAPI_ATTR void VKAPI_CALL DestroyImageView(VkDevice device, VkImageView view,
                                            const VkAllocationCallbacks* callbacks) {
    ++views_destroyed;
    destroy_image_view(device, view, callbacks);
}

VKAPI_ATTR void VKAPI_CALL CmdPipelineBarrier(
    VkCommandBuffer cmdbuf, VkPipelineStageFlags src_stages, VkPipelineStageFlags dst_stages,
    VkDependencyFlags flags, u32 num_memory, const VkMemoryBarrier* memory, u32 num_buffers,
    const VkBufferMemoryBarrier* buffers, u32 num_images, const VkImageMemoryBarrier* images) {
    for (u32 i = 0; i < num_images; ++i) {
        const VkImageMemoryBarrier& barrier = images[i];
        if (watch.image == VK_NULL_HANDLE || barrier.image != watch.image) {
            continue;
        }
        ++watch.barriers;
        const VkImageSubresourceRange& range = barrier.subresourceRange;
        for (u32 level = range.baseMipLevel;
             level < watch.levels && level - range.baseMipLevel < range.levelCount; ++level) {
            for (u32 layer = range.baseArrayLayer;
                 layer < watch.layers && layer - range.baseArrayLayer < range.layerCount; ++layer) {
                VkImageLayout& layout = watch.layouts[level * watch.layers + layer];
                if (barrier.oldLayout != VK_IMAGE_LAYOUT_UNDEFINED && barrier.oldLayout != layout) {
                    ++watch.wrong;
                }
                layout = barrier.newLayout;
            }
        }
    }
    pipeline_barrier(cmdbuf, src_stages, dst_stages, flags, num_memory, memory, num_buffers,
                     buffers, num_images, images);
}

VKAPI_ATTR void VKAPI_CALL CmdCopyBufferToImage(VkCommandBuffer cmdbuf, VkBuffer buffer,
                                                VkImage image, VkImageLayout layout,
                                                u32 num_regions, const VkBufferImageCopy* regions) {
    if (watch.image != VK_NULL_HANDLE && image == watch.image) {
        u32 copied = 0;
        for (u32 i = 0; i < num_regions; ++i) {
            copied = (std::max)(copied, regions[i].imageSubresource.layerCount);
        }
        watch.copied_layers.push_back(copied);
    }
    copy_buffer_to_image(cmdbuf, buffer, image, layout, num_regions, regions);
}

// A device that can't sample ASTC or ETC2, like most desktop ones.
VKAPI_ATTR void VKAPI_CALL GetFeaturesWithoutAstc(VkPhysicalDevice physical,
                                                  VkPhysicalDeviceFeatures2* features) {
    get_features(physical, features);
    features->features.textureCompressionASTC_LDR = VK_FALSE;
    features->features.textureCompressionETC2 = VK_FALSE;
}

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL GetDeviceProcAddr(VkDevice device, const char* name) {
    // Without these every barrier goes through vkCmdPipelineBarrier.
    if (std::strcmp(name, "vkCmdPipelineBarrier2") == 0 ||
        std::strcmp(name, "vkCmdPipelineBarrier2KHR") == 0) {
        return nullptr;
    }
    const PFN_vkVoidFunction function = get_device_proc_addr(device, name);
    if (std::strcmp(name, "vkAllocateMemory") == 0) {
        allocate_memory = reinterpret_cast<PFN_vkAllocateMemory>(function);
        return reinterpret_cast<PFN_vkVoidFunction>(&AllocateMemory);
    }
    if (std::strcmp(name, "vkCreateBuffer") == 0) {
        create_buffer = reinterpret_cast<PFN_vkCreateBuffer>(function);
        return reinterpret_cast<PFN_vkVoidFunction>(&CreateBuffer);
    }
    if (std::strcmp(name, "vkCreateImage") == 0) {
        create_image = reinterpret_cast<PFN_vkCreateImage>(function);
        return reinterpret_cast<PFN_vkVoidFunction>(&CreateImage);
    }
    if (std::strcmp(name, "vkDestroyImageView") == 0) {
        destroy_image_view = reinterpret_cast<PFN_vkDestroyImageView>(function);
        return reinterpret_cast<PFN_vkVoidFunction>(&DestroyImageView);
    }
    if (std::strcmp(name, "vkCmdPipelineBarrier") == 0) {
        pipeline_barrier = reinterpret_cast<PFN_vkCmdPipelineBarrier>(function);
        return reinterpret_cast<PFN_vkVoidFunction>(&CmdPipelineBarrier);
    }
    if (std::strcmp(name, "vkCmdCopyBufferToImage") == 0) {
        copy_buffer_to_image = reinterpret_cast<PFN_vkCmdCopyBufferToImage>(function);
        return reinterpret_cast<PFN_vkVoidFunction>(&CmdCopyBufferToImage);
    }
    return function;
}

// Made on the heap: Windows' main stack is 1 MiB. Its device is a second one, because the memory
// allocator takes the device's functions when the device is made.
struct Harness {
    explicit Harness(bool samples_astc = true) {
        if (!samples_astc) {
            get_features = dld.vkGetPhysicalDeviceFeatures2;
            dld.vkGetPhysicalDeviceFeatures2 = &GetFeaturesWithoutAstc;
        }
        get_device_proc_addr = dld.vkGetDeviceProcAddr;
        dld.vkGetDeviceProcAddr = &GetDeviceProcAddr;
        device.emplace(**test.instance, Vulkan::vk::PhysicalDevice(test.device->GetPhysical(), dld),
                       VK_NULL_HANDLE, dld);
        allocator.emplace(*device);
        scheduler.emplace(*device, tracker);
        staging.emplace(*device, *allocator, *scheduler, nullptr, 8);
        descriptors.emplace(*device, *scheduler);
        blit.emplace(*device, *scheduler, tracker, *descriptors);
        render_passes.emplace(*device);
        queue.emplace(*device, Vulkan::UpdateDescriptorQueue::COMPUTE_FRAME_PAYLOAD_SIZE);
        runtime.emplace(*device, *scheduler, *allocator, *staging, *blit, *render_passes,
                        *descriptors, *queue);
    }
    ~Harness() {
        no_memory = false;
        lost_device = false;
        largest_buffer = VK_WHOLE_SIZE;
        no_storage_images = false;
        no_scaled_copies = VK_FORMAT_UNDEFINED;
        watch = {};
    }

    VideoCore::Tests::VulkanTestDevice test;
    Vulkan::vk::InstanceDispatch dld{test.dld};
    std::optional<Vulkan::Device> device;
    std::optional<Vulkan::MemoryAllocator> allocator;
    Vulkan::StateTracker tracker;
    std::optional<Vulkan::Scheduler> scheduler;
    std::optional<Vulkan::StagingBufferPool> staging;
    std::optional<Vulkan::DescriptorPool> descriptors;
    std::optional<Vulkan::BlitImageHelper> blit;
    std::optional<Vulkan::RenderPassCache> render_passes;
    std::optional<Vulkan::UpdateDescriptorQueue> queue;
    std::optional<Vulkan::TextureCacheRuntime> runtime;
};

// ASTC is decoded on the GPU and stored as BC3.
struct AstcToBc3 {
    AstcToBc3() {
        Settings::values.accelerate_astc.SetValue(Settings::AstcDecodeMode::Gpu);
        Settings::values.astc_recompression.SetValue(Settings::AstcRecompression::Bc3);
    }
    ~AstcToBc3() {
        Settings::values.accelerate_astc.SetValue(decode);
        Settings::values.astc_recompression.SetValue(recompression);
    }
    const Settings::AstcDecodeMode decode = Settings::values.accelerate_astc.GetValue();
    const Settings::AstcRecompression recompression =
        Settings::values.astc_recompression.GetValue();
};

// Uploads an ASTC array to images of a device that can't sample it. Made on the heap, as Harness.
struct AstcArray {
    AstcArray(VideoCore::Surface::PixelFormat format, u32 size, u32 levels_, u32 layers_)
        : levels{levels_}, layers{layers_} {
        info.format = format;
        info.type = VideoCommon::ImageType::e2D;
        info.size = {size, size, 1};
        info.block = {0, 4, 0};
        info.resources.levels = static_cast<s32>(levels);
        info.resources.layers = static_cast<s32>(layers);
        info.layer_stride = VideoCommon::CalculateLayerStride(info);
        info.maybe_unaligned_layer_stride = VideoCommon::CalculateLayerSize(info);
        blocks = Vulkan::MakeBcBlockPlan(info, levels, 16, 0, layers);
        // Blocks of one random color each.
        guest.resize(VideoCommon::CalculateGuestSizeInBytes(info));
        std::mt19937 rng{3369};
        for (size_t i = 0; i < guest.size(); ++i) {
            guest[i] = i % 16 == 0   ? 0xFC
                       : i % 16 == 1 ? 0xFD
                       : i % 16 < 8  ? 0xFF
                                     : static_cast<u8>(rng());
        }
    }

    /// Uploads to `image` with no memory for buffers of more than `largest` bytes.
    void Upload(Vulkan::Image& image, VkDeviceSize largest) {
        auto map = h.runtime->UploadStagingBuffer(guest.size());
        std::memcpy(map.mapped_span.data(), guest.data(), guest.size());
        // Or an earlier upload's buffer would do.
        h.staging->ReleaseMemory();
        image.flags &= ~VideoCommon::ImageFlagBits::CpuModified;
        refusals = 0;
        largest_buffer = largest;
        try {
            h.runtime->AccelerateImageUpload(image, map, VideoCommon::FullUploadSwizzles(info), 0,
                                             0);
        } catch (...) {
            largest_buffer = VK_WHOLE_SIZE;
            throw;
        }
        largest_buffer = VK_WHOLE_SIZE;
    }

    /// The blocks of one layer, uploaded as an image of its own.
    std::vector<u8> UploadAlone(u32 layer, GPUVAddr address) {
        VideoCommon::ImageInfo one = info;
        one.resources.layers = 1;
        const Vulkan::BcBlockPlan plan = Vulkan::MakeBcBlockPlan(one, levels, 16, 0, 1);
        Vulkan::Image image(*h.runtime, one, address, 0);
        auto map = h.runtime->UploadStagingBuffer(info.layer_stride);
        std::memcpy(map.mapped_span.data(), guest.data() + layer * info.layer_stride,
                    info.layer_stride);
        h.runtime->AccelerateImageUpload(image, map, VideoCommon::FullUploadSwizzles(one), 0, 0);
        return Download(image, plan);
    }

    std::vector<u8> Download(Vulkan::Image& image) {
        return Download(image, blocks);
    }

    std::vector<u8> Download(Vulkan::Image& image, const Vulkan::BcBlockPlan& plan) {
        auto map = h.runtime->DownloadStagingBuffer(plan.total, true);
        image.DownloadMemory(map.buffer, map.offset, plan.copies);
        h.scheduler->Finish();
        const std::vector<u8> bytes(map.mapped_span.begin(), map.mapped_span.begin() + plan.total);
        h.runtime->FreeDeferredStagingBuffer(map);
        return bytes;
    }

    void Watch(const Vulkan::Image& image) {
        h.scheduler->Finish();
        watch = {.image = image.Handle(),
                 .levels = levels,
                 .layers = layers,
                 .layouts = std::vector<VkImageLayout>(levels * layers, VK_IMAGE_LAYOUT_UNDEFINED),
                 .barriers = 0,
                 .wrong = 0,
                 .copied_layers = {}};
    }

    const AstcToBc3 settings;
    const u32 levels;
    const u32 layers;
    VideoCommon::ImageInfo info;
    Vulkan::BcBlockPlan blocks;
    std::vector<u8> guest;
    Harness h{false};
};

// A texture cache on the runtime of `h`, with `bytes` in the memory of a guest. Made on the heap,
// as Harness.
struct GuestTextures {
    static constexpr GPUVAddr GpuAddr = 0x100000;
    static constexpr DAddr CpuAddr = 0x10000;

    GuestTextures(Harness& h, std::span<const u8> bytes)
        : size{Common::AlignUp(bytes.size(), 0x10000)} {
        system.Initialize();
        process = std::make_unique<Kernel::KProcess>(system.Kernel());
        auto& table = process->GetPageTable().GetImpl();
        table.Resize(24, 12);
        u8* const backing = physical.GetPointerFromRaw<u8>(0x10000);
        std::memcpy(backing, bytes.data(), bytes.size());
        for (u64 page = 0; page < size / 0x1000; ++page) {
            table.entries.GetAndFault(CpuAddr / 0x1000 + page)
                .Store(false, Common::PageType::Memory, 1,
                       reinterpret_cast<uintptr_t>(backing) - CpuAddr);
        }
        process->GetMemory().SetCurrentPageTable(*process);
        asid = device.RegisterProcess(&process->GetMemory());
        device.BindInterface(&rasterizer);
        device.Map(CpuAddr, CpuAddr, size, asid);
        memory = std::make_shared<Tegra::MemoryManager>(system, device, 32, 1ULL << 31, 16);
        memory->BindRasterizer(&rasterizer);
        memory->Map(GpuAddr, CpuAddr, size, Tegra::PTEKind::PITCH, true);
        state.memory_manager = memory.get();
        state.payload.emplace(system, *memory, state);
        cache = std::make_unique<Vulkan::TextureCache>(*h.runtime, device);
        cache->CreateChannel(state);
        cache->BindToChannel(0);
    }
    ~GuestTextures() {
        cache.reset();
        memory.reset();
        device.Unmap(CpuAddr, size);
        device.UnregisterProcess(asid);
        system.Kernel().UnregisterKernelObject(process.get());
    }

    const u64 size;
    ScopedSystemTestContext context;
    Core::System system;
    Core::DeviceMemory physical;
    Tegra::MaxwellDeviceMemoryManager device{physical};
    Tegra::GPU gpu{system, false, false};
    Null::RasterizerNull rasterizer{gpu};
    std::unique_ptr<Vulkan::TextureCache> cache;
    std::unique_ptr<Kernel::KProcess> process;
    Core::Asid asid{};
    std::shared_ptr<Tegra::MemoryManager> memory;
    Tegra::Control::ChannelState state{0};
};

// Images at twice the guest's size.
struct TwiceTheSize {
    explicit TwiceTheSize(bool on) {
        if (on) {
            Settings::values.resolution_info = {.up_scale = 2, .up_factor = 2.0f,
                                                .down_factor = 0.5f, .active = true};
        }
    }
    ~TwiceTheSize() {
        Settings::values.resolution_info = info;
    }
    const Settings::ResolutionScalingInfo info = Settings::values.resolution_info;
};

// A depth and stencil image the GPU cleared, in a texture cache. Made on the heap, as Harness.
struct DrawnDepthStencil {
    static constexpr u32 Size = 256;
    using PixelFormat = VideoCore::Surface::PixelFormat;

    DrawnDepthStencil(PixelFormat format, bool scaled)
        : texel{format == PixelFormat::D32_FLOAT_S8_UINT
                    ? std::vector<u32>{std::bit_cast<u32>(1.0f), 0x5A}
                    : std::vector<u32>{format == PixelFormat::S8_UINT_D24_UNORM ? 0xFFFFFF5A
                                                                                : 0x5AFFFFFF}},
          guest_bytes{size_t{Size} * Size * texel.size() * sizeof(u32)}, scale{scaled} {
        VideoCommon::ImageInfo info;
        info.format = format;
        info.type = VideoCommon::ImageType::e2D;
        info.size = {Size, Size, 1};
        info.block = {0, 4, 0};
        info.layer_stride = VideoCommon::CalculateLayerStride(info);
        info.maybe_unaligned_layer_stride = VideoCommon::CalculateLayerSize(info);
        REQUIRE(VideoCommon::CalculateGuestSizeInBytes(info) == guest_bytes);
        id = Access::Insert(*guest.cache, info, GuestTextures::GpuAddr, GuestTextures::CpuAddr);
        Access::RegisterAllocation(*guest.cache, id);
        auto& image = Image();
        REQUIRE(image.CanPackDepthStencil() == (format != PixelFormat::D32_FLOAT_S8_UINT));
        h.runtime->TransitionImageLayout(image);
        if (scaled) {
            REQUIRE(image.ScaleUp());
        }
        h.scheduler->RequestOutsideRenderPassOperationContext();
        h.scheduler->Record([handle = image.Handle()](Vulkan::vk::CommandBuffer cmdbuf) {
            cmdbuf.ClearDepthStencilImage(
                handle, VK_IMAGE_LAYOUT_GENERAL, {.depth = 1.0f, .stencil = 0x5A},
                VkImageSubresourceRange{VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0,
                                        1, 0, 1});
        });
        Access::MarkDrawn(*guest.cache, id);
        h.scheduler->Finish();
    }

    /// Room for the bytes the guest gets, and none for the larger helper they are made in.
    void RefuseHelper() {
        h.staging->ReleaseMemory();
        refusals = 0;
        largest_buffer = guest_bytes;
    }
    Vulkan::Image& Image() {
        return Access::Get(*guest.cache, id);
    }
    bool Cached() const {
        return Access::Contains(*guest.cache, id);
    }
    bool GuestHolds(const std::vector<u32>& expected) {
        std::vector<u32> words(guest_bytes / sizeof(u32));
        guest.device.ReadBlockUnsafe(GuestTextures::CpuAddr, words.data(), guest_bytes);
        for (size_t i = 0; i < words.size(); ++i) {
            if (words[i] != expected[i % expected.size()]) {
                return false;
            }
        }
        return true;
    }

    using Access = VideoCommon::UploadMemoryTestAccess;
    /// The words of a texel as the guest has them.
    const std::vector<u32> texel;
    const size_t guest_bytes;
    const TwiceTheSize scale;
    Harness h;
    GuestTextures guest{h, std::vector<u8>(guest_bytes)};
    VideoCommon::ImageId id{};
};

} // Anonymous namespace

TEST_CASE("An upload buffer without memory is logged, but not at every try",
          "[video_core][vulkan][upload_staging_memory]") {
    const auto h = std::make_unique<Harness>();
    Tests::InitializeTestLog();
    Common::Log::SetGlobalFilter(Common::Log::Filter{Common::Log::Level::Error});
    Common::Log::SetRingCapacity(0);
    Common::Log::SetRingCapacity(256);
    SCOPE_EXIT {
        Common::Log::SetRingCapacity(0);
        Common::Log::Filter filter;
        filter.ParseFilterString(Settings::values.log_filter.GetValue());
        Common::Log::SetGlobalFilter(filter);
    };
    const auto lines = [](size_t size) {
        const std::string text = fmt::format("No memory for a {} byte staging buffer", size);
        return std::ranges::count_if(Common::Log::ReadRing(0), [&](const auto& line) {
            return line.text.find(text) != std::string::npos;
        });
    };
    constexpr size_t Small = 24 << 20;
    constexpr size_t Large = 48 << 20;
    no_memory = true;
    for (int i = 0; i < 3; ++i) {
        CHECK_THROWS_AS(h->runtime->UploadStagingBuffer(Small), std::bad_alloc);
        CHECK(lines(Small) == 1);
    }
    CHECK_THROWS_AS(h->runtime->UploadStagingBuffer(Large), std::bad_alloc);
    CHECK(lines(Large) == 1);
}

TEST_CASE("An upload buffer the device has no memory for is a std::bad_alloc",
          "[video_core][vulkan][upload_staging_memory]") {
    // More than the stream buffer holds (at most 16 MiB with the harness's divisor of 8), or it
    // would stand in for the buffer.
    constexpr size_t Size = 24 << 20;
    const auto h = std::make_unique<Harness>();
    const bool deferred = GENERATE(false, true);
    CAPTURE(deferred);
    refusals = 0;

    SECTION("no device memory") {
        no_memory = true;
        CHECK_THROWS_AS(h->runtime->UploadStagingBuffer(Size, deferred), std::bad_alloc);
        CHECK(refusals != 0);
        // With memory again, the next try gets it.
        no_memory = false;
        auto buffer = h->runtime->UploadStagingBuffer(Size, deferred);
        CHECK(buffer.mapped_span.size() >= Size);
        if (deferred) {
            h->runtime->FreeDeferredStagingBuffer(buffer);
        }
    }
    SECTION("another failure") {
        lost_device = true;
        try {
            static_cast<void>(h->runtime->UploadStagingBuffer(Size, deferred));
            FAIL("The buffer was made");
        } catch (const Vulkan::vk::Exception& exception) {
            CHECK(exception.GetResult() == VK_ERROR_DEVICE_LOST);
        }
        CHECK(refusals != 0);
    }
}

TEST_CASE("A staging buffer the device has no memory for is nothing, or an exception",
          "[video_core][vulkan][upload_staging_memory]") {
    constexpr size_t Size = 24 << 20;
    const auto h = std::make_unique<Harness>();
    const auto usage = GENERATE(Vulkan::MemoryUsage::DeviceLocal, Vulkan::MemoryUsage::Download);
    const bool deferred = GENERATE(false, true);
    CAPTURE(usage, deferred);
    refusals = 0;
    no_memory = true;
    CHECK_FALSE(h->staging->TryRequest(Size, usage, deferred));
    CHECK(refusals != 0);
    CHECK_THROWS_AS(h->staging->Request(Size, usage, deferred), Vulkan::vk::Exception);
    no_memory = false;
    auto buffer = h->staging->TryRequest(Size, usage, deferred);
    REQUIRE(buffer);
    CHECK(buffer->buffer != VK_NULL_HANDLE);
    if (deferred) {
        h->staging->FreeDeferred(*buffer);
    }
}

TEST_CASE("An ASTC array is transcoded in the batches the device has memory for",
          "[video_core][vulkan][upload_staging_memory]") {
    const auto array =
        std::make_unique<AstcArray>(VideoCore::Surface::PixelFormat::ASTC_2D_4X4_UNORM, 256, 9, 7);
    REQUIRE_FALSE(array->h.device->IsOptimalAstcSupported());

    Vulkan::Image whole(*array->h.runtime, array->info, 0x100000, 0);
    array->Watch(whole);
    array->Upload(whole, VK_WHOLE_SIZE);
    const std::vector<u8> expected = array->Download(whole);
    CHECK(refusals == 0);
    CHECK(watch.barriers != 0);
    CHECK(watch.copied_layers == std::vector<u32>{7});
    CHECK(watch.wrong == 0);

    // A layer's blocks take 87 KiB, in a buffer of 128 KiB.
    Vulkan::Image image(*array->h.runtime, array->info, 0x900000, 0);
    array->Watch(image);
    std::vector<u32> batches;
    SECTION("two layers at a time") {
        batches = {2, 2, 2, 1};
        array->Upload(image, 256 << 10);
        CHECK(refusals != 0);
        CHECK(False(image.flags & VideoCommon::ImageFlagBits::CpuModified));
    }
    SECTION("one layer at a time") {
        batches = {1, 1, 1, 1, 1, 1, 1};
        array->Upload(image, 128 << 10);
        CHECK(refusals != 0);
        CHECK(False(image.flags & VideoCommon::ImageFlagBits::CpuModified));
    }
    SECTION("not even one, until a later try") {
        // The texture cache keeps an image whose upload throws this for a later one.
        CHECK_THROWS_AS(array->Upload(image, 64 << 10), std::bad_alloc);
        CHECK(refusals != 0);
        batches = {7};
        array->Upload(image, VK_WHOLE_SIZE);
        CHECK(False(image.flags & VideoCommon::ImageFlagBits::CpuModified));
    }
    CHECK(array->Download(image) == expected);
    CHECK(watch.wrong == 0);
    CHECK(watch.copied_layers == batches);
}

TEST_CASE("An ASTC array decoded a layer at a time asks for one layer's blocks",
          "[video_core][vulkan][upload_staging_memory]") {
    // A layer's decode takes 85 MiB of the 128 MiB a batch may, and its blocks 16 MiB.
    const auto array =
        std::make_unique<AstcArray>(VideoCore::Surface::PixelFormat::ASTC_2D_8X8_UNORM, 4096, 1, 2);
    REQUIRE_FALSE(array->h.device->IsOptimalAstcSupported());
    Vulkan::Image image(*array->h.runtime, array->info, 0x100000, 0);
    array->Watch(image);
    array->Upload(image, 16 << 20);
    CHECK(refusals == 0);
    CHECK(False(image.flags & VideoCommon::ImageFlagBits::CpuModified));
    const std::vector<u8> bytes = array->Download(image);
    CHECK(watch.wrong == 0);
    CHECK(watch.copied_layers == std::vector<u32>{1, 1});
    // Each layer has the blocks it gets as an image of its own.
    const std::vector<u8> first = array->UploadAlone(0, 0x10000000);
    const std::vector<u8> second = array->UploadAlone(1, 0x20000000);
    CHECK(first != second);
    REQUIRE(bytes.size() == first.size() + second.size());
    CHECK(std::equal(first.begin(), first.end(), bytes.begin()));
    CHECK(std::equal(second.begin(), second.end(), bytes.begin() + first.size()));
}

TEST_CASE("The texture cache keeps an ASTC array without memory for a layer, and uploads it later",
          "[video_core][vulkan][upload_staging_memory]") {
    using Access = VideoCommon::UploadMemoryTestAccess;
    const auto array =
        std::make_unique<AstcArray>(VideoCore::Surface::PixelFormat::ASTC_2D_4X4_UNORM, 256, 9, 7);
    REQUIRE_FALSE(array->h.device->IsOptimalAstcSupported());

    const auto guest = std::make_unique<GuestTextures>(array->h, array->guest);
    auto& cache = *guest->cache;
    const auto id =
        Access::Insert(cache, array->info, GuestTextures::GpuAddr, GuestTextures::CpuAddr);
    auto& image = Access::Get(cache, id);
    REQUIRE(True(image.flags & VideoCommon::ImageFlagBits::CpuModified));
    array->Watch(image);

    // The guest's bytes fit in the stream buffer, and a layer's blocks take 128 KiB. The fused pass
    // needs no decode image, but the whole array's blocks in one buffer.
    const bool no_decode_image = GENERATE(false, true);
    CAPTURE(no_decode_image);
    refusals = 0;
    largest_buffer = (no_decode_image ? 128 : 64) << 10;
    no_storage_images = no_decode_image;
    CHECK_NOTHROW(Access::Refresh(cache, id));
    largest_buffer = VK_WHOLE_SIZE;
    no_storage_images = false;
    CHECK(refusals != 0);
    CHECK(Access::Uploads(cache) == 0);
    CHECK(True(image.flags & VideoCommon::ImageFlagBits::CpuModified));
    array->h.scheduler->Finish();
    CHECK(watch.copied_layers.empty());
    CHECK(std::ranges::all_of(
        watch.layouts, [](VkImageLayout layout) { return layout == VK_IMAGE_LAYOUT_GENERAL; }));

    Access::Refresh(cache, id);
    CHECK(Access::Uploads(cache) == 1);
    CHECK(False(image.flags & VideoCommon::ImageFlagBits::CpuModified));
    const std::vector<u8> bytes = array->Download(image);
    CHECK(watch.copied_layers == std::vector<u32>{7});
    CHECK(watch.wrong == 0);
    // Only now: before, it would leave a decode image to borrow.
    Vulkan::Image whole(*array->h.runtime, array->info, 0x900000, 0);
    array->Upload(whole, VK_WHOLE_SIZE);
    CHECK(bytes == array->Download(whole));
}

TEST_CASE("An ASTC array whose second batch fails keeps what the first one uses",
          "[video_core][vulkan][upload_staging_memory]") {
    using Access = VideoCommon::UploadMemoryTestAccess;
    const auto array =
        std::make_unique<AstcArray>(VideoCore::Surface::PixelFormat::ASTC_2D_4X4_UNORM, 256, 9, 7);
    REQUIRE_FALSE(array->h.device->IsOptimalAstcSupported());
    const auto upload_whole = [&array] {
        Vulkan::Image whole(*array->h.runtime, array->info, 0x900000, 0);
        array->Upload(whole, VK_WHOLE_SIZE);
        return array->Download(whole);
    };
    // The failed transcode makes its decode image, or takes the one an earlier transcode left.
    const bool new_decode_image = GENERATE(true, false);
    CAPTURE(new_decode_image);
    if (!new_decode_image) {
        upload_whole();
        array->h.staging->ReleaseMemory();
    }

    const auto guest = std::make_unique<GuestTextures>(array->h, array->guest);
    auto& cache = *guest->cache;
    const auto id =
        Access::Insert(cache, array->info, GuestTextures::GpuAddr, GuestTextures::CpuAddr);
    auto& image = Access::Get(cache, id);
    array->Watch(image);

    // Room for two layers' blocks. The first two layers are recorded when the lack of memory comes.
    largest_buffer = 256 << 10;
    array->h.runtime->before_transcode_group = [](u32 first_layer) {
        if (first_layer != 0) {
            throw std::bad_alloc{};
        }
    };
    views_destroyed = 0;
    CHECK_NOTHROW(Access::Refresh(cache, id));
    array->h.runtime->before_transcode_group = nullptr;
    CHECK(True(image.flags & VideoCommon::ImageFlagBits::CpuModified));
    // Nothing is submitted yet, so nothing that the commands use may be gone.
    CHECK(views_destroyed == 0);
    array->h.scheduler->Finish();
    CHECK(watch.copied_layers == std::vector<u32>{2});
    CHECK(std::ranges::all_of(
        watch.layouts, [](VkImageLayout layout) { return layout == VK_IMAGE_LAYOUT_GENERAL; }));

    // The block buffer went back to the pool, which can free it now that the GPU is done.
    CHECK(array->h.staging->CachedBytes(Vulkan::MemoryUsage::DeviceLocal) != 0);
    array->h.staging->ReleaseMemory();
    CHECK(array->h.staging->CachedBytes(Vulkan::MemoryUsage::DeviceLocal) == 0);
    // The next try uploads all the layers.
    Access::Refresh(cache, id);
    CHECK(False(image.flags & VideoCommon::ImageFlagBits::CpuModified));
    largest_buffer = VK_WHOLE_SIZE;
    const std::vector<u8> bytes = array->Download(image);
    CHECK(watch.copied_layers == std::vector<u32>{2, 2, 2, 2, 1});
    CHECK(watch.wrong == 0);
    CHECK(bytes == upload_whole());
}

TEST_CASE("An ASTC array whose first batch fails leaves no decode image without a layout",
          "[video_core][vulkan][upload_staging_memory]") {
    const auto array =
        std::make_unique<AstcArray>(VideoCore::Surface::PixelFormat::ASTC_2D_4X4_UNORM, 256, 9, 7);
    REQUIRE_FALSE(array->h.device->IsOptimalAstcSupported());
    Vulkan::Image image(*array->h.runtime, array->info, 0x100000, 0);
    // The first upload makes the decode image, and fails before a command uses it. If it stayed,
    // the next one would take it for an image that has a layout.
    const VkDeviceSize largest = GENERATE(VkDeviceSize{256 << 10}, VK_WHOLE_SIZE);
    CAPTURE(largest);
    array->h.runtime->before_transcode_group = [](u32) { throw std::bad_alloc{}; };
    views_destroyed = 0;
    CHECK_THROWS_AS(array->Upload(image, largest), std::bad_alloc);
    array->h.runtime->before_transcode_group = nullptr;
    CHECK(views_destroyed != 0);

    array->Upload(image, largest);
    const std::vector<u8> bytes = array->Download(image);
    Vulkan::Image whole(*array->h.runtime, array->info, 0x900000, 0);
    array->Upload(whole, VK_WHOLE_SIZE);
    CHECK(bytes == array->Download(whole));
}

TEST_CASE("An ASTC upload without memory leaves an earlier one's decode image alone",
          "[video_core][vulkan][upload_staging_memory]") {
    const auto array =
        std::make_unique<AstcArray>(VideoCore::Surface::PixelFormat::ASTC_2D_4X4_UNORM, 256, 9, 7);
    REQUIRE_FALSE(array->h.device->IsOptimalAstcSupported());
    std::vector<u8> expected;
    {
        Vulkan::Image whole(*array->h.runtime, array->info, 0x900000, 0);
        array->Upload(whole, VK_WHOLE_SIZE);
        expected = array->Download(whole);
    }
    Vulkan::Image first(*array->h.runtime, array->info, 0x100000, 0);
    Vulkan::Image second(*array->h.runtime, array->info, 0x500000, 0);
    array->Upload(first, 128 << 10);

    // The second borrows the first one's decode image, which the GPU may still be reading, and
    // finds no memory for its blocks. Upload waits for what is submitted, but the first one's last
    // encode is recorded after its submit, so it is still in the open tick.
    views_destroyed = 0;
    CHECK_THROWS_AS(array->Upload(second, 64 << 10), std::bad_alloc);
    CHECK(refusals != 0);
    CHECK(views_destroyed == 0);
    CHECK(array->Download(first) == expected);

    array->Upload(second, VK_WHOLE_SIZE);
    CHECK(array->Download(second) == expected);
}

TEST_CASE("The collector keeps a depth and stencil image it has no memory to pack",
          "[video_core][vulkan][collector_writeback]") {
    using Access = VideoCommon::UploadMemoryTestAccess;
    using VideoCore::Surface::PixelFormat;
    const auto format = GENERATE(PixelFormat::S8_UINT_D24_UNORM, PixelFormat::D24_UNORM_S8_UINT);
    const bool scaled = GENERATE(false, true);
    CAPTURE(format, scaled);
    const auto drawn = std::make_unique<DrawnDepthStencil>(format, scaled);
    auto& cache = *drawn->guest.cache;

    drawn->RefuseHelper();
    REQUIRE_NOTHROW(Access::Collect(cache));
    CHECK(refusals != 0);
    REQUIRE(drawn->Cached());
    CHECK(True(drawn->Image().flags & VideoCommon::ImageFlagBits::GpuModified));
    CHECK(drawn->Image().IsRescaled() == scaled);
    CHECK(drawn->GuestHolds({0}));

    largest_buffer = VK_WHOLE_SIZE;
    Access::Collect(cache);
    CHECK_FALSE(drawn->Cached());
    CHECK(drawn->GuestHolds(drawn->texel));
    // Both buffers went back to the pool.
    drawn->h.scheduler->Finish();
    drawn->h.staging->ReleaseMemory();
    CHECK(drawn->h.staging->CachedBytes(Vulkan::MemoryUsage::DeviceLocal) == 0);
    CHECK(drawn->h.staging->CachedBytes(Vulkan::MemoryUsage::Download) == 0);
}

TEST_CASE("The collector writes a D32S8 image back without memory for its scratch",
          "[video_core][vulkan][collector_writeback]") {
    using Access = VideoCommon::UploadMemoryTestAccess;
    const bool scaled = GENERATE(false, true);
    CAPTURE(scaled);
    const auto drawn = std::make_unique<DrawnDepthStencil>(
        VideoCore::Surface::PixelFormat::D32_FLOAT_S8_UINT, scaled);
    drawn->RefuseHelper();
    REQUIRE_NOTHROW(Access::Collect(*drawn->guest.cache));
    CHECK(refusals != 0);
    CHECK_FALSE(drawn->Cached());
    CHECK(drawn->GuestHolds(drawn->texel));
}

TEST_CASE("A guest read of a depth and stencil image without memory to pack it is an error",
          "[video_core][vulkan][collector_writeback]") {
    const auto drawn = std::make_unique<DrawnDepthStencil>(
        VideoCore::Surface::PixelFormat::D24_UNORM_S8_UINT, false);
    auto& cache = *drawn->guest.cache;
    SECTION("without memory") {
        drawn->RefuseHelper();
        // Not a quiet return: the reader would take the old bytes for the image's.
        CHECK_THROWS_AS(
            cache.DownloadMemory(GuestTextures::CpuAddr, drawn->guest_bytes),
            Vulkan::vk::Exception);
        CHECK(refusals != 0);
        CHECK(drawn->GuestHolds({0}));
    }
    SECTION("with memory") {
        cache.DownloadMemory(GuestTextures::CpuAddr, drawn->guest_bytes);
        CHECK(drawn->GuestHolds(drawn->texel));
    }
}

TEST_CASE("ETC2 and EAC images hold decoded texels on a device that can't sample them",
          "[video_core][vulkan][upload_staging_memory]") {
    using VideoCore::Surface::PixelFormat;
    struct Case {
        PixelFormat guest;
        PixelFormat host;
    };
    const auto [guest_format, host_format] = GENERATE(
        Case{PixelFormat::ETC2_RGB_UNORM, PixelFormat::A8B8G8R8_UNORM},
        Case{PixelFormat::ETC2_RGB_PTA_UNORM, PixelFormat::A8B8G8R8_UNORM},
        Case{PixelFormat::ETC2_RGBA_UNORM, PixelFormat::A8B8G8R8_UNORM},
        Case{PixelFormat::ETC2_RGB_SRGB, PixelFormat::A8B8G8R8_SRGB},
        Case{PixelFormat::ETC2_RGB_PTA_SRGB, PixelFormat::A8B8G8R8_SRGB},
        Case{PixelFormat::ETC2_RGBA_SRGB, PixelFormat::A8B8G8R8_SRGB},
        Case{PixelFormat::EAC_R11_UNORM, PixelFormat::R16_UNORM},
        Case{PixelFormat::EAC_R11_SNORM, PixelFormat::R16_SNORM},
        Case{PixelFormat::EAC_R11G11_UNORM, PixelFormat::R16G16_UNORM},
        Case{PixelFormat::EAC_R11G11_SNORM, PixelFormat::R16G16_SNORM});
    CAPTURE(guest_format);
    const auto h = std::make_unique<Harness>(false);
    REQUIRE_FALSE(h->device->IsOptimalEtc2Supported());

    VideoCommon::ImageInfo info;
    info.format = guest_format;
    info.type = VideoCommon::ImageType::e2D;
    info.size = {150, 93, 1};
    info.block = {0, 2, 0};
    info.resources = {3, 2};
    info.layer_stride = VideoCommon::CalculateLayerStride(info);
    info.maybe_unaligned_layer_stride = VideoCommon::CalculateLayerSize(info);
    std::vector<u8> guest(VideoCommon::CalculateGuestSizeInBytes(info));
    std::mt19937 rng{2};
    std::ranges::generate(guest, [&] { return static_cast<u8>(rng()); });
    const auto textures = std::make_unique<GuestTextures>(*h, guest);

    std::vector<u8> blocks(VideoCommon::CalculateUnswizzledSizeBytes(info));
    auto copies = VideoCommon::UnswizzleImage(*textures->memory, GuestTextures::GpuAddr, info,
                                              guest, blocks);
    std::vector<u8> expected(VideoCommon::CalculateConvertedSizeBytes(info));
    VideoCommon::ConvertImage(blocks, info, expected, copies);

    using Access = VideoCommon::UploadMemoryTestAccess;
    auto& cache = *textures->cache;
    const auto id = Access::Insert(cache, info, GuestTextures::GpuAddr, GuestTextures::CpuAddr);
    Access::Refresh(cache, id);
    CHECK(Access::Uploads(cache) == 1);
    Vulkan::Image& image = Access::Get(cache, id);
    CHECK(image.HostFormat() == host_format);
    CHECK(Access::ImageBytes(cache, id) == Common::AlignUp(expected.size(), 1024));
    const VideoCommon::ImageViewInfo view_info(VideoCommon::ImageViewType::e2DArray, guest_format,
                                               {{0, 0}, {3, 2}});
    const Vulkan::ImageView view(*h->runtime, view_info, id, image);
    CHECK(view.Handle(Shader::TextureType::ColorArray2D) != VK_NULL_HANDLE);

    auto map = h->runtime->DownloadStagingBuffer(expected.size(), true);
    image.DownloadMemory(map.buffer, map.offset, copies);
    h->scheduler->Finish();
    CHECK(std::memcmp(map.mapped_span.data(), expected.data(), expected.size()) == 0);
    h->runtime->FreeDeferredStagingBuffer(map);
}

TEST_CASE("Render targets keep the guest's size when a scaled copy gets no memory",
          "[video_core][vulkan][texture_cache][rescaling]") {
    using Access = VideoCommon::UploadMemoryTestAccess;
    struct Case {
        bool has_color;
        Tegra::DepthFormat depth;
        VkFormat refused;
    };
    const auto [has_color, depth, refused] =
        GENERATE(Case{true, Tegra::DepthFormat::Z32_FLOAT, VK_FORMAT_A8B8G8R8_UNORM_PACK32},
                 Case{true, Tegra::DepthFormat::Z32_FLOAT, VK_FORMAT_D32_SFLOAT},
                 // A shadow map
                 Case{false, Tegra::DepthFormat::Z16_UNORM, VK_FORMAT_D16_UNORM});
    const bool without_memory = GENERATE(true, false);
    CAPTURE(has_color, refused, without_memory);
    const auto previous = Settings::values.resolution_info;
    SCOPE_EXIT {
        Settings::values.resolution_info = previous;
    };
    Settings::values.resolution_info = {
        .up_scale = 2, .up_factor = 2.0f, .down_factor = 0.5f, .active = true};

    // Every word is a depth between 0 and 1, as a float or as two integers.
    constexpr u32 TargetBytes = TargetSize * TargetSize * 4;
    std::vector<f32> guest(TargetBytes * 2 / sizeof(f32));
    std::mt19937 rng{2694};
    std::ranges::generate(guest, [&] { return static_cast<f32>(rng() % 0xFFFF) / 0xFFFF; });
    const std::span guest_bytes{reinterpret_cast<const u8*>(guest.data()), TargetBytes * 2};
    const auto h = std::make_unique<Harness>();
    const auto textures = std::make_unique<GuestTextures>(*h, guest_bytes);
    auto& cache = *textures->cache;

    auto& regs = Access::Regs(cache);
    if (has_color) {
        regs.rt_control.count.Assign(1);
        regs.rt[0].address_low = static_cast<u32>(GuestTextures::GpuAddr);
        regs.rt[0].width = regs.rt[0].height = TargetSize;
        regs.rt[0].format = Tegra::RenderTargetFormat::A8B8G8R8_UNORM;
        regs.rt[0].tile_mode.block_height.Assign(4);
        regs.rt[0].depth.Assign(1);
    }
    regs.zeta_enable = 1;
    regs.zeta.address_low = static_cast<u32>(GuestTextures::GpuAddr) + TargetBytes;
    regs.zeta.format = depth;
    regs.zeta.tile_mode.block_height.Assign(4);
    regs.zeta_size.width = regs.zeta_size.height = TargetSize;
    regs.zeta_size.depth.Assign(1);
    regs.surface_clip.width.Assign(TargetSize);
    regs.surface_clip.height.Assign(TargetSize);

    no_scaled_copies = without_memory ? refused : VK_FORMAT_UNDEFINED;
    refusals = 0;
    const u32 size = without_memory ? TargetSize : TargetSize * 2;
    u32 asked = 0;
    for (u32 draw = 0; draw < 3; ++draw) {
        CAPTURE(draw);
        const Vulkan::Framebuffer& framebuffer = Access::Draw(cache);
        CHECK(framebuffer.RenderArea().width == size);
        CHECK(framebuffer.RenderArea().height == size);
        CHECK(framebuffer.IsRescaled() == !without_memory);
        const auto images = Access::BoundImages(cache);
        REQUIRE(images.size() == (has_color ? 2 : 1));
        for (const Vulkan::Image* image : images) {
            CHECK(image->IsRescaled() == !without_memory);
        }
        if (draw == 0) {
            asked = refusals;
            CHECK((asked != 0) == without_memory);
        }
        // The later draws don't ask again.
        CHECK(refusals == asked);
        h->scheduler->Finish();
        cache.TickFrame();
    }
    if (!without_memory) {
        return;
    }
    for (Vulkan::Image* const image : Access::BoundImages(cache)) {
        std::vector<u8> expected(image->unswizzled_size_bytes);
        const auto copies = VideoCommon::UnswizzleImage(
            *textures->memory, image->gpu_addr, image->info,
            guest_bytes.subspan(image->gpu_addr - GuestTextures::GpuAddr, image->guest_size_bytes),
            expected);
        auto map = h->runtime->DownloadStagingBuffer(expected.size(), true);
        image->DownloadMemory(map.buffer, map.offset, copies);
        h->scheduler->Finish();
        CHECK(std::memcmp(map.mapped_span.data(), expected.data(), expected.size()) == 0);
        h->runtime->FreeDeferredStagingBuffer(map);
    }
}
