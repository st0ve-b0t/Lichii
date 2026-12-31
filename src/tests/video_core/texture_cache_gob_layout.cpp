// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <latch>
#include <limits>
#include <memory>
#include <new>
#include <stdexcept>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "common/logging.h"
#include "common/page_table.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/device_memory.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/kernel.h"
#include "core/memory.h"
#include "tests/common/test_log.h"
#include "tests/core/system_test_context.h"
#include "tests/video_core/null_rasterizer.h"
#include "video_core/control/channel_state.h"
#include "video_core/engines/sw_blitter/blitter.h"
#include "video_core/gpu.h"
#include "video_core/nx2.h"
#include "video_core/renderer_null/null_rasterizer.h"
#include "video_core/texture_cache/descriptor_table.h"
#include "video_core/texture_cache/texture_cache.h"
#include "video_core/textures/decoders.h"

namespace {

TEST_CASE("Kept descriptor bytes detect in-place edits across page boundaries",
          "[video_core][texture_cache][descriptor_snapshot]") {
    constexpr size_t page_size = Core::Memory::LICHII_PAGESIZE;
    constexpr GPUVAddr base = page_size - 2;
    struct Memory {
        std::array<u8, page_size * 2> bytes{};

        const u8* GetPointer(GPUVAddr addr) const { return bytes.data() + addr; }
        void ReadBlockUnsafe(GPUVAddr addr, void* target, size_t size) const {
            std::memcpy(target, GetPointer(addr), size);
        }
    } memory;
    VideoCommon::DescriptorTable<u32> table;
    table.Refresh(base, 4);
    REQUIRE(table.Read(memory, 0).second);
    REQUIRE(table.Read(memory, 1).second);
    REQUIRE(table.Read(memory, 3).second);
    VideoCommon::DescriptorTable<u32>::Snapshot snapshot;
    const auto capture = [&] {
        std::array indices{3U, 0U, 1U, 0U};
        table.CaptureSnapshot(indices, snapshot);
    };
    capture();
    REQUIRE(table.MatchesSnapshot(memory, snapshot));

    memory.bytes[base + 2 * sizeof(u32)] = 1;
    CHECK(table.MatchesSnapshot(memory, snapshot));
    memory.bytes[page_size] = 1;
    CHECK_FALSE(table.MatchesSnapshot(memory, snapshot));
    REQUIRE(table.Read(memory, 0).second);
    CHECK_FALSE(table.MatchesSnapshot(memory, snapshot));
    capture();
    CHECK(table.MatchesSnapshot(memory, snapshot));
    table.Retry(1);
    capture();
    CHECK_FALSE(table.MatchesSnapshot(memory, snapshot));
}

struct TestBufferType {};

struct TestAsyncBuffer {
    std::span<u8> mapped_span;
    size_t offset{};
    TestBufferType buffer{};
};

struct TestImage;

struct TestRuntime {
    std::function<void(std::span<const u8>, std::span<const VideoCommon::BufferImageCopy>)>
        inspect_upload;

    TestAsyncBuffer DownloadStagingBuffer(size_t size, bool deferred = false) {
        REQUIRE((deferred || immediate_downloads));
        ++downloads;
        download_bytes += size;
        if (separate_downloads) {
            // Several held at once (the collector's write-back batch): one buffer each, as many
            // as max_reserved allows, as a staging pool out of memory would.
            if (reserved_downloads >= max_reserved) {
                throw std::runtime_error("no memory for a staging buffer");
            }
            ++reserved_downloads;
            return {download_buffers.emplace_back(size)};
        }
        staging.assign(download_staging_offset + size, download_staging_fill);
        return {staging, download_staging_offset};
    }
    std::optional<TestAsyncBuffer> TryDownloadStagingBuffer(size_t size) {
        if (no_download_memory || downloads >= max_downloads) {
            ++refused_downloads;
            return std::nullopt;
        }
        return DownloadStagingBuffer(size, true);
    }
    void FreeDeferredStagingBuffer(TestAsyncBuffer&) {
        if (separate_downloads) {
            REQUIRE(reserved_downloads > 0);
            --reserved_downloads;
        }
        staging.clear();
        freed_staging_tick = CurrentTick();
    }
    struct OutOfDeviceMemory : std::exception {};
    static bool IsOutOfMemory(const std::exception_ptr& error) {
        try {
            std::rethrow_exception(error);
        } catch (const std::bad_alloc&) {
            return true;
        } catch (const OutOfDeviceMemory&) {
            return true;
        } catch (...) {
            return false;
        }
    }
    TestAsyncBuffer UploadStagingBuffer(size_t size, bool deferred = false) {
        // Only the uploads' own tests stage at once, and the ones that allow CPU uploads.
        REQUIRE((deferred || immediate_staging || allow_cpu_uploads));
        if (staging_throws) {
            // As staging that could not be had.
            throw std::bad_alloc{};
        }
        staging.resize(size);
        return {staging};
    }
    void AccelerateImageUpload(auto& image, const TestAsyncBuffer&,
                               std::span<const VideoCommon::SwizzleParameters>, u32, u32) {
        ++unswizzle_uploads;
        uploaded.push_back(image.gpu_addr);
    }
    void InsertUploadMemoryBarrier() {}
    // UploadLayers uploads only with this (the CompactLayers path).
    void AccelerateImageUploadLayers(TestImage&, const TestAsyncBuffer&,
                                     std::span<const VideoCommon::SwizzleParameters>,
                                     std::span<const u32>) {}
    // A pooled image whose first use defines none of it (LeaveWithoutContents).
    template <class I>
    void TransitionImageLayout(I&) {
        ++transitions;
    }
    template <class I>
    VideoCommon::RecycledFill DefineRecycledContents(I&, bool may_allocate) {
        ++defined_calls;
        defined_may_allocate = may_allocate;
        if (define_throws) {
            throw std::bad_alloc{};
        }
        return defines ? VideoCommon::RecycledFill::Zeroed : VideoCommon::RecycledFill::Left;
    }
    bool immediate_staging{};
    bool immediate_downloads{};
    bool staging_throws{};
    bool no_download_memory{};
    u32 max_downloads{std::numeric_limits<u32>::max()};
    u32 refused_downloads{};
    /// Downloads that find memory for what they need besides their staging buffer.
    u32 max_helpers{std::numeric_limits<u32>::max()};
    u32 helpers{};
    u32 refused_helpers{};
    u32 transitions{};
    u32 defined_calls{};
    bool defined_may_allocate{};
    bool defines = true;
    bool define_throws{};
    bool CanUploadMSAA() const {
        return true;
    }
    bool CanReportMemoryUsage() const { return true; }
    u64 device_memory_usage{};
    u64 GetDeviceMemoryUsage() const {
        return device_memory_usage;
    }
    void TickFrame() {}
    u64 CurrentTick() const { return current_tick; }
    bool IsFree(u64 tick) const { return completed_tick >= tick; }
    void FlushDeferredClear() {
        deferred_clear_thread = std::this_thread::get_id();
        ++deferred_clear_flushes;
    }
    std::thread::id deferred_clear_thread{};
    u32 deferred_clear_flushes{};
    bool allow_framebuffers{};
    void Finish() {
        if (!allow_finish) {
            FAIL("A texture lookup must not wait for the GPU");
        }
        ++finishes;
        if (immediate_downloads) {
            completed_tick = current_tick;
        }
    }

    bool HasBrokenTextureViewFormats() const {
        return false;
    }
    bool HasNativeBgr() const {
        return false;
    }
    // Reached by UpdateRenderTargets' paths; none of these tests converts images.
    bool CutsAttachmentlessRenderArea() const noexcept {
        return false;
    }
    // TransitionImageLayout and CanUploadMSAA are the pool's, above.
    std::optional<std::vector<VideoCommon::ImageCopy>> image_copies;
    void CopyImage(auto& dst, auto& src, std::span<const VideoCommon::ImageCopy> copies) {
        REQUIRE(image_copies.has_value());
        CHECK((dst.flags & VideoCommon::ImageFlagBits::Rescaled) ==
              (src.flags & VideoCommon::ImageFlagBits::Rescaled));
        image_copies->insert(image_copies->end(), copies.begin(), copies.end());
    }
    struct MsaaCopy {
        u32 dst_samples;
        u32 src_samples;
        VideoCommon::Extent3D extent;
    };
    std::optional<std::vector<MsaaCopy>> msaa_copies;
    void CopyImageMSAA(auto& dst, auto& src, std::span<const VideoCommon::ImageCopy> copies) {
        if (!msaa_copies.has_value()) {
            FAIL("Unexpected multisampled image copy");
        }
        for (const auto& copy : copies) {
            msaa_copies->push_back({dst.info.num_samples, src.info.num_samples, copy.extent});
        }
    }
    bool ShouldReinterpret(auto&, auto&) {
        return false;
    }
    void ReinterpretImage(auto&, auto&, auto) {
        FAIL("Unexpected image reinterpretation");
    }
    void ConvertImage(auto*, auto&, auto&) {
        FAIL("Unexpected image conversion");
    }
    std::vector<u8> staging;
    u8 download_staging_fill{};
    size_t download_staging_offset{};
    u64 current_tick{1};
    u64 completed_tick{};
    u64 freed_staging_tick{};
    u32 downloads{};
    size_t download_bytes{};
    u32 unswizzle_uploads{};
    /// Every image uploaded, by address. A CPU decode upload fails the test unless
    /// allow_cpu_uploads is set.
    std::vector<GPUVAddr> uploaded;
    bool allow_cpu_uploads{};
    /// The collector's tests: it may wait for the GPU (counted), and its downloads get their own
    /// buffers.
    bool allow_finish{};
    u32 finishes{};
    bool separate_downloads{};
    std::deque<std::vector<u8>> download_buffers;
    size_t reserved_downloads{};
    size_t max_reserved{std::numeric_limits<size_t>::max()};
    /// The images whose scaled copy gets no memory, and how often one was asked for.
    std::function<bool(const VideoCommon::ImageBase&)> refuses_scaled_copy;
    u32 refused_scaled_copies{};
};

// Makes TestImage::UploadMemory throw bad_alloc (the upload's out-of-memory catches).
bool g_upload_throws = false;

// Lets TestImage::ScaleUp and ScaleDown change the image's scale.
bool g_images_scale = false;

struct TestImage : VideoCommon::ImageBase {
    TestImage(TestRuntime& runtime_, const VideoCommon::ImageInfo& image_info, GPUVAddr gpu_address,
              DAddr cpu_address)
        : ImageBase{image_info, gpu_address, cpu_address}, runtime{&runtime_} {}
    explicit TestImage(const VideoCommon::NullImageParams& params) : ImageBase{params} {}
    TestImage(TestImage&&) = default;
    TestImage& operator=(TestImage&&) = default;
    void DownloadMemory(const TestAsyncBuffer& map,
                        std::span<const VideoCommon::BufferImageCopy>) {
        auto dest = map.mapped_span.subspan(map.offset);
        REQUIRE(dest.size() >= gpu_bytes.size());
        std::ranges::copy(gpu_bytes, dest.begin());
    }
    bool TryDownloadMemory(const TestAsyncBuffer& map,
                           std::span<const VideoCommon::BufferImageCopy> copies) {
        if (runtime->helpers >= runtime->max_helpers) {
            ++runtime->refused_helpers;
            return false;
        }
        ++runtime->helpers;
        DownloadMemory(map, copies);
        return true;
    }
    void DownloadMemory(std::span<TestBufferType> buffers, std::span<size_t> offsets,
                        std::span<const VideoCommon::BufferImageCopy> copies) {
        REQUIRE(buffers.size() == 2);
        REQUIRE(offsets.size() == 2);
        const size_t bpp = VideoCore::Surface::BytesPerBlock(info.format);
        REQUIRE(bpp != 0);
        for (const auto& copy : copies) {
            const size_t row_bytes = size_t{copy.image_extent.width} * bpp;
            const size_t row_pitch =
                (copy.buffer_row_length != 0 ? size_t{copy.buffer_row_length}
                                             : size_t{copy.image_extent.width}) *
                bpp;
            for (u32 y = 0; y < copy.image_extent.height; ++y) {
                const size_t src_off = static_cast<size_t>(y) * row_bytes;
                const size_t dst_off =
                    offsets[1] + copy.buffer_offset + static_cast<size_t>(y) * row_pitch;
                REQUIRE(src_off + row_bytes <= gpu_bytes.size());
                REQUIRE(dst_off + row_bytes <= runtime->staging.size());
                std::memcpy(runtime->staging.data() + dst_off, gpu_bytes.data() + src_off,
                            row_bytes);
            }
        }
    }
    void UploadMemory(const TestAsyncBuffer& map,
                      std::span<const VideoCommon::BufferImageCopy> copies) {
        if (g_upload_throws) {
            // As an upload whose conversion or staging could not allocate.
            throw std::bad_alloc{};
        }
        if (runtime == nullptr || !runtime->allow_cpu_uploads) {
            FAIL("Unexpected CPU decode upload");
        }
        if (runtime->inspect_upload) {
            runtime->inspect_upload(map.mapped_span, copies);
        }
        if (True(flags & VideoCommon::ImageFlagBits::SparseTiles)) {
            constexpr u32 bytes_per_texel = 4;
            gpu_bytes.resize(info.size.width * info.size.height * bytes_per_texel);
            for (const auto& copy : copies) {
                for (u32 y = 0; y < copy.image_extent.height; ++y) {
                    const auto src =
                        copy.buffer_offset + y * copy.buffer_row_length * bytes_per_texel;
                    const auto dst =
                        ((copy.image_offset.y + y) * info.size.width + copy.image_offset.x) *
                        bytes_per_texel;
                    std::ranges::copy(
                        map.mapped_span.subspan(src, copy.image_extent.width * bytes_per_texel),
                        gpu_bytes.begin() + dst);
                }
            }
        }
        runtime->uploaded.push_back(gpu_addr);
    }
    std::vector<u32> BindLayers(std::span<const u32> layers) {
        layer_binds.emplace_back(layers.begin(), layers.end());
        memory_refused_layers.clear();
        std::vector<u32> bound;
        for (const u32 layer : layers) {
            if (!bound_layers.contains(layer)) {
                if (bound_layers.size() + memory_refused_layers.size() >= layer_cap) {
                    continue;
                }
                if (!memory_refused_layers.empty()) {
                    memory_refused_layers.push_back(layer);
                    continue;
                }
                if (refused_layer_binds != 0) {
                    --refused_layer_binds;
                    memory_refused_layers.push_back(layer);
                    continue;
                }
                bound_layers.insert(layer);
            }
            bound.push_back(layer);
        }
        return bound;
    }
    u64 SparseBoundBytes() const {
        return bound_layers.size() * u64{info.layer_stride};
    }
    bool BindTiles(std::span<const VideoCommon::LevelRect>) {
        ++tile_bind_attempts;
        return !std::exchange(refuse_next_tile_bind, false);
    }
    bool BackTilesWhole() {
        if (!BindTiles({})) {
            return false;
        }
        shares_zero_tile = false;
        std::ranges::fill(gpu_bytes, 0);
        return true;
    }
    bool SparseTilesShareZeroBlock() const {
        return shares_zero_tile;
    }
    u32 SparseTileWidth() const {
        return 16;
    }
    u32 SparseTileHeight() const {
        return 8;
    }
    s32 SparseTailLevel() const {
        return info.resources.levels;
    }
    bool ScaleUp(bool = false) {
        if (!g_images_scale || True(flags & VideoCommon::ImageFlagBits::Rescaled)) {
            return false;
        }
        if (runtime->refuses_scaled_copy && runtime->refuses_scaled_copy(*this)) {
            ++runtime->refused_scaled_copies;
            scale_refused = true;
            return false;
        }
        flags |= VideoCommon::ImageFlagBits::Rescaled;
        ++scale_ups;
        return true;
    }
    bool ScaleDown(bool = false) {
        if (!g_images_scale || False(flags & VideoCommon::ImageFlagBits::Rescaled)) {
            return false;
        }
        flags &= ~VideoCommon::ImageFlagBits::Rescaled;
        ++scale_downs;
        return true;
    }
    bool CanPackDepthStencil() const noexcept {
        if (!can_pack_depth_stencil || info.num_samples > 1) {
            return false;
        }
        return info.format == VideoCore::Surface::PixelFormat::D24_UNORM_S8_UINT ||
               info.format == VideoCore::Surface::PixelFormat::S8_UINT_D24_UNORM;
    }
    TestRuntime* runtime{};
    u64 allocation_tick{};
    std::vector<u8> gpu_bytes;
    std::shared_ptr<int> lifetime;
    u32 tile_bind_attempts{};
    bool refuse_next_tile_bind{};
    bool shares_zero_tile{};
    std::vector<std::vector<u32>> layer_binds;
    std::set<u32> bound_layers;
    size_t layer_cap{std::numeric_limits<size_t>::max()};
    u32 refused_layer_binds{};
    std::vector<u32> memory_refused_layers;
    bool can_pack_depth_stencil = true;
    u32 scale_ups{};
    u32 scale_downs{};
};

struct TestImageView : VideoCommon::ImageViewBase {
    TestImageView(TestRuntime&, const VideoCommon::ImageViewInfo& info, VideoCommon::ImageId id,
                  TestImage& image, const Common::SlotVector<TestImage>&)
        : ImageViewBase{info, image.info, id, image.gpu_addr} {}
    TestImageView(TestRuntime&, const VideoCommon::ImageInfo& info,
                  const VideoCommon::ImageViewInfo& view_info, GPUVAddr addr)
        : ImageViewBase{info, view_info, addr} {}
    TestImageView(TestRuntime&, const VideoCommon::ImageInfo& info,
                  const VideoCommon::ImageViewInfo& view_info)
        : ImageViewBase{info, view_info, 0} {}
    TestImageView(TestRuntime&, const VideoCommon::NullImageViewParams& params)
        : ImageViewBase{params} {}
    TestImageView(TestImageView&&) = default;
    TestImageView& operator=(TestImageView&&) = default;
};

struct TestSampler {
    TestSampler(TestRuntime&, const Tegra::Texture::TSCEntry&) {}
};

struct TestImageAlloc {
    std::vector<VideoCommon::ImageId> images;
};

struct TestFramebuffer {
    TestFramebuffer() = default;
    TestFramebuffer(TestRuntime& runtime, auto, auto, auto) {
        if (!runtime.allow_framebuffers) {
            FAIL("Unexpected framebuffer");
        }
    }
};

struct Policy {
    using Runtime = TestRuntime;
    using Image = TestImage;
    using ImageAlloc = TestImageAlloc;
    using ImageView = TestImageView;
    using Sampler = TestSampler;
    using Framebuffer = TestFramebuffer;
    using AsyncBuffer = TestAsyncBuffer;
    using BufferType = TestBufferType;
    static constexpr bool ENABLE_VALIDATION = false;
    static constexpr bool FRAMEBUFFER_BLITS = false;
    static constexpr bool HAS_EMULATED_COPIES = false;
    static constexpr bool HAS_DEVICE_MEMORY_INFO = false;
    static constexpr bool IMPLEMENTS_ASYNC_DOWNLOADS = true;
    static constexpr bool HAS_MSAA_DOWNLOADS = false;
};

template <bool Enabled>
struct LayerUploadPolicy : Policy {
    struct Runtime : TestRuntime {
        void AccelerateImageUploadLayers();
    };
};

// TestRuntime has the layer path (lichii#1955's CompactLayers tests); this one hides it, like a
// runtime without it.
struct NoLayerUploadPolicy : Policy {
    struct Runtime : TestRuntime {
    private:
        using TestRuntime::AccelerateImageUploadLayers;
    };
};

using Cache = VideoCommon::TextureCache<Policy>;

VideoCommon::ImageInfo MakeInfo() {
    VideoCommon::ImageInfo info{};
    info.type = VideoCommon::ImageType::e2D;
    info.format = VideoCore::Surface::PixelFormat::A8B8G8R8_UNORM;
    info.size = {64, 64, 1};
    info.resources = {1, 1};
    info.block = {0, 0, 0};
    info.num_samples = 1;
    return info;
}

} // namespace

namespace VideoCommon {

struct TextureCacheTestAccess {
    template <class C>
    static bool TryUnmap(C& cache, size_t as_id, GPUVAddr addr, u64 size, bool can_download) {
        return cache.TryUnmapGPUMemory(as_id, addr, size, can_download);
    }
    template <class C, class I>
    static void UploadLayer(C& cache, I& image, u32 layer) {
        cache.UploadLayers(image, std::array{layer});
    }

    template <class C>
    static constexpr auto FirstRecycledCase() {
        return C::RecycledCase::StaleSkip;
    }
    template <class C>
    static void LeaveWithoutContents(C& cache, ImageId id, bool recycled, bool may_allocate) {
        cache.LeaveWithoutContents(cache.slot_images[id], recycled, C::RecycledCase::StaleSkip,
                                   may_allocate);
    }
    template <class C>
    static u64 RecycledDefined(const C& cache) {
        return cache.tc_recycled_defined[static_cast<size_t>(C::RecycledCase::StaleSkip)];
    }
    template <class C>
    static u64 RecycledLeft(const C& cache) {
        return cache.tc_recycled_left;
    }
    template <class C>
    static u64 RecycledDefinedIn(const C& cache, typename C::RecycledCase what) {
        return cache.tc_recycled_defined[static_cast<size_t>(what)];
    }
    template <class C>
    static void RefreshContents(C& cache, ImageId id) {
        cache.RefreshContents(cache.slot_images[id], id);
    }
    template <class C>
    static void MarkStale(C& cache, DAddr addr, u64 size) {
        cache.stale_pages.Mark(addr, size, [](DAddr, u64) {});
    }
    template <class C>
    static bool IsStale(const C& cache, DAddr addr, u64 size) {
        return cache.stale_pages.IsAll(addr, size);
    }
    template <class C>
    static void BackOffUploads(C& cache) {
        cache.host_oom_retry_frame = cache.frame_tick + 100;
    }
    template <class P>
    static bool UploadsByLayer(const ImageBase& image) {
        return TextureCache<P>::UploadsByLayer(image);
    }
    template <class C, class F>
    static void ForEachSparseSegment(C& cache, ImageBase& image, F&& func) {
        cache.ForEachSparseSegment(image, std::forward<F>(func));
    }
    template <class C>
    static ImageId Insert(C& cache, const ImageInfo& info, GPUVAddr gpu_addr, DAddr cpu_addr) {
        const auto id = cache.slot_images.insert(cache.runtime, info, gpu_addr, cpu_addr);
        cache.RegisterImage(id);
        return id;
    }
    template <class C>
    static ImageId Find(C& cache, const ImageInfo& info, GPUVAddr gpu_addr) {
        bool retry = false;
        return cache.FindImage(info, gpu_addr, RelaxedOptions{}, &retry);
    }
    template <class C>
    static ImageId ImageForView(C& cache, const TICEntry& tic) {
        bool retry = false;
        const auto view = cache.CreateImageView(tic, retry);
        return view ? cache.slot_image_views[view].image_id : ImageId{};
    }
    /// The image a draw reads through the bound texture pool's entry.
    template <class C>
    static ImageId Sample(C& cache, u32 index) {
        const auto view = cache.VisitImageView(index, false);
        return view ? cache.slot_image_views[view].image_id : ImageId{};
    }
    template <class C>
    static ImageId FindOrInsert(C& cache, const ImageInfo& info, GPUVAddr gpu_addr, bool& retry) {
        return cache.FindOrInsertImage(info, gpu_addr, RelaxedOptions{}, &retry);
    }
    template <class C>
    static ImageId Join(C& cache, const ImageInfo& info, GPUVAddr gpu_addr, DAddr cpu_addr) {
        return cache.JoinImages(info, gpu_addr, cpu_addr);
    }
    template <class C>
    static void Arm(C& cache, DAddr page) {
        cache.read_trapped_ranges.Arm(page, 0x1000);
    }
    /// Whether the next GPU write to this page would make the core trap reads of it again.
    template <class C>
    static bool WouldArm(C& cache, DAddr page) {
        const bool arms = cache.read_trapped_ranges.Arm(page, 0x1000);
        if (arms) {
            cache.read_trapped_ranges.Subtract(page, 0x1000);
        }
        return arms;
    }
    template <class C>
    static void WriteGpu(C& cache, ImageId id, std::vector<u8> bytes) {
        auto& image = cache.slot_images[id];
        image.gpu_bytes = std::move(bytes);
        image.flags &= ~ImageFlagBits::CpuModified;
        cache.MarkModification(image);
    }
    /// Makes `alias` an alias of `id` that the GPU wrote since, over one layer of `id`.
    template <class C>
    static void AliasNewerLayer(C& cache, ImageId id, ImageId alias, u32 layer) {
        ImageCopy copy{};
        copy.dst_subresource.base_layer = static_cast<s32>(layer);
        copy.extent = cache.slot_images[alias].info.size;
        cache.slot_images[id].aliased_images.push_back({.copies = {copy}, .id = alias});
        cache.slot_images[alias].aliased_images.push_back({.copies = {copy}, .id = id});
        cache.MarkModification(cache.slot_images[alias]);
    }
    template <class C>
    static bool RetriesRefusedLayers(const C& cache, ImageId id) {
        return std::ranges::find(cache.refused_layer_images, id) !=
               cache.refused_layer_images.end();
    }
    /// The images registered over [addr, addr + size).
    template <class C>
    static size_t ImagesIn(C& cache, DAddr addr, size_t size) {
        size_t count = 0;
        cache.ForEachImageInRegion(addr, size, [&count](ImageId, ImageBase&) {
            ++count;
            return false;
        });
        return count;
    }
    /// One collector run as if device memory had run out, past the eviction age of every image.
    template <class C>
    static void CollectOutOfMemory(C& cache) {
        cache.frame_tick += 1000;
        cache.RunGarbageCollector(true, false);
    }
    template <class C>
    static void AdvanceFrames(C& cache, u64 frames) {
        cache.frame_tick += frames;
    }
    /// The write-back of `overlap` that making `made` over it starts.
    template <class C>
    static void WriteBackOverlap(C& cache, ImageId made, ImageId overlap) {
        cache.join_bad_overlap_ids.assign(1, overlap);
        cache.WriteBackBadOverlaps(made);
        cache.join_bad_overlap_ids.clear();
    }
    template <class C>
    static size_t WaitingWritebacks(const C& cache) {
        return cache.async_overlap_downloads.size();
    }
    template <class C>
    static void PollWritebacks(C& cache) {
        cache.FinishAsyncOverlapDownloads(false);
    }
    template <class C>
    static ImageId CallDmaImageId(C& cache, const Tegra::DMA::ImageOperand& operand,
                                  const Tegra::DMA::ImageCopy& copy_info,
                                  const Tegra::DMA::BufferOperand& buffer_operand,
                                  bool is_upload) {
        return cache.DmaImageId(operand, copy_info, buffer_operand, is_upload);
    }
    template <class C>
    static bool IsDmaDownloaded(const C& cache, ImageId id) {
        return cache.slot_images[id].info.dma_downloaded;
    }
    template <class C>
    static const ImageInfo& Info(C& cache, ImageId id) {
        return cache.slot_images[id].info;
    }
    template <class C>
    static void CacheLutView(C& cache, ImageId id, const Tegra::Texture::TICEntry& tic) {
        auto& channel = *cache.channel_state;
        auto& image = cache.slot_images[id];
        const auto view = cache.FindOrEmplaceImageView(id, ImageViewInfo{tic, 0});
        image.xenoblade_gob_view = true;
        channel.image_views.emplace(tic, view);
        cache.image_view_descriptors[view].emplace_back(cache.current_channel_id, tic);
    }
    template <class C>
    static bool HasCachedView(C& cache, const Tegra::Texture::TICEntry& tic) {
        return cache.channel_state->image_views.contains(tic);
    }
    template <class C>
    static auto& ImageTable(C& cache) {
        return cache.channel_state->graphics_image_table;
    }
    template <class C>
    static auto& SamplerTable(C& cache) {
        return cache.channel_state->graphics_sampler_table;
    }
    template <class C>
    static u64 DescriptorRevision(C& cache) {
        return cache.channel_state->graphics_image_table.changes;
    }
    template <class C>
    static void LinkOverlap(C& cache, ImageId left, ImageId right) {
        cache.slot_images[left].overlapping_images.push_back(right);
        cache.slot_images[right].overlapping_images.push_back(left);
    }
    template <class C>
    static void RegisterAllocation(C& cache, ImageId id) {
        const auto alloc = cache.slot_image_allocs.insert();
        cache.image_allocs_table.emplace(cache.slot_images[id].gpu_addr, alloc);
        cache.slot_image_allocs[alloc].images.push_back(id);
    }
    template <class C>
    static void Delete(C& cache, ImageId id) {
        RegisterAllocation(cache, id);
        cache.UnregisterImage(id);
        cache.DeleteImage(id);
    }
    template <class C>
    static auto& Image(C& cache, ImageId id) {
        return cache.slot_images[id];
    }
    template <class C>
    static std::vector<u64> TraceImageSizes(C& cache) {
        std::vector<u64> sizes;
        cache.ForEachTracedImage([&](const auto&, u64 bytes) { sizes.push_back(bytes); });
        std::ranges::sort(sizes);
        return sizes;
    }
    template <class C>
    static void PrepareRead(C& cache, ImageId id) {
        cache.PrepareImage(id, false, false);
    }
    template <class C>
    static void PrepareWrite(C& cache, ImageId id) {
        cache.PrepareImage(id, true, false);
    }
    template <class C>
    static void PrepareRenderTargetWrite(C& cache, ImageId id) {
        cache.drawing_render_targets = true;
        cache.PrepareImage(id, true, false);
        cache.drawing_render_targets = false;
    }
    template <class C>
    static void ScheduleDecode(C& cache, ImageId id, size_t bytes) {
        cache.slot_images[id].flags |= ImageFlagBits::IsDecoding;
        cache.slot_images[id].flags &= ~ImageFlagBits::CpuModified;
        auto decode = std::make_unique<AsyncDecodeContext>();
        decode->image_id = id;
        auto* context = decode.get();
        cache.async_decodes.push_back(std::move(decode));
        cache.ScheduleAsyncDecode(context, bytes, {}, cache.slot_images[id].info, {});
    }
    template <class C>
    static void QueueDecode(C& cache, ImageId id) {
        auto& image = cache.slot_images[id];
        image.flags &= ~ImageFlagBits::CpuModified;
        image.flags |= ImageFlagBits::Converted | ImageFlagBits::ZeroFilled;
        cache.QueueAsyncDecode(image, id);
    }
    template <class C>
    static void BlockDecoder(C& cache, std::latch& release) {
        cache.texture_decode_worker.QueueWork([&release] { release.wait(); });
    }
    template <class C>
    static void WaitForDecodes(C& cache) {
        cache.texture_decode_worker.WaitForRequests();
    }
    template <class C>
    static void ApplyDecodes(C& cache) {
        cache.TickAsyncDecode();
        CHECK(cache.async_decodes.empty());
    }
    template <class C>
    static ImageViewId View(C& cache, ImageId id, ImageViewType type = ImageViewType::e2D) {
        const auto& info = cache.slot_images[id].info;
        return cache.FindOrEmplaceImageView(id, ImageViewInfo{type, info.format});
    }
    template <class C>
    static void MakeFramebuffer(C& cache, const std::array<ImageViewId, NUM_RT>& colors) {
        RenderTargets key{};
        key.color_buffer_ids = colors;
        (void)cache.GetFramebufferId(key);
    }
    template <class C>
    static auto& Regs(C& cache) {
        return cache.maxwell3d->regs;
    }
    /// Binds these targets as they are (no lookup from the registers), then runs a clear's
    /// UpdateRenderTargets.
    template <class C>
    static void ClearBound(C& cache, const std::array<ImageViewId, NUM_RT>& colors,
                           ImageViewId depth) {
        cache.render_targets.color_buffer_ids = colors;
        cache.render_targets.depth_buffer_id = depth;
        cache.maxwell3d->dirty.flags[Dirty::RenderTargets] = false;
        cache.UpdateRenderTargets(true, 1);
    }
    /// Binds an image as colour target 0 without a lookup from the registers.
    template <class C>
    static void BindColor0(C& cache, ImageId id) {
        cache.rt_image_id[0] = id;
        cache.maxwell3d->dirty.flags[Dirty::RenderTargets] = false;
        cache.maxwell3d->dirty.flags[Dirty::ColorBuffer0] = false;
    }
    /// A draw's preparation of a render target it writes.
    template <class C>
    static void DrawInto(C& cache, ImageId id) {
        cache.drawing_render_targets = true;
        cache.PrepareImage(id, true, false);
        cache.drawing_render_targets = false;
    }
    template <class C>
    static void NextFrame(C& cache) {
        ++cache.frame_tick;
    }
    template <class C>
    static void SetRescaling(C& cache, bool rescaling) {
        cache.is_rescaling = rescaling;
    }
    template <class C>
    static bool ScaleUp(C& cache, ImageId id) {
        return cache.ScaleUp(cache.slot_images[id]);
    }
    template <class C>
    static bool CanRescale(C& cache, ImageId id) {
        return cache.ImageCanRescale(cache.slot_images[id]);
    }
    template <class C>
    static bool TargetsDirty(const C& cache) {
        return cache.RenderTargetsDirty();
    }
    template <class C>
    static auto& EngineFlags(C& cache) {
        return cache.maxwell3d->dirty.flags;
    }
    /// As the deletion of an image that passed a refusal on does.
    template <class C>
    static void StaleRefusals(C& cache) {
        cache.alias_refusals_stale = true;
    }
    /// Makes the two images aliases of each other over their whole extent, as a join does.
    template <class C>
    static void Alias(C& cache, ImageId left, ImageId right) {
        ImageCopy copy{};
        copy.extent = cache.slot_images[left].info.size;
        cache.slot_images[left].aliased_images.push_back({.copies = {copy}, .id = right});
        cache.slot_images[right].aliased_images.push_back({.copies = {copy}, .id = left});
        cache.RefuseScaleOfAliases();
    }
    template <class C>
    static void MarkWritten(C& cache, ImageId id) {
        cache.MarkModification(cache.slot_images[id]);
    }
    /// A draw's UpdateRenderTargets, with every target looked up from the registers.
    template <class C>
    static void Draw(C& cache) {
        auto& flags = cache.maxwell3d->dirty.flags;
        flags[Dirty::RenderTargets] = true;
        flags[Dirty::RenderTargetControl] = true;
        cache.UpdateRenderTargets(false);
    }
    /// A clear's UpdateRenderTargets, with every target looked up from the registers.
    template <class C>
    static void Clear(C& cache) {
        auto& flags = cache.maxwell3d->dirty.flags;
        flags[Dirty::RenderTargets] = true;
        flags[Dirty::RenderTargetControl] = true;
        cache.UpdateRenderTargets(true, 1);
    }
    template <class C>
    static const RenderTargets& Targets(const C& cache) {
        return cache.render_targets;
    }
    template <class C>
    static void QueueDownload(C& cache, ImageId id) {
        cache.uncommitted_downloads.push_back({.is_swizzle = true, .object_id = id});
    }
    template <class C>
    static void QueueUnswizzle(C& cache, ImageId id) {
        cache.QueueAsyncUnswizzle(cache.slot_images[id], id);
    }
    template <class C>
    static void ProcessOneUnswizzleSlice(C& cache) {
        cache.swizzle_chunk_size = 512;
        cache.swizzle_slices_per_batch = 1;
        cache.TickAsyncUnswizzle();
    }
    template <class C>
    static std::vector<ImageId> QueuedUnswizzles(const C& cache) {
        std::vector<ImageId> ids;
        for (const auto& task : cache.unswizzle_queue) {
            ids.push_back(task.image_id);
        }
        return ids;
    }
};

} // namespace VideoCommon

namespace {

using Access = VideoCommon::TextureCacheTestAccess;

struct Fixture {
    ScopedSystemTestContext context;
    Core::System system;
    Core::DeviceMemory physical;
    Tegra::MaxwellDeviceMemoryManager device{physical};
    Tegra::GPU gpu{system, false, false};
    Null::RasterizerNull rasterizer{gpu};
    TestRuntime runtime;
    std::unique_ptr<Cache> cache;
    std::unique_ptr<Kernel::KProcess> process;
    Core::Asid asid{};
    std::shared_ptr<Tegra::MemoryManager> memory;
    Tegra::Control::ChannelState state{0};
    u8* bytes{};
    u32 mapped_size;

    explicit Fixture(u32 size = 0x40000) : mapped_size{size} {
        system.Initialize();
        process = std::make_unique<Kernel::KProcess>(system.Kernel());
        auto& table = process->GetPageTable().GetImpl();
        table.Resize(size > 0x40000 ? 27 : 24, 12);
        bytes = physical.GetPointerFromRaw<u8>(0x10000);
        std::memset(bytes, 0, size);
        for (u64 page = 0; page < size / 0x1000; ++page) {
            table.entries.GetAndFault(0x10 + page)
                .Store(false, Common::PageType::Memory, 1,
                       reinterpret_cast<uintptr_t>(bytes) - 0x10000);
        }
        process->GetMemory().SetCurrentPageTable(*process);
        asid = device.RegisterProcess(&process->GetMemory());
        device.BindInterface(&rasterizer);
        device.Map(0x10000, 0x10000, size, asid);
        memory = std::make_shared<Tegra::MemoryManager>(system, device, 32, 1ULL << 31, 16);
        memory->BindRasterizer(&rasterizer);
        memory->EnableNativeTiling();
        memory->Map(0x100000, 0x10000, 0x10000, Tegra::PTEKind::PITCH, true);
        state.memory_manager = memory.get();
        state.payload.emplace(system, *memory, state);
        cache = std::make_unique<Cache>(runtime, device);
        cache->CreateChannel(state);
        cache->BindToChannel(0);
    }
    ~Fixture() {
        cache.reset();
        memory.reset();
        device.Unmap(0x10000, mapped_size);
        device.UnregisterProcess(asid);
        system.Kernel().UnregisterKernelObject(process.get());
    }
};

struct RemapRasterizer final : NullRasterizer {
    explicit RemapRasterizer(Cache& cache_, Tegra::GPU& gpu_) : cache{cache_}, gpu{gpu_} {}
    void ModifyGPUMemory(size_t as_id, GPUVAddr addr, u64 size) override {
        if (!Access::TryUnmap(cache, as_id, addr, size, false)) {
            ++handoffs;
            REQUIRE(Access::TryUnmap(cache, as_id, addr, size, true));
        }
    }
    void UnmapMemory(DAddr addr, u64 size) override {
        cache.UnmapMemory(gpu, addr, size);
    }
    Cache& cache;
    Tegra::GPU& gpu;
    u32 handoffs{};
};

} // namespace

TEST_CASE("Joining a render target from inside a layered image preserves the layer pitch",
          "[video_core][texture_cache][join_layer_pitch]") {
    using namespace VideoCommon;
    constexpr GPUVAddr gpu_addr = 0x100000;
    constexpr DAddr cpu_addr = 0x10000;
    Fixture fixture;
    fixture.runtime.image_copies.emplace();

    ImageInfo existing = MakeInfo();
    existing.size = {32, 32, 1};
    existing.format = VideoCore::Surface::PixelFormat::R16G16B16A16_FLOAT;
    existing.block = {0, 2, 0};
    existing.resources = {3, 4};
    existing.layer_stride = CalculateLayerStride(existing);
    existing.maybe_unaligned_layer_stride = CalculateLayerSize(existing);
    const ImageId array = Access::Insert(*fixture.cache, existing, gpu_addr, cpu_addr);
    Access::RegisterAllocation(*fixture.cache, array);
    Access::WriteGpu(*fixture.cache, array, {});

    Tegra::Engines::Maxwell3D::Regs::RenderTargetConfig rt{};
    rt.width = existing.size.width;
    rt.height = existing.size.height;
    rt.format = Tegra::RenderTargetFormat::R16G16B16A16_FLOAT;
    rt.tile_mode.block_height.Assign(existing.block.height);
    rt.depth.Assign(1);
    const ImageInfo target{rt, Tegra::Texture::MsaaMode::Msaa1x1};
    const ImageId joined = Access::Join(*fixture.cache, target, gpu_addr + existing.layer_stride,
                                       cpu_addr + existing.layer_stride);
    const auto& image = Access::Image(*fixture.cache, joined);
    CHECK(image.gpu_addr == gpu_addr);
    CHECK(image.info.resources == existing.resources);
    CHECK(image.info.layer_stride == existing.layer_stride);
    CHECK(image.info.maybe_unaligned_layer_stride == existing.maybe_unaligned_layer_stride);
    CHECK(image.guest_size_bytes == CalculateGuestSizeInBytes(existing));
    const auto base = image.TryFindBase(gpu_addr + existing.layer_stride);
    REQUIRE(base.has_value());
    CHECK(base->layer == 1);
    CHECK(base->level == 0);
    REQUIRE(fixture.runtime.image_copies->size() == 3);
    for (const auto& copy : *fixture.runtime.image_copies) {
        CHECK(copy.src_subresource.num_layers == 4);
        CHECK(copy.dst_subresource.num_layers == 4);
    }
    CHECK(fixture.runtime.uploaded.empty());
}

TEST_CASE("An interior mip cannot supply missing pitch to a larger render target",
          "[video_core][texture_cache][join_layer_pitch]") {
    using namespace VideoCommon;
    constexpr GPUVAddr gpu_addr = 0x100000;
    constexpr DAddr cpu_addr = 0x10000;
    ImageInfo existing = MakeInfo();
    existing.size = {32, 32, 1};
    existing.format = VideoCore::Surface::PixelFormat::R16G16B16A16_FLOAT;
    existing.resources = {2, 4};
    existing.layer_stride = CalculateLayerStride(existing);
    existing.maybe_unaligned_layer_stride = CalculateLayerSize(existing);
    const ImageBase image{existing, gpu_addr, cpu_addr};
    const u32 offset = existing.layer_stride + CalculateMipLevelOffsets(existing)[1];
    REQUIRE(image.TryFindBase(gpu_addr + offset) == SubresourceBase{1, 1});

    ImageInfo target = existing;
    target.size = {64, 64, 1};
    target.resources = {1, 1};
    target.layer_stride = target.maybe_unaligned_layer_stride = 0;
    CHECK_FALSE(ResolveOverlap(target, gpu_addr + offset, cpu_addr + offset, image, true, false,
                               false).has_value());

    target.layer_stride = existing.layer_stride;
    CHECK(ResolveOverlap(target, gpu_addr + offset, cpu_addr + offset, image, true, false,
                         false).has_value());
}

TEST_CASE("Partial GMMU remaps preserve GPU-written texture tiles",
          "[video_core][texture_cache][memory_manager][tile_remap]") {
    using namespace VideoCommon;
    const bool big = GENERATE(false, true);
    CAPTURE(big);
    constexpr u32 tile = 0x10000;
    constexpr GPUVAddr base = 0x200000;
    constexpr DAddr old = 0x10000;
    DAddr replacement = old + 3 * tile;
    Fixture f{5 * tile};
    RemapRasterizer rasterizer{*f.cache, f.gpu};
    f.memory->BindRasterizer(&rasterizer);
    f.runtime.immediate_downloads = true;
    f.runtime.allow_finish = true;
    f.runtime.allow_cpu_uploads = true;
    f.memory->Map(base, old, 3 * tile, Tegra::PTEKind::PITCH, big);
    auto info = MakeInfo();
    info.size = {128, 384, 1};
    info.native_tiling = true;
    REQUIRE(CalculateGuestSizeInBytes(info) == 3 * tile);
    bool unmap = false;
    bool written = true;
    bool pending = false;
    bool committed = false;
    bool guest_write = false;
    bool whole = false;
    u32 last = 2 * tile;
    SECTION("Replace a mapped tile") {}
    SECTION("Only the middle tile changes in a contiguous mapping request") {
        f.memory->Map(base + tile, replacement, tile, Tegra::PTEKind::PITCH, big);
        replacement = old + tile;
    }
    SECTION("Fill a reserved tile") {
        f.memory->MapSparse(base + tile, tile, big);
        info.is_sparse = true;
    }
    SECTION("Remove a tile") {
        unmap = true;
    }
    SECTION("A disjoint last tile is not adjacent in device memory") {
        last = 4 * tile;
        f.memory->Map(base + 2 * tile, old + last, tile, Tegra::PTEKind::PITCH, big);
    }
    SECTION("Read-only textures need no download") {
        written = false;
    }
    SECTION("Replacing the whole texture needs no download") {
        whole = true;
    }
    SECTION("An in-flight overlap write-back lands before the remap") {
        pending = true;
    }
    SECTION("A committed fence snapshot cannot write through a new mapping") {
        committed = true;
        f.runtime.separate_downloads = true;
    }
    SECTION("A collected guest write in an unchanged tile is newer than the download") {
        guest_write = true;
    }
    SECTION("A collected guest write survives landing an in-flight overlap") {
        pending = true;
        guest_write = true;
    }
    std::fill_n(f.bytes + (replacement - old), tile, 0xa7);
    auto& cache = *f.cache;
    bool retry = false;
    const auto id = Access::FindOrInsert(cache, info, base, retry);
    REQUIRE(id);
    Access::PrepareRead(cache, id);
    if (written) {
        Access::WriteGpu(cache, id, std::vector<u8>(3 * tile, 0x5a));
    }
    f.memory->Map(base, old, tile, Tegra::PTEKind::PITCH, big);
    CHECK(f.runtime.downloads == 0);
    CHECK(rasterizer.handoffs == 0);
    if (committed) {
        Access::QueueDownload(cache, id);
        cache.CommitAsyncFlushes();
        REQUIRE(f.runtime.downloads == 1);
    }
    if (whole) {
        f.memory->MapSparse(base, 3 * tile, big);
        CHECK(f.runtime.downloads == 0);
        CHECK(f.runtime.download_bytes == 0);
        CHECK(f.runtime.finishes == 0);
        CHECK(rasterizer.handoffs == 0);
        CHECK_FALSE(Access::Find(cache, info, base));
        return;
    }
    if (pending) {
        auto gob = info;
        gob.format = PixelFormat::BC7_UNORM;
        gob.native_tiling = false;
        gob.maxwell_gob_layout = true;
        Access::Insert(cache, gob, base, old);
        REQUIRE_FALSE(Access::Find(cache, gob, base));
        REQUIRE(f.runtime.downloads == 1);
    }
    if (guest_write) {
        f.bytes[42] = 0xb1;
        cache.SetPendingCpuWrites([](const auto& visit) { visit(old + 42, 1); });
    }
    if (unmap) {
        f.memory->Unmap(base + tile, tile);
        CHECK_FALSE(f.memory->GpuToCpuAddress(base + tile));
    }
    if (replacement == old + tile) {
        f.memory->Map(base, old, 3 * tile, Tegra::PTEKind::PITCH, big);
    } else {
        f.memory->Map(base + tile, replacement, tile, Tegra::PTEKind::PITCH, big);
    }
    if (committed) {
        cache.PopAsyncFlushes();
    }
    const auto filled = [&](u32 offset, u8 value) {
        return std::all_of(f.bytes + offset, f.bytes + offset + tile,
                           [value](u8 byte) { return byte == value; });
    };
    if (guest_write) {
        CHECK(f.bytes[42] == 0xb1);
        CHECK(std::count(f.bytes, f.bytes + tile, 0x5a) == tile - 1);
    } else {
        CHECK(filled(0, written ? 0x5a : 0));
    }
    CHECK(filled(last, written ? 0x5a : 0));
    CHECK(filled(replacement - old, 0xa7));
    if (last != 2 * tile) {
        CHECK(filled(2 * tile, 0));
    }
    CHECK(f.runtime.downloads == (written ? 1u : 0u) + (committed ? 1u : 0u));
    CHECK(f.runtime.download_bytes == 3 * tile * f.runtime.downloads);
    CHECK(f.runtime.finishes == (written ? 1u : 0u));
    CHECK(rasterizer.handoffs == (written ? 1u : 0u));
    REQUIRE_FALSE(Access::Find(cache, info, base));
    bool inspected = false;
    f.runtime.inspect_upload = [&](std::span<const u8> data, auto) {
        inspected = true;
        REQUIRE(data.size() == 3 * tile);
        CHECK(std::ranges::count(data, 0xa7) == tile);
        CHECK(std::ranges::count(data, written ? 0x5a : 0) == 2 * tile - guest_write);
    };
    const auto uploads = f.runtime.uploaded.size();
    const auto reloaded = Access::FindOrInsert(cache, info, base, retry);
    REQUIRE(reloaded);
    Access::PrepareRead(cache, reloaded);
    CHECK(inspected);
    CHECK(f.runtime.uploaded.size() == uploads + 1);
    const auto bytes = f.runtime.download_bytes;
    f.memory->MapSparse(base + tile, tile, big);
    f.memory->Map(base + tile, replacement, tile, Tegra::PTEKind::PITCH, big);
    CHECK(f.runtime.download_bytes == bytes);
    CHECK(f.runtime.finishes == (written ? 1u : 0u));
}

TEST_CASE("A descriptor finds the image made over a remapped one",
          "[video_core][texture_cache][memory_manager][remapped_view]") {
    using namespace VideoCommon;
    using namespace Tegra::Texture;
    constexpr u32 tile = 0x10000;
    constexpr GPUVAddr pool = 0x100000;
    constexpr GPUVAddr base = 0x200000;
    constexpr DAddr before = 0x10000 + tile;
    constexpr DAddr after = before + tile;
    Fixture f{3 * tile};
    RemapRasterizer rasterizer{*f.cache, f.gpu};
    f.memory->BindRasterizer(&rasterizer);
    f.runtime.allow_cpu_uploads = true;
    f.memory->Map(base, before, tile, Tegra::PTEKind::PITCH, true);

    TICEntry tic{};
    tic.address_low = base;
    tic.format.Assign(TextureFormat::A8B8G8R8);
    tic.r_type.Assign(ComponentType::UNORM);
    tic.g_type.Assign(ComponentType::UNORM);
    tic.b_type.Assign(ComponentType::UNORM);
    tic.a_type.Assign(ComponentType::UNORM);
    tic.texture_type.Assign(TextureType::Texture2D);
    tic.header_version.Assign(TICHeaderVersion::BlockLinear);
    tic.width_minus_one.Assign(63);
    tic.height_minus_1.Assign(63);
    // The first page of the fixture's memory, mapped at the pool's address.
    std::memcpy(f.bytes, &tic, sizeof(tic));
    auto& cache = *f.cache;
    Access::ImageTable(cache).Refresh(pool, 4);

    const ImageId old_image = Access::Sample(cache, 0);
    REQUIRE(old_image);
    f.memory->Map(base, after, tile, Tegra::PTEKind::PITCH, true);
    REQUIRE(True(Access::Image(cache, old_image).flags & ImageFlagBits::Remapped));
    // Nothing else is there yet: its new memory is uploaded into it.
    const auto uploads = f.runtime.uploaded.size();
    REQUIRE(Access::Sample(cache, 0) == old_image);
    REQUIRE(f.runtime.uploaded.size() == uploads + 1);

    bool retry = false;
    const ImageInfo target{tic};
    SECTION("A render target made at its address is what the descriptor reads") {
        const ImageId drawn = Access::FindOrInsert(cache, target, base, retry);
        REQUIRE(drawn);
        REQUIRE(drawn != old_image);
        Access::WriteGpu(cache, drawn, {});
        CHECK(Access::Sample(cache, 0) == drawn);
    }
    SECTION("Contents the GPU wrote since the remap are kept") {
        Access::WriteGpu(cache, old_image, {});
        REQUIRE(Access::FindOrInsert(cache, target, base, retry) != old_image);
        CHECK(Access::Sample(cache, 0) == old_image);
    }
}

TEST_CASE("A large bound BC6H layer uploads in bounded rows without changing its mip chain",
          "[video_core][texture_cache][sparse_layer_rows]") {
    using VideoCommon::ImageFlagBits;
    auto info = MakeInfo();
    info.size = {8192, 8192, 1};
    info.block = {0, 3, 0};
    info.tile_width_spacing = 4;
    info.is_sparse = true;
    info.format = VideoCore::Surface::PixelFormat::BC6H_UFLOAT;
    info.native_tiling = true;
    info.resources = {12, 68};
    info.layer_stride = VideoCommon::CalculateLayerStride(info);
    constexpr GPUVAddr base = 0x200000;
    constexpr u32 layer = 2;
    constexpr u32 page_size = 0x10000;
    REQUIRE(info.layer_stride == 0x5560000);
    Fixture f{info.layer_stride};
    f.runtime.allow_cpu_uploads = true;
    const GPUVAddr layer_base = base + u64{layer} * info.layer_stride;
    for (u32 i = 0; i < info.layer_stride; i += sizeof(u32)) {
        const u32 word = (i / sizeof(u32)) * 0x9e3779b9U;
        std::memcpy(f.bytes + i, &word, sizeof(word));
    }
    for (u64 off = 0; off < info.layer_stride; off += page_size) {
        f.memory->Map(layer_base + off, 0x10000 + (off ^ page_size), page_size,
                      Tegra::PTEKind::PITCH, true);
    }
    TestImage image{f.runtime, info, base, 0x10000};
    image.flags = ImageFlagBits::StreamedLayers;
    std::vector<u8> reference;
    f.runtime.inspect_upload = [&](std::span<const u8> bytes, auto copies) {
        REQUIRE(copies.size() == 12);
        reference.assign(bytes.begin(), bytes.end());
    };
    Access::UploadLayer(*f.cache, image, layer);
    REQUIRE(reference.size() == 89478480);

    image.flags |= ImageFlagBits::SparseLayers | ImageFlagBits::Unbacked;
    f.memory->Unmap(layer_base, page_size);
    f.memory->Map(layer_base, 0x10000, page_size, Tegra::PTEKind::PITCH, true);
    bool caught_wrong_page = false;
    f.runtime.inspect_upload = [&](std::span<const u8> bytes, auto copies) {
        if (copies.front().image_offset.y == 0 && copies.front().image_subresource.base_level == 0) {
            caught_wrong_page = std::memcmp(bytes.data(), reference.data(), 16) != 0;
        }
    };
    Access::UploadLayer(*f.cache, image, layer);
    REQUIRE(caught_wrong_page);
    f.memory->Unmap(layer_base, page_size);
    f.memory->Map(layer_base, 0x20000, page_size, Tegra::PTEKind::PITCH, true);
    size_t consumed = 0;
    s32 level = 0;
    u32 y = 0;
    f.runtime.inspect_upload = [&](std::span<const u8> bytes, auto copies) {
        REQUIRE(bytes.size() <= 32 * 1024 * 1024);
        for (const auto& copy : copies) {
            REQUIRE(copy.image_subresource.base_layer == static_cast<s32>(layer));
            REQUIRE(copy.image_subresource.num_layers == 1);
            REQUIRE(copy.image_subresource.base_level == level);
            REQUIRE(level < info.resources.levels);
            const u32 width = info.size.width >> level;
            REQUIRE(copy.image_offset.x == 0);
            REQUIRE(copy.image_offset.y == static_cast<s32>(y));
            REQUIRE(copy.image_extent.width == width);
            const size_t row_bytes = (width / 4) * 16;
            for (u32 row = 0; row < copy.image_extent.height / 4; ++row) {
                const size_t offset = copy.buffer_offset + row * (copy.buffer_row_length / 4) * 16;
                REQUIRE(offset + row_bytes <= bytes.size());
                REQUIRE(consumed + row_bytes <= reference.size());
                REQUIRE(std::memcmp(bytes.data() + offset, reference.data() + consumed,
                                    row_bytes) == 0);
                consumed += row_bytes;
            }
            y += copy.image_extent.height;
            if (y == width) {
                y = 0;
                ++level;
            }
        }
    };
    Access::UploadLayer(*f.cache, image, layer);
    CHECK(level == info.resources.levels);
    CHECK(consumed == reference.size());
}

TEST_CASE("A refused sparse tile bind leaves the upload pending for read-only preparation",
          "[video_core][texture_cache][sparse_tile_retry]") {
    using VideoCommon::ImageFlagBits;
    constexpr GPUVAddr gpu_addr = 0x100000;
    constexpr DAddr cpu_addr = 0x10000;
    constexpr size_t gob_bytes = 512;
    Fixture f;
    auto& cache = *f.cache;
    auto info = MakeInfo();
    info.size = {32, 8, 1};
    f.runtime.allow_cpu_uploads = true;
    const auto id = Access::Insert(cache, info, gpu_addr, cpu_addr);
    auto& image = Access::Image(cache, id);
    image.flags |= ImageFlagBits::SparseTiles | ImageFlagBits::Unbacked;
    cache.MarkStorageWrite(Access::View(cache, id));
    REQUIRE(image.storage_written_levels == 1);
    bool write_second_tile = false;
    bool discover_all = false;
    SECTION("The next prepare retries without a guest write") {}
    SECTION("A disjoint guest write does not replace the pending range") {
        write_second_tile = true;
    }
    SECTION("Full discovery reruns instead of saving the first discovery's ranges") {
        discover_all = true;
        write_second_tile = true;
    }
    if (discover_all) {
        Tegra::Nx2SparseRegionCreated(gpu_addr, image.guest_size_bytes, gob_bytes);
    } else {
        image.flags &= ~ImageFlagBits::CpuModified;
    }
    SCOPE_EXIT {
        if (discover_all) {
            Tegra::Nx2SparseRegionDestroyed(gpu_addr);
        }
    };
    const auto write = [&](size_t tile, u8 value) {
        const size_t offset = tile * gob_bytes;
        f.bytes[offset] = value;
        if (discover_all) {
            Tegra::Nx2SparseBlockWritten(gpu_addr, tile);
        }
        cache.WriteMemory(cpu_addr + offset, 1);
    };
    write(0, 0x11);
    image.refuse_next_tile_bind = true;
    Access::PrepareRead(cache, id);
    REQUIRE(image.tile_bind_attempts == 1);
    CHECK(f.runtime.uploaded.empty());
    CHECK(True(image.flags & ImageFlagBits::CpuModified));
    CHECK(image.load_tick == 0);
    CHECK(image.storage_written_levels == 1);
    if (discover_all) {
        CHECK(image.dirty_ranges.empty());
    } else {
        CHECK(image.dirty_ranges == std::vector<std::pair<u64, u64>>{{0, 1}});
    }

    if (write_second_tile) {
        write(1, 0x22);
    }
    Access::PrepareRead(cache, id);
    CHECK(image.tile_bind_attempts == 2);
    CHECK_FALSE(True(image.flags & ImageFlagBits::CpuModified));
    CHECK(image.dirty_ranges.empty());
    CHECK(image.load_tick == 1);
    CHECK(image.storage_written_levels == 0);
    REQUIRE(f.runtime.uploaded == std::vector<GPUVAddr>{gpu_addr});
    CHECK(image.gpu_bytes.at(0) == 0x11);
    CHECK(image.gpu_bytes.at(16 * 4) == (write_second_tile ? 0x22 : 0));
}

TEST_CASE("A successful sparse reload while preparing a GPU write consumes the pending upload",
          "[video_core][texture_cache][sparse_tile_retry]") {
    using VideoCommon::ImageFlagBits;
    constexpr GPUVAddr gpu_addr = 0x100000;
    constexpr DAddr cpu_addr = 0x10000;
    constexpr size_t gob_bytes = 512;
    Fixture f;
    auto& cache = *f.cache;
    auto info = MakeInfo();
    info.size = {32, 8, 1};
    f.runtime.allow_cpu_uploads = true;
    const auto id = Access::Insert(cache, info, gpu_addr, cpu_addr);
    auto& image = Access::Image(cache, id);
    image.flags |= ImageFlagBits::SparseTiles | ImageFlagBits::Unbacked;
    image.flags &= ~ImageFlagBits::CpuModified;
    image.shares_zero_tile = true;
    cache.MarkStorageWrite(Access::View(cache, id));
    REQUIRE(image.storage_written_levels == 1);
    Tegra::Nx2SparseRegionCreated(gpu_addr, image.guest_size_bytes, gob_bytes);
    SCOPE_EXIT { Tegra::Nx2SparseRegionDestroyed(gpu_addr); };
    Tegra::Nx2SparseBlockWritten(gpu_addr, 0);
    f.bytes[0] = 0x11;
    cache.WriteMemory(cpu_addr, 1);

    image.refuse_next_tile_bind = true;
    Access::PrepareWrite(cache, id);
    REQUIRE_FALSE(image.shares_zero_tile);
    REQUIRE(image.tile_bind_attempts == 3);
    REQUIRE(f.runtime.uploaded == std::vector<GPUVAddr>{gpu_addr});
    REQUIRE(image.gpu_bytes.at(0) == 0x11);
    CHECK_FALSE(True(image.flags & ImageFlagBits::CpuModified));
    CHECK(True(image.flags & ImageFlagBits::GpuModified));
    CHECK(image.dirty_ranges.empty());
    CHECK(image.load_tick == 1);
    CHECK(image.storage_written_levels == 0);

    image.gpu_bytes.at(0) = 0x33;
    Access::PrepareRead(cache, id);
    CHECK(image.tile_bind_attempts == 3);
    CHECK(f.runtime.uploaded == std::vector<GPUVAddr>{gpu_addr});
    CHECK(image.gpu_bytes.at(0) == 0x33);
}

namespace {
// A sparse layered image of three layers whose guest memory was written at `written`.
struct SparseLayersFixture : Fixture {
    static constexpr GPUVAddr gpu_addr = 0x100000;
    static constexpr DAddr cpu_addr = 0x10000;
    static constexpr u32 stride = 512;

    explicit SparseLayersFixture(std::initializer_list<u32> written) {
        auto info = MakeInfo();
        info.size = {16, 8, 1};
        info.resources.layers = 3;
        info.layer_stride = stride;
        info.maybe_unaligned_layer_stride = stride;
        runtime.allow_cpu_uploads = true;
        runtime.inspect_upload = [this](std::span<const u8> data,
                                        std::span<const VideoCommon::BufferImageCopy> copies) {
            for (const auto& copy : copies) {
                contents.at(copy.image_subresource.base_layer) = data[copy.buffer_offset];
            }
        };
        id = Access::Insert(*cache, info, gpu_addr, cpu_addr);
        Image().flags |= VideoCommon::ImageFlagBits::SparseLayers |
                         VideoCommon::ImageFlagBits::Unbacked;
        Image().flags &= ~VideoCommon::ImageFlagBits::CpuModified;
        for (const u32 layer : written) {
            WriteLayer(layer, static_cast<u8>(0x10 + layer));
        }
    }
    TestImage& Image() {
        return Access::Image(*cache, id);
    }
    void WriteLayer(u32 layer, u8 value) {
        bytes[layer * stride] = value;
        cache->WriteMemory(cpu_addr + layer * stride, 1);
    }
    void Frames(u32 count) {
        for (u32 i = 0; i < count; ++i) {
            cache->TickFrame();
        }
    }

    VideoCommon::ImageId id;
    std::array<u8, 3> contents{};
};
} // Anonymous namespace

TEST_CASE("Sparse layers the device had no memory for upload once it has some",
          "[video_core][texture_cache][sparse_layer_retry]") {
    SparseLayersFixture f{0, 2};
    f.Image().bound_layers = {0};
    f.Image().refused_layer_binds = 1;
    Access::PrepareRead(*f.cache, f.id);
    REQUIRE(f.contents == std::array<u8, 3>{0x10, 0, 0});

    // Not at every use: each attempt while memory is short is a failed allocation.
    Access::PrepareRead(*f.cache, f.id);
    CHECK(f.Image().layer_binds.size() == 1);

    f.Frames(60);
    Access::PrepareRead(*f.cache, f.id);
    CHECK(f.contents == std::array<u8, 3>{0x10, 0, 0x12});
    CHECK(f.Image().layer_binds == std::vector<std::vector<u32>>{{0, 2}, {2}});

    f.Frames(120);
    Access::PrepareRead(*f.cache, f.id);
    CHECK(f.Image().layer_binds.size() == 2);
}

TEST_CASE("A layer with memory uploads although one before it was refused",
          "[video_core][texture_cache][sparse_layer_retry]") {
    SparseLayersFixture f{0, 2};
    f.Image().bound_layers = {2};
    f.Image().refused_layer_binds = 1;
    Access::PrepareRead(*f.cache, f.id);
    CHECK(f.contents == std::array<u8, 3>{0, 0, 0x12});
    f.Frames(60);
    Access::PrepareRead(*f.cache, f.id);
    CHECK(f.contents == std::array<u8, 3>{0x10, 0, 0x12});
}

TEST_CASE("Sparse layers over the image's memory cap are not tried again",
          "[video_core][texture_cache][sparse_layer_retry]") {
    SparseLayersFixture f{0, 2};
    f.Image().layer_cap = 1;
    Access::PrepareRead(*f.cache, f.id);
    f.Frames(120);
    Access::PrepareRead(*f.cache, f.id);
    CHECK(f.contents == std::array<u8, 3>{0x10, 0, 0});
    CHECK(f.Image().layer_binds.size() == 1);
}

TEST_CASE("A refusal does not make layers over the image's memory cap due again",
          "[video_core][texture_cache][sparse_layer_retry]") {
    SparseLayersFixture f{0, 1, 2};
    f.Image().layer_cap = 2;
    f.Image().refused_layer_binds = 1;
    Access::PrepareRead(*f.cache, f.id);
    f.Frames(60);
    Access::PrepareRead(*f.cache, f.id);
    CHECK(f.contents == std::array<u8, 3>{0x10, 0x11, 0});
    CHECK(f.Image().layer_binds == std::vector<std::vector<u32>>{{0, 1, 2}, {0, 1}});
    f.Frames(60);
    CHECK_FALSE(Access::RetriesRefusedLayers(*f.cache, f.id));
}

TEST_CASE("A refused sparse layer never overwrites what the GPU wrote since",
          "[video_core][texture_cache][sparse_layer_retry]") {
    SparseLayersFixture f{2};
    f.Image().refused_layer_binds = 1;
    Access::PrepareRead(*f.cache, f.id);
    Access::PrepareWrite(*f.cache, f.id);
    f.contents[2] = 0x33;
    f.Frames(120);
    Access::PrepareRead(*f.cache, f.id);
    CHECK(f.contents[2] == 0x33);
}

TEST_CASE("A refused sparse layer never overwrites a newer alias copied into its image",
          "[video_core][texture_cache][sparse_layer_retry]") {
    SparseLayersFixture f{0, 2};
    f.Image().bound_layers = {2};
    f.Image().refused_layer_binds = 1;
    Access::PrepareRead(*f.cache, f.id);
    auto info = MakeInfo();
    info.size = {16, 8, 1};
    const auto alias = Access::Insert(*f.cache, info, 0x200000, 0x20000);
    Access::AliasNewerLayer(*f.cache, f.id, alias, 2);
    f.runtime.image_copies.emplace();
    Access::PrepareRead(*f.cache, f.id);
    REQUIRE(f.runtime.image_copies->size() == 1);
    f.contents[2] = 0x33;
    f.Frames(120);
    Access::PrepareRead(*f.cache, f.id);
    CHECK(f.contents[2] == 0x33);
}

TEST_CASE("A GPU write while uploads back off drops a due sparse layer retry",
          "[video_core][texture_cache][sparse_layer_retry]") {
    SparseLayersFixture f{2};
    f.Image().refused_layer_binds = 1;
    Access::PrepareRead(*f.cache, f.id);
    f.Frames(60);
    // Only images of 64 MiB or more wait for host memory.
    const auto size = std::exchange(f.Image().guest_size_bytes, 64U << 20);
    Access::BackOffUploads(*f.cache);
    Access::PrepareWrite(*f.cache, f.id);
    f.Image().guest_size_bytes = size;
    f.contents[2] = 0x33;
    f.Frames(120);
    Access::PrepareRead(*f.cache, f.id);
    CHECK(f.contents[2] == 0x33);
    CHECK(f.Image().layer_binds.size() == 2); // The refusal and the GPU write's own bind
}

TEST_CASE("A sparse layer retry whose upload fails is tried again",
          "[video_core][texture_cache][sparse_layer_retry]") {
    SparseLayersFixture f{2};
    f.Image().refused_layer_binds = 1;
    Access::PrepareRead(*f.cache, f.id);
    f.Frames(60);
    const auto upload = f.runtime.inspect_upload;
    SECTION("without host memory") {
        f.runtime.inspect_upload = [](auto...) { throw std::bad_alloc{}; };
        CHECK_NOTHROW(Access::PrepareRead(*f.cache, f.id));
    }
    SECTION("without device memory for its staging buffer") {
        f.runtime.inspect_upload = [](auto...) { throw TestRuntime::OutOfDeviceMemory{}; };
        CHECK_NOTHROW(Access::PrepareRead(*f.cache, f.id));
    }
    SECTION("for another reason") {
        f.runtime.inspect_upload = [](auto...) { throw std::runtime_error{"upload"}; };
        CHECK_THROWS_AS(Access::PrepareRead(*f.cache, f.id), std::runtime_error);
    }
    f.runtime.inspect_upload = upload;
    f.Frames(60);
    Access::PrepareRead(*f.cache, f.id);
    CHECK(f.contents[2] == 0x12);
}

TEST_CASE("A sparse layer upload without host memory is tried again",
          "[video_core][texture_cache][sparse_layer_retry]") {
    SparseLayersFixture f{2};
    const auto upload = std::exchange(f.runtime.inspect_upload, [](auto...) {
        throw std::bad_alloc{};
    });
    CHECK_NOTHROW(Access::PrepareRead(*f.cache, f.id));
    f.runtime.inspect_upload = upload;
    f.Frames(60);
    Access::PrepareRead(*f.cache, f.id);
    CHECK(f.contents[2] == 0x12);
}

TEST_CASE("A refused sparse layer written again uploads once with the new bytes",
          "[video_core][texture_cache][sparse_layer_retry]") {
    SparseLayersFixture f{2};
    f.Image().refused_layer_binds = 1;
    Access::PrepareRead(*f.cache, f.id);
    f.WriteLayer(2, 0x44);
    Access::PrepareRead(*f.cache, f.id);
    REQUIRE(f.contents[2] == 0x44);
    f.Frames(120);
    Access::PrepareRead(*f.cache, f.id);
    CHECK(f.Image().layer_binds.size() == 2);
}

TEST_CASE("Deleting an image with refused sparse layers forgets them",
          "[video_core][texture_cache][sparse_layer_retry]") {
    SparseLayersFixture f{2};
    f.Image().refused_layer_binds = 1;
    Access::PrepareRead(*f.cache, f.id);
    REQUIRE(Access::RetriesRefusedLayers(*f.cache, f.id));
    f.cache->UnmapMemory(f.gpu, f.cpu_addr, f.stride * 3);
    CHECK_FALSE(Access::RetriesRefusedLayers(*f.cache, f.id));
    f.Frames(120);
}

TEST_CASE("Async texture allocation failure retires without uploading",
          "[video_core][texture_cache][async_decode_oom]") {
    using VideoCommon::ImageFlagBits;
    std::latch release{1};
    Fixture f;
    auto& cache = *f.cache;
    auto info = MakeInfo();
    info.format = VideoCore::Surface::PixelFormat::ASTC_2D_4X4_UNORM;
    info.size = {4, 4, 1};
    f.bytes[0] = 0xFC;
    f.bytes[1] = 0xFD;
    f.runtime.allow_cpu_uploads = true;
    const auto id = Access::Insert(cache, info, 0x100000, 0x10000);
    auto target = id;

    {
        Access::BlockDecoder(cache, release);
        SCOPE_EXIT { release.count_down(); };
        Access::ScheduleDecode(cache, id, std::numeric_limits<size_t>::max());
        SECTION("A later decode for another image still uploads") {
            target = Access::Insert(cache, info, 0x104000, 0x14000);
        }
        SECTION("A newer decode for the same image supersedes the failure") {}
        SECTION("Deletion cancels the failed job before slot reuse") {
            Access::Delete(cache, id);
            REQUIRE(Access::Insert(cache, info, 0x108000, 0x18000) == id);
            target = Access::Insert(cache, info, 0x104000, 0x14000);
            Access::Image(cache, id).flags &= ~ImageFlagBits::CpuModified;
        }
        Access::QueueDecode(cache, target);
    }
    Access::WaitForDecodes(cache);
    Access::ApplyDecodes(cache);
    CHECK(f.runtime.uploaded == std::vector<GPUVAddr>{Access::Image(cache, target).gpu_addr});
    CHECK_FALSE(True(Access::Image(cache, target).flags & ImageFlagBits::IsDecoding));
    CHECK_FALSE(True(Access::Image(cache, target).flags & ImageFlagBits::CpuModified));
    CHECK_FALSE(True(Access::Image(cache, id).flags & ImageFlagBits::IsDecoding));
    const bool retry = target != id && Access::Image(cache, id).gpu_addr == 0x100000;
    CHECK(True(Access::Image(cache, id).flags & ImageFlagBits::CpuModified) == retry);
}

TEST_CASE("A plain texture array uploads only the layers that are dirty",
          "[video_core][texture_cache][layer_upload]") {
    using namespace VideoCommon;
    using Flags = ImageFlagBits;
    auto info = MakeInfo();
    info.format = VideoCore::Surface::PixelFormat::BC7_UNORM;
    info.size = {512, 512, 1};
    info.resources = {1, 128};
    info.layer_stride = CalculateLayerStride(info);
    ImageBase image{NullImageParams{}};
    image.info = info;
    // 512x512 BC7 is 256 KiB a layer, so 128 layers is 32 MiB: the smallest array that takes it.
    image.guest_size_bytes = CalculateGuestSizeInBytes(info);
    REQUIRE(image.guest_size_bytes == 32 * 1024 * 1024);
    const auto uploads_by_layer = Access::UploadsByLayer<LayerUploadPolicy<true>>;
    CHECK(uploads_by_layer(image));
    // A runtime without the layer path never takes it.
    CHECK_FALSE(Access::UploadsByLayer<NoLayerUploadPolicy>(image));

    image.guest_size_bytes = 32 * 1024 * 1024 - 1;
    CHECK_FALSE(uploads_by_layer(image));
    image.guest_size_bytes = CalculateGuestSizeInBytes(info);

    for (Flags excluded : {Flags::Converted, Flags::TrimmedLevels, Flags::NonContiguous,
                           Flags::Rescaled, Flags::Remapped, Flags::Sparse, Flags::Unbacked}) {
        image.flags = excluded;
        INFO(static_cast<u32>(excluded));
        CHECK_FALSE(uploads_by_layer(image));
    }
    image.flags = {};

    auto shape = info;
    shape.num_samples = 2;
    image.info = shape;
    CHECK_FALSE(uploads_by_layer(image));
    shape = info;
    shape.size.depth = 2;
    image.info = shape;
    CHECK_FALSE(uploads_by_layer(image));
    shape = info;
    shape.type = ImageType::e1D;
    image.info = shape;
    CHECK_FALSE(uploads_by_layer(image));
    shape = info;
    shape.resources.layers = 1;
    image.info = shape;
    CHECK_FALSE(uploads_by_layer(image));
    shape = info;
    shape.layer_stride += 256;
    image.info = shape;
    CHECK_FALSE(uploads_by_layer(image));
    image.info = info;

    // The accelerated path keeps its own 64 MiB floor.
    image.flags = Flags::AcceleratedUpload;
    image.guest_size_bytes = 64 * 1024 * 1024 - 1;
    CHECK_FALSE(uploads_by_layer(image));
    image.guest_size_bytes = 64 * 1024 * 1024;
    CHECK(uploads_by_layer(image));
}

TEST_CASE("A CPU read lands every small GPU-written image on its page",
          "[video_core][texture_cache][read_trap_page]") {
    Fixture f;
    f.runtime.immediate_downloads = true;
    f.runtime.separate_downloads = true;
    f.runtime.allow_finish = true;
    auto& cache = *f.cache;
    auto info = MakeInfo();
    info.size = {4, 4, 1};
    constexpr DAddr base = 0x10000;
    constexpr u32 second_offset = 0x400;
    const auto first = Access::Insert(cache, info, 0x100000, base);
    const auto second = Access::Insert(cache, info, 0x100000 + second_offset, base + second_offset);
    const auto write = [&](VideoCommon::ImageId id, u8 value) {
        Access::WriteGpu(cache, id,
                         std::vector<u8>(Access::Image(cache, id).unswizzled_size_bytes, value));
    };
    // The core drops the trap of the whole page before it asks, so nothing asks again for the
    // rest of the page.
    const auto trapped_read = [&](DAddr addr) {
        const auto area = cache.GetFlushArea(addr, sizeof(u32));
        if (area && !area->preemtive) {
            cache.DownloadMemory(area->start_address, area->end_address - area->start_address);
        }
    };
    write(first, 0x11);
    write(second, 0x22);
    trapped_read(base);
    CHECK(f.bytes[0] == 0x11);
    CHECK(f.bytes[second_offset] == 0x22);

    write(first, 0x33);
    write(second, 0x44);
    trapped_read(base);
    CHECK(f.bytes[0] == 0x33);
    CHECK(f.bytes[second_offset] == 0x44);
}

TEST_CASE("A read of an image already copied back lets the next GPU write trap its page",
          "[video_core][texture_cache][read_trap_landed]") {
    Fixture f;
    auto& cache = *f.cache;
    auto info = MakeInfo();
    info.size = {4, 4, 1};
    constexpr DAddr base = 0x10000;
    const auto id = Access::Insert(cache, info, 0x100000, base);
    const auto bytes = [&](u8 value) {
        return std::vector<u8>(Access::Image(cache, id).unswizzled_size_bytes, value);
    };
    Access::WriteGpu(cache, id, bytes(0x11));
    // What a GPU write to a tracked image does.
    Access::Arm(cache, base);
    REQUIRE_FALSE(Access::WouldArm(cache, base));
    Access::QueueDownload(cache, id);
    cache.CommitAsyncFlushes();
    f.runtime.completed_tick = 1;
    cache.PopAsyncFlushes();
    CHECK(f.bytes[0] == 0x11);
    CHECK(VideoCommon::False(Access::Image(cache, id).flags &
                             VideoCommon::ImageFlagBits::GpuModified));

    // The core drops its trap, then asks.
    const auto area = cache.GetFlushArea(base, sizeof(u32));
    CHECK_FALSE(area.has_value());
    CHECK(Access::WouldArm(cache, base));
}

TEST_CASE("Async image downloads and the delete tick both hold the image alive",
          "[video_core][texture_cache][image_lifetime]") {
    Fixture f;
    auto& cache = *f.cache;
    const auto id = Access::Insert(cache, MakeInfo(), 0x100000, 0x10000);
    auto& image = Access::Image(cache, id);
    image.lifetime = std::make_shared<int>();
    const std::weak_ptr<int> lifetime = image.lifetime;
    Access::WriteGpu(cache, id, std::vector<u8>(image.unswizzled_size_bytes, 0xA5));
    Access::QueueDownload(cache, id);

    SECTION("An older download can finish before later GPU work") {
        cache.CommitAsyncFlushes();
        f.runtime.current_tick = 2;
        Access::Delete(cache, id);
        REQUIRE(Access::Insert(cache, MakeInfo(), 0x102000, 0x12000) == id);

        f.runtime.completed_tick = 1;
        cache.PopAsyncFlushes();
        cache.TickFrame();
        CHECK(f.bytes[0] == 0xA5);
        CHECK_FALSE(lifetime.expired());

        f.runtime.completed_tick = 2;
        cache.TickFrame();
        CHECK(lifetime.expired());
    }
    SECTION("A newer download can still be uncommitted when the delete tick completes") {
        Access::Delete(cache, id);
        REQUIRE(Access::Insert(cache, MakeInfo(), 0x102000, 0x12000) == id);

        f.runtime.completed_tick = 1;
        f.runtime.current_tick = 2;
        cache.TickFrame();
        REQUIRE_FALSE(lifetime.expired());
        cache.CommitAsyncFlushes();
        f.runtime.completed_tick = 2;
        cache.PopAsyncFlushes();
        CHECK(f.bytes[0] == 0xA5);
        CHECK(lifetime.expired());
    }
}

TEST_CASE("Deleting an image cancels only its queued unswizzle",
          "[video_core][texture_cache][image_lifetime]") {
    Fixture f;
    auto& cache = *f.cache;
    auto info = MakeInfo();
    info.type = VideoCommon::ImageType::e3D;
    info.format = VideoCore::Surface::PixelFormat::BC1_RGBA_UNORM;
    info.size = {32, 32, 8};
    const auto id = Access::Insert(cache, info, 0x100000, 0x10000);
    const auto other = Access::Insert(cache, info, 0x104000, 0x14000);
    Access::QueueUnswizzle(cache, id);
    Access::QueueUnswizzle(cache, other);

    bool initialized = false;
    SECTION("Before processing starts") {}
    SECTION("With deferred staging already in use") {
        f.runtime.current_tick = 4;
        Access::ProcessOneUnswizzleSlice(cache);
        REQUIRE(f.runtime.unswizzle_uploads == 1);
        initialized = true;
    }
    f.runtime.current_tick = 5;
    Access::Delete(cache, id);

    REQUIRE(Access::Insert(cache, MakeInfo(), 0x108000, 0x18000) == id);
    CHECK(Access::QueuedUnswizzles(cache) == std::vector{other});
    CHECK(f.runtime.freed_staging_tick == (initialized ? 5u : 0u));
}

TEST_CASE("Sparse texture iteration skips segments that cannot be translated",
          "[video_core][texture_cache][sparse_segments]") {
    Fixture f;
    constexpr GPUVAddr gpu_addr = 0x200000;
    constexpr size_t page_size = 0x1000;
    constexpr DAddr invalid_addr = DAddr{1} << Tegra::MaxwellDeviceMemoryManager::AS_BITS;
    constexpr DAddr valid_addr = 0x20000;
    f.memory->Map(gpu_addr, invalid_addr, page_size, Tegra::PTEKind::PITCH, false);
    f.memory->Map(gpu_addr + page_size, valid_addr, page_size, Tegra::PTEKind::PITCH, false);

    VideoCommon::ImageBase image{MakeInfo(), gpu_addr, valid_addr};
    REQUIRE(f.memory->GetSubmappedRange(gpu_addr, image.guest_size_bytes).size() == 2);
    REQUIRE_FALSE(f.memory->GpuToCpuAddress(gpu_addr));

    size_t visited{};
    Access::ForEachSparseSegment(*f.cache, image, [&](GPUVAddr address, DAddr device, size_t size) {
        ++visited;
        CHECK(address == gpu_addr + page_size);
        CHECK(device == valid_addr);
        CHECK(size == page_size);
    });
    CHECK(visited == 1);
}

TEST_CASE("FindImage keeps GOB and native tiling images apart at one address",
          "[video_core][texture_cache][gob_layout]") {
    Fixture f;
    constexpr GPUVAddr gpu_addr = 0x100000;
    constexpr DAddr cpu_addr = 0x10000;

    auto gob = MakeInfo();
    gob.format = VideoCore::Surface::PixelFormat::BC7_UNORM;
    gob.maxwell_gob_layout = true;

    auto native = gob;
    native.maxwell_gob_layout = false;
    native.native_tiling = true;

    const auto gob_id = Access::Insert(*f.cache, gob, gpu_addr, cpu_addr);
    REQUIRE(gob_id != VideoCommon::ImageId{});
    CHECK(Access::Info(*f.cache, gob_id).maxwell_gob_layout);
    CHECK_FALSE(Access::Info(*f.cache, gob_id).native_tiling);

    // Same address and dimensions, but the other GOB order: a different image, not a subresource.
    CHECK(Access::Find(*f.cache, native, gpu_addr) == VideoCommon::ImageId{});
    // The matching layout still resolves to the cached image.
    CHECK(Access::Find(*f.cache, gob, gpu_addr) == gob_id);

    const auto native_id = Access::Insert(*f.cache, native, gpu_addr, cpu_addr);
    REQUIRE(native_id != VideoCommon::ImageId{});
    REQUIRE(native_id != gob_id);
    CHECK_FALSE(Access::Info(*f.cache, native_id).maxwell_gob_layout);
    CHECK(Access::Info(*f.cache, native_id).native_tiling);

    // With both cached, each descriptor resolves only to its own layout.
    CHECK(Access::Find(*f.cache, native, gpu_addr) == native_id);
    CHECK(Access::Find(*f.cache, gob, gpu_addr) == gob_id);
}

TEST_CASE("Partial texture transfers and writeback use the image GOB order",
          "[video_core][texture_cache][gob_layout]") {
    using namespace VideoCommon;
    using Tegra::Texture::SwizzleTexture;

    Fixture f;
    constexpr GPUVAddr gpu_addr = 0x100000;
    auto info = MakeInfo();
    Common::ScratchBuffer<u8> scratch;
    for (const bool compressed : {false, true}) {
        info.format = compressed ? PixelFormat::BC7_UNORM : PixelFormat::A8B8G8R8_UNORM;
        const u32 tiles = compressed ? 16 : 64;
        const u32 bytes_per_tile = compressed ? 16 : 4;
        const auto guest_size = CalculateGuestSizeInBytes(info);
        std::vector<u8> linear(CalculateUnswizzledSizeBytes(info));
        for (size_t i = 0; i < linear.size(); ++i) {
            linear[i] = static_cast<u8>(i ^ (i >> 8U));
        }
        const auto downloads = FullDownloadCopies(info);
        for (const bool native : {false, true}) {
            CAPTURE(compressed, native);
            info.native_tiling = native;
            std::vector<u8> expected(guest_size);
            SwizzleTexture(expected, linear, bytes_per_tile, tiles, tiles, 1, 0, 0, 0, native);
            f.memory->WriteBlockUnsafe(gpu_addr, expected.data(), expected.size());

            const std::array dirty{std::pair<u64, u64>{0, 512}};
            const auto rows = PlanUnswizzleImageRows(gpu_addr, info, dirty);
            REQUIRE(rows.layout_valid);
            REQUIRE(rows.runs.size() == 1);
            REQUIRE(rows.total_host_bytes == 512);
            std::vector<u8> row_output(rows.total_host_bytes);
            ExecuteUnswizzlePlan(*f.memory, rows, row_output);
            for (size_t y = 0; y < 8; ++y) {
                CHECK(std::equal(row_output.begin() + y * 64, row_output.begin() + (y + 1) * 64,
                                 linear.begin() + y * 256));
            }
            if (!compressed) {
                const std::array rects{LevelRect{.level = 0, .x = 0, .y = 0, .width = 16, .height = 8}};
                std::vector<u8> rect_output(UnswizzledRectsBytes(info, rects));
                REQUIRE(UnswizzleImageRects(*f.memory, gpu_addr, info, rects, rect_output).size() == 1);
                CHECK(rect_output == row_output);
            }

            std::vector<u8> actual(guest_size);
            f.memory->WriteBlockUnsafe(gpu_addr, actual.data(), actual.size());
            SwizzleImage(*f.memory, gpu_addr, info, downloads, linear, scratch);
            f.memory->ReadBlockUnsafe(gpu_addr, actual.data(), actual.size());
            CHECK(actual == expected);
            CHECK(actual[native ? 0x40 : 0x20] == linear[16]);
        }
    }
}

TEST_CASE("Hinted BC7 lookup waits for GPU-written native overlap bytes",
          "[video_core][texture_cache][gob_layout]") {
    using namespace VideoCommon;

    Fixture f;
    constexpr GPUVAddr gpu_addr = 0x100000;
    constexpr DAddr cpu_addr = 0x10000;
    auto native = MakeInfo();
    native.native_tiling = true;
    auto gob = native;
    gob.format = PixelFormat::BC7_UNORM;
    gob.native_tiling = false;
    gob.maxwell_gob_layout = true;
    const auto target = Access::Insert(*f.cache, native, gpu_addr, cpu_addr);
    const auto hinted = Access::Insert(*f.cache, gob, gpu_addr, cpu_addr);
    std::vector<u8> written(CalculateUnswizzledSizeBytes(native));
    written[16] = 0x5a;
    Access::WriteGpu(*f.cache, target, std::move(written));

    SECTION("An in-flight writeback preserves intervening guest writes") {
        REQUIRE_FALSE(Access::Find(*f.cache, gob, gpu_addr));
        CHECK(f.runtime.downloads == 1);
        CHECK(f.bytes[0x40] == 0);
        CHECK_FALSE(Access::Find(*f.cache, gob, gpu_addr));
        CHECK(f.runtime.downloads == 1);

        f.bytes[0x41] = 0x73;
        f.cache->WriteMemory(cpu_addr + 0x41, 1);
        f.runtime.completed_tick = 1;
        Access::PollWritebacks(*f.cache);
        CHECK(f.bytes[0x40] == 0x5a);
        CHECK(f.bytes[0x41] == 0x73);
        CHECK(f.bytes[0x20] == 0);
        CHECK(Access::Find(*f.cache, gob, gpu_addr) == hinted);
        CHECK(f.runtime.downloads == 1);
    }

    SECTION("A view lookup that must wait asks to retry instead of finding the null image") {
        // CreateImageView takes any truthy id as found: the null image (slot 0, at address 0) has
        // no subresource at the view's address, and the dropped view stays cached for the
        // descriptor. XC3 lost one of its two AO history targets that way (titan flicker).
        bool retry = false;
        const ImageId id = Access::FindOrInsert(*f.cache, gob, gpu_addr, retry);
        CHECK_FALSE(static_cast<bool>(id));
        CHECK(retry);
    }

    SECTION("Only a full guest overwrite releases the view before staging") {
        f.bytes[0x41] = 0x73;
        f.cache->WriteMemory(cpu_addr + 0x41, 1);
        CHECK_FALSE(Access::Find(*f.cache, gob, gpu_addr));
        CHECK(f.runtime.downloads == 0);
        CHECK(f.bytes[0x40] == 0);
        CHECK(f.bytes[0x41] == 0x73);

        const auto guest_size = CalculateGuestSizeInBytes(native);
        const std::vector<u8> replacement(guest_size, 0x73);
        f.memory->WriteBlockUnsafe(gpu_addr, replacement.data(), replacement.size());
        f.cache->WriteMemory(cpu_addr, guest_size);

        CHECK(Access::Find(*f.cache, gob, gpu_addr) == hinted);
        CHECK(f.runtime.downloads == 0);
        CHECK(f.bytes[0x40] == 0x73);
    }
}

TEST_CASE("Cached Xenoblade LUT layout is invalidated by a conflicting write",
          "[video_core][texture_cache][gob_layout]") {
    using namespace VideoCommon;
    using namespace Tegra::Texture;

    Fixture f;
    const u64 saved_program_id = Settings::GetCurrentProgramID();
    SCOPE_EXIT { Settings::SetCurrentProgramID(saved_program_id); };
    const auto program_id =
        GENERATE(0x0400E95004038001ULL, 0x0400FF500E34A001ULL, 0x0400453019AA8001ULL,
                 0x0100453019AA8000ULL);
    CAPTURE(program_id);
    Settings::SetCurrentProgramID(program_id);
    constexpr GPUVAddr gpu_addr = 0x100000;
    constexpr DAddr cpu_addr = 0x10000;
    TICEntry tic{};
    tic.address_low = gpu_addr;
    tic.format.Assign(TextureFormat::A8B8G8R8);
    tic.r_type.Assign(ComponentType::UNORM);
    tic.g_type.Assign(ComponentType::UNORM);
    tic.b_type.Assign(ComponentType::UNORM);
    tic.a_type.Assign(ComponentType::UNORM);
    tic.texture_type.Assign(TextureType::Texture3D);
    tic.header_version.Assign(TICHeaderVersion::BlockLinear);
    tic.load_store_hint.Assign(1);
    tic.width_minus_one.Assign(15);
    tic.height_minus_1.Assign(15);
    tic.depth_minus_1.Assign(15);
    auto native = ImageInfo{tic};
    native.native_tiling = true;
    auto maxwell = native;
    maxwell.native_tiling = false;
    maxwell.maxwell_gob_layout = true;
    auto& cache = *f.cache;
    const auto target = Access::Insert(cache, native, gpu_addr, cpu_addr);
    const auto lookup = Access::Insert(cache, maxwell, gpu_addr, cpu_addr);
    Access::LinkOverlap(cache, target, lookup);
    cache.MarkModification(target);
    Access::CacheLutView(cache, target, tic);
    const auto revision = Access::DescriptorRevision(cache);
    REQUIRE(Access::HasCachedView(cache, tic));

    SECTION("A render to the same native target keeps the selected view") {
        cache.MarkModification(target);
        CHECK(Access::HasCachedView(cache, tic));
        CHECK(Access::DescriptorRevision(cache) == revision);
    }
    SECTION("A guest write forces unchanged descriptors to resolve the layout again") {
        cache.WriteMemory(cpu_addr, CalculateGuestSizeInBytes(native));
        CHECK_FALSE(Access::HasCachedView(cache, tic));
        CHECK(Access::DescriptorRevision(cache) > revision);
    }
    SECTION("A GPU write to the Maxwell overlap invalidates the native view") {
        cache.MarkModification(lookup);
        CHECK_FALSE(Access::HasCachedView(cache, tic));
        CHECK(Access::DescriptorRevision(cache) > revision);
    }
    SECTION("A GPU write to another non-native overlap also invalidates the native view") {
        maxwell.maxwell_gob_layout = false;
        const auto other = Access::Insert(cache, maxwell, gpu_addr, cpu_addr);
        Access::LinkOverlap(cache, target, other);
        cache.MarkModification(other);
        CHECK_FALSE(Access::HasCachedView(cache, tic));
        CHECK(Access::DescriptorRevision(cache) > revision);
    }
    SECTION("A GPU write to the native overlap invalidates the Maxwell view") {
        cache.MarkModification(lookup);
        REQUIRE_FALSE(Access::HasCachedView(cache, tic));
        Access::CacheLutView(cache, lookup, tic);
        const auto maxwell_revision = Access::DescriptorRevision(cache);

        cache.MarkModification(lookup);
        CHECK(Access::HasCachedView(cache, tic));
        CHECK(Access::DescriptorRevision(cache) == maxwell_revision);

        cache.MarkModification(target);
        CHECK_FALSE(Access::HasCachedView(cache, tic));
        CHECK(Access::DescriptorRevision(cache) > maxwell_revision);
    }
}

TEST_CASE("A pooled image whose first use defines none of it is given zeros, any other only its "
          "layout",
          "[video_core][texture_cache][image_pool]") {
    Fixture f;
    Cache& cache = *f.cache;
    TestRuntime& runtime = f.runtime;
    const auto id = Access::Insert(cache, MakeInfo(), 0x100000, 0x10000);

    // Not from the pool: only the layout, as before.
    Access::LeaveWithoutContents(cache, id, false, true);
    CHECK(runtime.transitions == 1);
    CHECK(runtime.defined_calls == 0);

    // From the pool: the runtime gives it zeros (and may allocate staging for them if asked).
    Access::LeaveWithoutContents(cache, id, true, true);
    CHECK(runtime.defined_calls == 1);
    CHECK(runtime.defined_may_allocate);
    CHECK(runtime.transitions == 1);
    CHECK(Access::RecycledDefined(cache) == 1);

    // Where the runtime cannot (a compressed image with no memory for zeros), it is counted as
    // left; the runtime gives it its layout itself.
    runtime.defines = false;
    Access::LeaveWithoutContents(cache, id, true, false);
    CHECK(runtime.defined_calls == 2);
    CHECK_FALSE(runtime.defined_may_allocate);
    CHECK(Access::RecycledLeft(cache) == 1);
    CHECK(Access::RecycledDefined(cache) == 1);
}

namespace {
using RecycledCase = decltype(Access::FirstRecycledCase<Cache>());

// A pooled image refreshed for the first time through one of the exits that define none of it:
// the runtime is asked for zeros exactly once, and the image is no longer marked as pooled.
void CheckPooledExit(Fixture& f, VideoCommon::ImageId id, RecycledCase what, bool may_allocate) {
    auto& image = Access::Image(*f.cache, id);
    CHECK_FALSE(image.recycled);
    CHECK(f.runtime.defined_calls == 1);
    CHECK(f.runtime.defined_may_allocate == may_allocate);
    CHECK(Access::RecycledDefinedIn(*f.cache, what) == 1);
}
} // namespace

TEST_CASE("A pooled image's first refresh gives it zeros where nothing is uploaded",
          "[video_core][texture_cache][image_pool]") {
    Fixture f;
    Cache& cache = *f.cache;
    const auto id = Access::Insert(cache, MakeInfo(), 0x100000, 0x10000);
    auto& image = Access::Image(cache, id);

    SECTION("The stale-page skip") {
        // Relies on no page of this range being marked as written by a buffer (process-wide
        // state): Nx2MayBeGpuWritten would then upload instead of skipping.
        Tegra::g_nx2_ampere.store(true);
        SCOPE_EXIT {
            Tegra::g_nx2_ampere.store(false);
        };
        Access::MarkStale(cache, image.cpu_addr, image.guest_size_bytes);
        image.recycled = true;
        Access::RefreshContents(cache, id);
        CheckPooledExit(f, id, RecycledCase::StaleSkip, true);
    }
    SECTION("The host-memory backoff for a large image") {
        Access::BackOffUploads(cache);
        image.guest_size_bytes = 64ULL << 20;
        image.recycled = true;
        Access::RefreshContents(cache, id);
        CheckPooledExit(f, id, RecycledCase::MemoryBackoff, false);
    }
    SECTION("A layered upload that cannot allocate") {
        // Its staging fails, before any guest memory is read.
        f.runtime.immediate_staging = true;
        f.runtime.staging_throws = true;
        image.flags |= VideoCommon::ImageFlagBits::CompactLayers;
        image.recycled = true;
        Access::RefreshContents(cache, id);
        CheckPooledExit(f, id, RecycledCase::LayersNoMemory, false);
    }
    SECTION("An upload that cannot allocate") {
        f.runtime.immediate_staging = true;
        g_upload_throws = true;
        SCOPE_EXIT {
            g_upload_throws = false;
        };
        image.recycled = true;
        Access::RefreshContents(cache, id);
        CheckPooledExit(f, id, RecycledCase::UploadNoMemory, false);
    }
    SECTION("A refresh that is not its first leaves it to the upload") {
        image.recycled = false;
        Access::BackOffUploads(cache);
        image.guest_size_bytes = 64ULL << 20;
        Access::RefreshContents(cache, id);
        CHECK(f.runtime.defined_calls == 0);
        CHECK(f.runtime.transitions == 1);
    }
}

TEST_CASE("A pooled image whose zeros failed to record keeps its mark if the throw is caught",
          "[video_core][texture_cache][image_pool]") {
    Fixture f;
    Cache& cache = *f.cache;
    const auto id = Access::Insert(cache, MakeInfo(), 0x100000, 0x10000);
    auto& image = Access::Image(cache, id);
    f.runtime.define_throws = true;

    SECTION("The host-memory backoff") {
        Access::BackOffUploads(cache);
        image.guest_size_bytes = 64ULL << 20;
        image.recycled = true;
        CHECK_THROWS_AS(Access::RefreshContents(cache, id), std::bad_alloc);
    }
    SECTION("The recovery from an upload that cannot allocate") {
        f.runtime.immediate_staging = true;
        g_upload_throws = true;
        SCOPE_EXIT {
            g_upload_throws = false;
        };
        image.recycled = true;
        CHECK_THROWS_AS(Access::RefreshContents(cache, id), std::bad_alloc);
    }
    CHECK(image.recycled);
    CHECK(f.runtime.defined_calls == 1);
    CHECK(f.runtime.transitions == 0);
    // Both paths leave the image modified, so were the exception caught, the next refresh that
    // leaves it without contents would ask for zeros again and consume the mark.
    REQUIRE(True(image.flags & VideoCommon::ImageFlagBits::CpuModified));
    f.runtime.define_throws = false;
    Access::BackOffUploads(cache);
    image.guest_size_bytes = 64ULL << 20;
    Access::RefreshContents(cache, id);
    CHECK(f.runtime.defined_calls == 2);
    CHECK_FALSE(image.recycled);
}

TEST_CASE("A clear drops only the uploads of the bound targets it writes whole",
          "[video_core][texture_cache]") {
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_cpu_uploads = true;
    using VideoCore::Surface::PixelFormat;
    constexpr GPUVAddr color0_addr = 0x100000;
    constexpr GPUVAddr color1_addr = 0x104000;
    constexpr GPUVAddr depth_addr = 0x108000;
    auto color_info = MakeInfo();
    auto depth_info = MakeInfo();
    depth_info.format = PixelFormat::D32_FLOAT;
    const auto color0 = Access::Insert(cache, color_info, color0_addr, 0x10000);
    const auto color1 = Access::Insert(cache, color_info, color1_addr, 0x14000);
    const auto depth = Access::Insert(cache, depth_info, depth_addr, 0x18000);
    std::array<VideoCommon::ImageViewId, VideoCommon::NUM_RT> colors{};
    colors[0] = Access::View(cache, color0);
    colors[1] = Access::View(cache, color1);
    const auto depth_view = Access::View(cache, depth);

    auto& regs = Access::Regs(cache);
    regs.rt_control.count.Assign(2);
    regs.rt_control.target0.Assign(0);
    regs.rt_control.target1.Assign(1);
    regs.rt[0].address_low = static_cast<u32>(color0_addr);
    regs.rt[1].address_low = static_cast<u32>(color1_addr);
    regs.zeta_enable = 1;
    regs.zeta.address_low = static_cast<u32>(depth_addr);
    regs.surface_clip.width.Assign(64);
    regs.surface_clip.height.Assign(64);
    regs.clear_control.use_scissor.Assign(0);

    // Every target holds guest data the game wrote; which uploads does a clear keep?
    const auto clear = [&](auto&& set_clear) {
        for (const auto id : {color0, color1, depth}) {
            Access::Image(cache, id).flags |= VideoCommon::ImageFlagBits::CpuModified;
        }
        regs.clear_surface.raw = 0;
        set_clear();
        f.runtime.uploaded.clear();
        Access::ClearBound(cache, colors, depth_view);
        auto uploaded = f.runtime.uploaded;
        std::ranges::sort(uploaded);
        return uploaded;
    };
    const auto all_channels = [&](u32 target) {
        regs.clear_surface.R.Assign(1);
        regs.clear_surface.G.Assign(1);
        regs.clear_surface.B.Assign(1);
        regs.clear_surface.A.Assign(1);
        regs.clear_surface.RT.Assign(target);
    };
    // A clear of colour target 0 writes it alone: the others keep their guest data.
    CHECK(clear([&] { all_channels(0); }) == std::vector<GPUVAddr>{color1_addr, depth_addr});
    CHECK(clear([&] { all_channels(1); }) == std::vector<GPUVAddr>{color0_addr, depth_addr});
    // With a channel masked, nothing is written whole.
    CHECK(clear([&] {
              all_channels(0);
              regs.clear_surface.A.Assign(0);
          }) == std::vector<GPUVAddr>{color0_addr, color1_addr, depth_addr});
    // A depth clear writes the depth target alone.
    CHECK(clear([&] { regs.clear_surface.Z.Assign(1); }) ==
          std::vector<GPUVAddr>{color0_addr, color1_addr});
    // From another layer, it writes nothing of a single-layer target.
    CHECK(clear([&] {
              all_channels(0);
              regs.clear_surface.layer.Assign(1);
          }) == std::vector<GPUVAddr>{color0_addr, color1_addr, depth_addr});
}

TEST_CASE("A guest write ends the draw history that lets a draw into a target be skipped",
          "[video_core][texture_cache][native_pending]") {
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_cpu_uploads = true;
    constexpr GPUVAddr color_addr = 0x100000;
    constexpr DAddr color_cpu_addr = 0x10000;
    const auto color = Access::Insert(cache, MakeInfo(), color_addr, color_cpu_addr);
    auto& regs = Access::Regs(cache);
    regs.rt[0].address_low = static_cast<u32>(color_addr);
    regs.rt[0].format = Tegra::RenderTargetFormat::A8B8G8R8_UNORM;
    Access::BindColor0(cache, color);

    // Drawn in one frame, it has a history in the next.
    Access::DrawInto(cache, color);
    REQUIRE_FALSE(cache.ColorTargetWrittenBeforeThisFrame(0));
    Access::NextFrame(cache);
    REQUIRE(cache.ColorTargetWrittenBeforeThisFrame(0));

    // The pipeline lookup of the next draw asks before anything uploads the guest's bytes.
    cache.WriteMemory(color_cpu_addr, 0x100);
    CHECK_FALSE(cache.ColorTargetWrittenBeforeThisFrame(0));

    SECTION("A first draw uploads them") {
        Access::DrawInto(cache, color);
        REQUIRE(f.runtime.uploaded == std::vector<GPUVAddr>{color_addr, color_addr});
    }
    SECTION("A clear of the whole target replaces them") {
        std::array<VideoCommon::ImageViewId, VideoCommon::NUM_RT> colors{};
        colors[0] = Access::View(cache, color);
        regs.rt_control.count.Assign(1);
        regs.rt_control.target0.Assign(0);
        regs.surface_clip.width.Assign(64);
        regs.surface_clip.height.Assign(64);
        regs.clear_control.use_scissor.Assign(0);
        regs.clear_surface.raw = 0;
        regs.clear_surface.R.Assign(1);
        regs.clear_surface.G.Assign(1);
        regs.clear_surface.B.Assign(1);
        regs.clear_surface.A.Assign(1);
        f.runtime.uploaded.clear();
        Access::ClearBound(cache, colors, {});
        REQUIRE(f.runtime.uploaded.empty());
        Access::BindColor0(cache, color);
        CHECK_FALSE(cache.ColorTargetWrittenBeforeThisFrame(0));
        Access::DrawInto(cache, color);
    }
    REQUIRE(False(Access::Image(cache, color).flags & VideoCommon::ImageFlagBits::CpuModified));
    // A second draw of the same frame may not be skipped either, one of the next frame may.
    CHECK_FALSE(cache.ColorTargetWrittenBeforeThisFrame(0));
    Access::NextFrame(cache);
    CHECK(cache.ColorTargetWrittenBeforeThisFrame(0));
}

TEST_CASE("An unmap off the GPU thread leaves images in a framebuffer to the GPU thread",
          "[video_core][texture_cache][memory_manager]") {
    Fixture f;
    auto& cache = *f.cache;
    Tegra::GPU gpu{f.system, true, false};
    constexpr GPUVAddr gpu_addr = 0x100000;
    constexpr DAddr cpu_addr = 0x10000;
    const auto info = MakeInfo();
    const auto id = Access::Insert(cache, info, gpu_addr, cpu_addr);
    Access::RegisterAllocation(cache, id);
    std::array<VideoCommon::ImageViewId, VideoCommon::NUM_RT> colors{};
    colors[0] = Access::View(cache, id);
    const bool in_framebuffer = GENERATE(false, true);
    CAPTURE(in_framebuffer);
    if (in_framebuffer) {
        f.runtime.allow_framebuffers = true;
        Access::MakeFramebuffer(cache, colors);
    }
    f.runtime.deferred_clear_flushes = 0;

    std::jthread gpu_thread{[&](std::stop_token stop) {
        VideoCommon::GpuSplit::MarkGpuThread();
        while (!stop.stop_requested()) {
            gpu.TickWork();
            std::this_thread::yield();
        }
    }};
    const auto gpu_thread_id = gpu_thread.get_id();
    std::thread{[&] { cache.UnmapMemory(gpu, cpu_addr, 0x4000); }}.join();
    gpu_thread.request_stop();
    gpu_thread.join();

    CHECK_FALSE(Access::Find(cache, info, gpu_addr));
    CHECK((f.runtime.deferred_clear_flushes != 0) == in_framebuffer);
    if (in_framebuffer) {
        CHECK(f.runtime.deferred_clear_thread == gpu_thread_id);
    }
}

TEST_CASE("A clear refreshes a target bound at a slot it does not name and a 3D target",
          "[video_core][texture_cache]") {
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_cpu_uploads = true;
    constexpr GPUVAddr color_addr = 0x100000;
    constexpr GPUVAddr volume_addr = 0x10c000;
    const auto color = Access::Insert(cache, MakeInfo(), color_addr, 0x10000);
    auto volume_info = MakeInfo();
    volume_info.type = VideoCommon::ImageType::e3D;
    volume_info.size = {16, 16, 2};
    const auto volume = Access::Insert(cache, volume_info, volume_addr, 0x1c000);

    auto& regs = Access::Regs(cache);
    regs.surface_clip.width.Assign(64);
    regs.surface_clip.height.Assign(64);
    regs.clear_control.use_scissor.Assign(0);
    regs.rt_control.target0.Assign(0);
    regs.rt_control.target1.Assign(1);
    const auto clear = [&](const std::array<VideoCommon::ImageViewId, VideoCommon::NUM_RT>& colors,
                           u32 named) {
        for (const auto id : {color, volume}) {
            Access::Image(cache, id).flags |= VideoCommon::ImageFlagBits::CpuModified;
        }
        regs.clear_surface.raw = 0;
        regs.clear_surface.R.Assign(1);
        regs.clear_surface.G.Assign(1);
        regs.clear_surface.B.Assign(1);
        regs.clear_surface.A.Assign(1);
        regs.clear_surface.RT.Assign(named);
        f.runtime.uploaded.clear();
        Access::ClearBound(cache, colors, {});
        return f.runtime.uploaded;
    };

    // One target bound at slots 0 and 1, the clear naming slot 1: slot 0 is not the one the
    // clear writes, so the target is refreshed there first (wasted here, but by the rule), and
    // only then invalidated at slot 1.
    std::array<VideoCommon::ImageViewId, VideoCommon::NUM_RT> twice{};
    twice[0] = Access::View(cache, color);
    twice[1] = twice[0];
    regs.rt_control.count.Assign(2);
    regs.rt[0].address_low = static_cast<u32>(color_addr);
    regs.rt[1].address_low = static_cast<u32>(color_addr);
    CHECK(clear(twice, 1) == std::vector<GPUVAddr>{color_addr});

    // A 3D target: the clear writes only the slices bound, so its guest data is kept.
    std::array<VideoCommon::ImageViewId, VideoCommon::NUM_RT> volume_bound{};
    volume_bound[0] = Access::View(cache, volume, VideoCommon::ImageViewType::e3D);
    regs.rt_control.count.Assign(1);
    regs.rt[0].address_low = static_cast<u32>(volume_addr);
    regs.rt[1].address_low = 0;
    CHECK(clear(volume_bound, 0) == std::vector<GPUVAddr>{volume_addr});
}

TEST_CASE("Xenoblade Chronicles 2 reads copies of the colour targets a draw samples and writes",
          "[video_core][texture_cache]") {
    using VideoCommon::CopiesColorFeedback;
    using VideoCore::Surface::PixelFormat;
    constexpr u64 xenoblade2 = 0x0400E95004038001ULL;
    constexpr u64 other = 0x0400F2C0115B6001ULL;
    for (const auto format : {PixelFormat::A8B8G8R8_UNORM, PixelFormat::R16G16B16A16_FLOAT,
                              PixelFormat::R16_FLOAT}) {
        CHECK(CopiesColorFeedback(format, xenoblade2));
        CHECK_FALSE(CopiesColorFeedback(format, other));
    }
    CHECK(CopiesColorFeedback(PixelFormat::A2B10G10R10_UNORM, xenoblade2));
    CHECK(CopiesColorFeedback(PixelFormat::A2B10G10R10_UNORM, other));
    // Depth targets have a path of their own.
    CHECK_FALSE(CopiesColorFeedback(PixelFormat::D32_FLOAT, xenoblade2));
}

TEST_CASE("The Xenoblade GOB selector covers XC2, DE, X and XC3",
          "[video_core][texture_cache][gob_layout]") {
    CHECK(VideoCommon::UsesXenobladeLutLayout(0x0400E95004038001ULL));
    CHECK(VideoCommon::UsesXenobladeLutLayout(0x0400FF500E34A001ULL));
    CHECK(VideoCommon::UsesXenobladeLutLayout(0x0400453019AA8001ULL));
    CHECK(VideoCommon::UsesXenobladeLutLayout(0x0100453019AA8000ULL));
    CHECK(VideoCommon::UsesXenobladeLutLayout(0x040074F013262001ULL));
    CHECK_FALSE(VideoCommon::UsesXenobladeLutLayout(0x0400F2C0115B6001ULL));
    CHECK_FALSE(VideoCommon::UsesXenobladeLutLayout(0x04007EF00011E001ULL));
    CHECK_FALSE(VideoCommon::UsesXenobladeLutLayout(0x0400C3F00006E000ULL));
    CHECK(VideoCommon::IsZeldaSwitch2Title(0x0400F2C0115B6001ULL));
    CHECK(VideoCommon::IsZeldaSwitch2Title(0x04007EF00011E001ULL));
    CHECK_FALSE(VideoCommon::IsZeldaSwitch2Title(0x0100F2C0115B6000ULL));
    CHECK_FALSE(VideoCommon::IsZeldaSwitch2Title(0x01007EF00011E000ULL));
    CHECK(VideoCommon::UsesHintedMaxwellGob(0x0400F2C0115B6001ULL));
    CHECK(VideoCommon::UsesHintedMaxwellGob(0x04007EF00011E001ULL));
    CHECK(VideoCommon::UsesAllFormatHintedMaxwellGob(VideoCommon::Mp4Ns2eProgramId));
    CHECK(VideoCommon::UsesHintedMaxwellGob(VideoCommon::Mp4Ns2eProgramId));
    CHECK_FALSE(VideoCommon::UsesAllFormatHintedMaxwellGob(0x010019A01E2F2000ULL));
    CHECK_FALSE(VideoCommon::UsesHintedMaxwellGob(0x010019A01E2F2000ULL));
    CHECK(VideoCommon::UsesAllFormatHintedMaxwellGob(VideoCommon::PokemonScarletNs2ProgramId));
    CHECK(VideoCommon::UsesHintedMaxwellGob(VideoCommon::PokemonScarletNs2ProgramId));
    CHECK_FALSE(VideoCommon::UsesAllFormatHintedMaxwellGob(0x0100A3D008C5C000ULL));
    CHECK(VideoCommon::UsesAllFormatHintedMaxwellGob(0x0400152000022000ULL));
    CHECK(VideoCommon::UsesHintedMaxwellGob(0x0400152000022000ULL));
    CHECK_FALSE(VideoCommon::UsesHintedMaxwellGob(0x0100152000022000ULL));
    CHECK(VideoCommon::UsesAllFormatHintedMaxwellGob(VideoCommon::SuperMarioOdysseyNs2ProgramId));
    CHECK(VideoCommon::UsesHintedMaxwellGob(VideoCommon::SuperMarioOdysseyNs2ProgramId));
    CHECK_FALSE(VideoCommon::UsesAllFormatHintedMaxwellGob(0x0100000000010000ULL));
    CHECK_FALSE(VideoCommon::UsesHintedMaxwellGob(0x0100000000010000ULL));
    CHECK_FALSE(VideoCommon::UsesHintedMaxwellGob(0x0400C3F00006E000ULL));
}

TEST_CASE("The collector writes its victims back after one GPU wait",
          "[video_core][texture_cache][collector_writeback]") {
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_finish = true;
    f.runtime.separate_downloads = true;
    const auto info = MakeInfo();
    // Three GPU-written 64x64 RGBA8 images, 16 KiB of guest memory each, side by side.
    constexpr size_t GuestSize = 0x4000;
    constexpr std::array<u8, 3> fills{0xA1, 0xB2, 0xC3};
    std::array<VideoCommon::ImageId, 3> ids{};
    for (size_t i = 0; i < ids.size(); ++i) {
        ids[i] = Access::Insert(cache, info, 0x100000 + i * GuestSize, 0x10000 + i * GuestSize);
        const auto size = Access::Image(cache, ids[i]).unswizzled_size_bytes;
        Access::WriteGpu(cache, ids[i], std::vector<u8>(size, fills[i]));
    }
    const auto guest_filled = [&](size_t i, u8 value) {
        const u8* guest = f.bytes + i * GuestSize;
        return std::all_of(guest, guest + GuestSize, [value](u8 byte) { return byte == value; });
    };

    SECTION("Every victim lands") {
        Access::CollectOutOfMemory(cache);
        // One wait for the batch (it was one per image).
        CHECK(f.runtime.downloads == 3);
        CHECK(f.runtime.finishes == 1);
        for (size_t i = 0; i < ids.size(); ++i) {
            CAPTURE(i);
            CHECK(guest_filled(i, fills[i]));
            CHECK(Access::ImagesIn(cache, 0x10000 + i * GuestSize, GuestSize) == 0);
        }
    }
    SECTION("A victim under a collected guest write stays cached") {
        // A guest write into the second image's memory, collected but not applied yet.
        cache.SetPendingCpuWrites([](const std::function<void(DAddr, size_t)>& callback) {
            callback(0x10000 + GuestSize + 0x100, 0x10);
        });
        Access::CollectOutOfMemory(cache);
        CHECK(f.runtime.finishes == 1);
        CHECK(guest_filled(0, fills[0]));
        CHECK(guest_filled(1, 0));
        CHECK(guest_filled(2, fills[2]));
        CHECK(Access::ImagesIn(cache, 0x10000, GuestSize) == 0);
        CHECK(Access::ImagesIn(cache, 0x10000 + GuestSize, GuestSize) == 1);
        CHECK(Access::ImagesIn(cache, 0x10000 + 2 * GuestSize, GuestSize) == 0);
    }
    SECTION("Out of staging memory, the batch is written back to make room") {
        f.runtime.max_reserved = 1;
        Access::CollectOutOfMemory(cache);
        // The second and third requests failed while the batch held a buffer: each wrote the
        // batch back and was tried again alone.
        CHECK(f.runtime.downloads == 5);
        CHECK(f.runtime.finishes == 3);
        CHECK(f.runtime.reserved_downloads == 0);
        for (size_t i = 0; i < ids.size(); ++i) {
            CAPTURE(i);
            CHECK(guest_filled(i, fills[i]));
            CHECK(Access::ImagesIn(cache, 0x10000 + i * GuestSize, GuestSize) == 0);
        }
    }
    SECTION("A staging failure with an empty batch leaves nothing reserved") {
        f.runtime.max_reserved = 0;
        CHECK_THROWS(Access::CollectOutOfMemory(cache));
        CHECK(f.runtime.reserved_downloads == 0);
        CHECK(f.runtime.finishes == 0);
        for (size_t i = 0; i < ids.size(); ++i) {
            CHECK(Access::ImagesIn(cache, 0x10000 + i * GuestSize, GuestSize) == 1);
        }
    }
}

TEST_CASE("Without memory for staging, the collector keeps what it can't write back",
          "[video_core][texture_cache][collector_writeback]") {
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_finish = true;
    f.runtime.separate_downloads = true;
    const auto info = MakeInfo();
    constexpr size_t GuestSize = 0x4000;
    std::array<VideoCommon::ImageId, 3> ids{};
    for (size_t i = 0; i < ids.size(); ++i) {
        ids[i] = Access::Insert(cache, info, 0x100000 + i * GuestSize, 0x10000 + i * GuestSize);
        const auto size = Access::Image(cache, ids[i]).unswizzled_size_bytes;
        Access::WriteGpu(cache, ids[i], std::vector<u8>(size, 0xA1));
    }
    const auto guest_filled = [&](u8 value) {
        return std::all_of(f.bytes, f.bytes + ids.size() * GuestSize,
                           [value](u8 byte) { return byte == value; });
    };

    f.runtime.no_download_memory = true;
    REQUIRE_NOTHROW(Access::CollectOutOfMemory(cache));
    // Each failed request waits for the GPU, so the others aren't tried.
    CHECK(f.runtime.refused_downloads == 1);
    CHECK(f.runtime.reserved_downloads == 0);
    CHECK(Access::ImagesIn(cache, 0x10000, ids.size() * GuestSize) == ids.size());
    CHECK(guest_filled(0));

    f.runtime.no_download_memory = false;
    Access::CollectOutOfMemory(cache);
    CHECK(Access::ImagesIn(cache, 0x10000, ids.size() * GuestSize) == 0);
    CHECK(guest_filled(0xA1));
}

TEST_CASE("Without memory for staging, an overlapped image goes without its write-back",
          "[video_core][texture_cache][collector_writeback]") {
    const u64 program_id = Settings::GetCurrentProgramID();
    const bool ampere = Tegra::g_nx2_ampere.load();
    SCOPE_EXIT {
        Settings::SetCurrentProgramID(program_id);
        Tegra::g_nx2_ampere = ampere;
    };
    Settings::SetCurrentProgramID(
        VideoCommon::WritebackSwitches::KirbyForgottenLandNs2eProgramId);
    Tegra::g_nx2_ampere = true;
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_finish = true;
    f.runtime.separate_downloads = true;
    constexpr size_t GuestSize = 0x4000;
    const auto id = Access::Insert(cache, MakeInfo(), 0x100000, 0x10000);
    Access::WriteGpu(cache, id,
                     std::vector<u8>(Access::Image(cache, id).unswizzled_size_bytes, 0xA1));
    Access::Image(cache, id).flags |= VideoCommon::ImageFlagBits::BadOverlap;
    const auto guest_filled = [&](u8 value) {
        return std::all_of(f.bytes, f.bytes + GuestSize,
                           [value](u8 byte) { return byte == value; });
    };

    SECTION("The collector drops it") {
        f.runtime.no_download_memory = true;
        REQUIRE_NOTHROW(Access::CollectOutOfMemory(cache));
        CHECK(f.runtime.refused_downloads == 1);
        CHECK(Access::WaitingWritebacks(cache) == 0);
        CHECK(Access::ImagesIn(cache, 0x10000, GuestSize) == 0);
        CHECK(Access::IsStale(cache, 0x10000, GuestSize));
        CHECK(guest_filled(0));
    }
    SECTION("The collector writes it back with memory") {
        Access::CollectOutOfMemory(cache);
        CHECK(Access::WaitingWritebacks(cache) == 1);
        CHECK(Access::ImagesIn(cache, 0x10000, GuestSize) == 0);
        f.runtime.completed_tick = f.runtime.current_tick;
        Access::PollWritebacks(cache);
        CHECK(guest_filled(0xA1));
        CHECK(f.runtime.reserved_downloads == 0);
    }
    SECTION("An older write-back leaves the bytes of one that was dropped") {
        const bool same_pass = GENERATE(false, true);
        CAPTURE(same_pass);
        if (!same_pass) {
            Access::CollectOutOfMemory(cache);
            REQUIRE(Access::WaitingWritebacks(cache) == 1);
        }
        // Newer, over the second half.
        const auto newer = Access::Insert(cache, MakeInfo(), 0x102000, 0x12000);
        Access::WriteGpu(cache, newer,
                         std::vector<u8>(Access::Image(cache, newer).unswizzled_size_bytes, 0xB2));
        Access::Image(cache, newer).flags |= VideoCommon::ImageFlagBits::BadOverlap;
        f.runtime.max_downloads = 1;
        Access::CollectOutOfMemory(cache);
        CHECK(f.runtime.refused_downloads == 1);
        REQUIRE(Access::WaitingWritebacks(cache) == 1);
        CHECK(Access::ImagesIn(cache, 0x10000, 0x6000) == 0);
        f.runtime.completed_tick = f.runtime.current_tick;
        Access::PollWritebacks(cache);
        const auto filled = [&](size_t begin, size_t end, u8 value) {
            return std::all_of(f.bytes + begin, f.bytes + end,
                               [value](u8 byte) { return byte == value; });
        };
        CHECK(filled(0, 0x2000, 0xA1));
        CHECK(filled(0x2000, 0x6000, 0));
    }
    SECTION("An image made over it is made without it") {
        const auto made = Access::Insert(cache, MakeInfo(), 0x100000, 0x10000);
        f.runtime.no_download_memory = true;
        REQUIRE_NOTHROW(Access::WriteBackOverlap(cache, made, id));
        REQUIRE_NOTHROW(Access::WriteBackOverlap(cache, made, id));
        CHECK(f.runtime.refused_downloads == 1);
        CHECK(Access::WaitingWritebacks(cache) == 0);
        CHECK(Access::ImagesIn(cache, 0x10000, GuestSize) == 2);
    }
}

TEST_CASE("Without memory for a download's helper, the collector keeps what it can't write back",
          "[video_core][texture_cache][collector_writeback]") {
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_finish = true;
    f.runtime.separate_downloads = true;
    constexpr size_t GuestSize = 0x4000;
    constexpr size_t Count = 3;
    for (size_t i = 0; i < Count; ++i) {
        const auto id =
            Access::Insert(cache, MakeInfo(), 0x100000 + i * GuestSize, 0x10000 + i * GuestSize);
        const auto size = Access::Image(cache, id).unswizzled_size_bytes;
        Access::WriteGpu(cache, id, std::vector<u8>(size, 0xA1));
    }
    // The first images of a pass can be waiting for their write-back when the refusal comes.
    const u32 written = GENERATE(0U, 1U);
    CAPTURE(written);
    f.runtime.max_helpers = written;
    REQUIRE_NOTHROW(Access::CollectOutOfMemory(cache));
    // Each refusal waits for the GPU, so the others aren't tried.
    CHECK(f.runtime.refused_helpers == 1);
    CHECK(f.runtime.reserved_downloads == 0);
    CHECK(Access::ImagesIn(cache, 0x10000, Count * GuestSize) == Count - written);
    for (size_t i = 0; i < Count; ++i) {
        const u8* const guest = f.bytes + i * GuestSize;
        const bool cached = Access::ImagesIn(cache, 0x10000 + i * GuestSize, GuestSize) != 0;
        const u8 expected = cached ? 0 : 0xA1;
        CHECK(std::all_of(guest, guest + GuestSize,
                          [expected](u8 byte) { return byte == expected; }));
    }

    f.runtime.max_helpers = std::numeric_limits<u32>::max();
    Access::CollectOutOfMemory(cache);
    CHECK(f.runtime.reserved_downloads == 0);
    CHECK(Access::ImagesIn(cache, 0x10000, Count * GuestSize) == 0);
    CHECK(std::all_of(f.bytes, f.bytes + Count * GuestSize, [](u8 byte) { return byte == 0xA1; }));
}

TEST_CASE("Without memory for a download's helper, an overlapped image goes without its write-back",
          "[video_core][texture_cache][collector_writeback]") {
    const u64 program_id = Settings::GetCurrentProgramID();
    const bool ampere = Tegra::g_nx2_ampere.load();
    SCOPE_EXIT {
        Settings::SetCurrentProgramID(program_id);
        Tegra::g_nx2_ampere = ampere;
    };
    Settings::SetCurrentProgramID(
        VideoCommon::WritebackSwitches::KirbyForgottenLandNs2eProgramId);
    Tegra::g_nx2_ampere = true;
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_finish = true;
    f.runtime.separate_downloads = true;
    f.runtime.max_helpers = 0;
    constexpr size_t GuestSize = 0x4000;
    const auto id = Access::Insert(cache, MakeInfo(), 0x100000, 0x10000);
    Access::WriteGpu(cache, id,
                     std::vector<u8>(Access::Image(cache, id).unswizzled_size_bytes, 0xA1));
    Access::Image(cache, id).flags |= VideoCommon::ImageFlagBits::BadOverlap;

    SECTION("The collector drops it") {
        REQUIRE_NOTHROW(Access::CollectOutOfMemory(cache));
        CHECK(Access::ImagesIn(cache, 0x10000, GuestSize) == 0);
        CHECK(Access::IsStale(cache, 0x10000, GuestSize));
    }
    SECTION("An image made over it is made without it") {
        const auto made = Access::Insert(cache, MakeInfo(), 0x100000, 0x10000);
        REQUIRE_NOTHROW(Access::WriteBackOverlap(cache, made, id));
        REQUIRE_NOTHROW(Access::WriteBackOverlap(cache, made, id));
        CHECK(Access::ImagesIn(cache, 0x10000, GuestSize) == 2);
    }
    CHECK(f.runtime.refused_helpers == 1);
    CHECK(f.runtime.reserved_downloads == 0);
    CHECK(Access::WaitingWritebacks(cache) == 0);
    CHECK(std::all_of(f.bytes, f.bytes + GuestSize, [](u8 byte) { return byte == 0; }));
}

TEST_CASE("A render target made again at another size", "[video_core][texture_cache][writeback]") {
    using namespace VideoCommon;
    using namespace VideoCommon::WritebackSwitches;
    const u64 saved_program_id = Settings::GetCurrentProgramID();
    const auto saved_backend = Settings::values.renderer_backend.GetValue();
    const bool ampere = Tegra::g_nx2_ampere.load();
    SCOPE_EXIT {
        Settings::SetCurrentProgramID(saved_program_id);
        Settings::values.renderer_backend.SetValue(saved_backend);
        Tegra::g_nx2_ampere = ampere;
    };
    Settings::SetCurrentProgramID(KirbyForgottenLandNs2eProgramId);
    Settings::values.renderer_backend.SetValue(Settings::RendererBackend::Vulkan);
    Tegra::g_nx2_ampere = true;
    constexpr GPUVAddr gpu_addr = 0x100000;
    constexpr DAddr cpu_addr = 0x10000;
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_finish = true;
    f.runtime.immediate_downloads = true;
    f.runtime.separate_downloads = true;
    f.runtime.allow_cpu_uploads = true;

    auto& regs = Access::Regs(cache);
    regs.rt_control.count.Assign(1);
    regs.rt_control.target0.Assign(0);
    regs.rt[0].address_low = static_cast<u32>(gpu_addr);
    regs.rt[0].format = Tegra::RenderTargetFormat::A8B8G8R8_UNORM;
    regs.rt[0].depth.Assign(1);
    regs.surface_clip.width.Assign(128);
    regs.surface_clip.height.Assign(128);
    regs.color_mask_common = 1;
    regs.color_mask[0].raw = 0x1111;
    // The pixel shader's header, whose word at 0x48 names the components it outputs.
    constexpr GPUVAddr shader_addr = 0x140000;
    f.memory->Map(shader_addr, cpu_addr + 0x10000, 0x10000, Tegra::PTEKind::PITCH, true);
    const auto shader_outputs = [&](u32 outputs) {
        std::memcpy(f.bytes + 0x10000 + 0x48, &outputs, sizeof(outputs));
    };
    regs.pipelines[5].enable.Assign(1);
    regs.pipelines[5].offset = static_cast<u32>(shader_addr);
    shader_outputs(0xF);
    const auto draw = [&](u32 width, u32 height) {
        regs.rt[0].width = width;
        regs.rt[0].height = height;
        Access::Draw(cache);
        const auto view = Access::Targets(cache).color_buffer_ids[0];
        REQUIRE(view);
        const auto id = cache.GetImageView(view).image_id;
        auto& image = Access::Image(cache, id);
        CHECK(image.info.size == Extent3D{width, height, 1});
        return id;
    };
    const auto fill = [&](ImageId id, u8 value) {
        auto& image = Access::Image(cache, id);
        image.gpu_bytes.assign(image.unswizzled_size_bytes, value);
    };
    const auto guest_filled = [&](size_t begin, size_t end, u8 value) {
        return std::all_of(f.bytes + begin, f.bytes + end,
                           [value](u8 byte) { return byte == value; });
    };
    const auto old = draw(64, 64);
    fill(old, 0xA1);

    SECTION("The old one is neither saved nor waited for") {
        draw(128, 128);
        CHECK(f.runtime.downloads == 0);
        CHECK(f.runtime.finishes == 0);
        CHECK(Access::WaitingWritebacks(cache) == 0);
        CHECK(True(Access::Image(cache, old).flags & ImageFlagBits::GpuModified));

        SECTION("A smaller one does not either") {
            draw(96, 64);
            CHECK(f.runtime.downloads == 0);
            CHECK(f.runtime.finishes == 0);
        }
    }
    SECTION("A CPU read still gets what the new one does not cover") {
        const auto large = draw(128, 128);
        fill(large, 0xB2);
        const auto small = draw(64, 64);
        REQUIRE(small == old);
        fill(small, 0xC3);
        cache.DownloadMemory(cpu_addr, 0x10000);
        CHECK(guest_filled(0, 0x4000, 0xC3));
        CHECK(guest_filled(0x4000, 0x10000, 0xB2));
    }
    SECTION("The collector still saves the old one when it drops it") {
        const auto large = draw(128, 128);
        fill(large, 0xB2);
        Access::Image(cache, old).flags |= ImageFlagBits::BadOverlap;
        Access::CollectOutOfMemory(cache);
        f.runtime.completed_tick = f.runtime.current_tick;
        Access::PollWritebacks(cache);
        CHECK(Access::ImagesIn(cache, cpu_addr, 0x10000) == 0);
        CHECK(f.runtime.downloads == 2);
        CHECK(guest_filled(0, 0x10000, 0xB2));
    }
    SECTION("A sampled image over it still gets its bytes") {
        auto info = Access::Image(cache, old).info;
        info.size = {128, 128, 1};
        bool retry = false;
        const auto sampled = Access::FindOrInsert(cache, info, gpu_addr, retry);
        REQUIRE(sampled != old);
        CHECK(f.runtime.downloads == 1);
        CHECK(Access::WaitingWritebacks(cache) == 1);
        f.runtime.completed_tick = f.runtime.current_tick;
        Access::PollWritebacks(cache);
        CHECK(guest_filled(0, 0x4000, 0xA1));
        CHECK(True(Access::Image(cache, sampled).flags & ImageFlagBits::CpuModified));
    }
    SECTION("One that was not drawn as a target is still saved") {
        Access::Image(cache, old).first_written_frame = 0;
        draw(128, 128);
        CHECK(f.runtime.downloads == 1);
        CHECK(f.runtime.finishes == 1);
        CHECK(guest_filled(0, 0x4000, 0xA1));
    }
    SECTION("One is still saved when the first draw reads it or leaves a channel out") {
        SECTION("By its mask") {
            regs.color_mask[0].raw = 0x0111;
        }
        SECTION("By its shader") {
            shader_outputs(0x7);
        }
        SECTION("By having no pixel shader") {
            regs.pipelines[5].enable.Assign(0);
        }
        SECTION("By blending with it") {
            regs.blend.enable[0] = 1;
        }
        draw(128, 128);
        CHECK(f.runtime.downloads == 1);
        CHECK(f.runtime.finishes == 1);
        CHECK(guest_filled(0, 0x4000, 0xA1));
    }
    SECTION("One is still saved when the first clear leaves a channel out") {
        const bool alpha = GENERATE(false, true);
        CAPTURE(alpha);
        regs.rt[0].width = regs.rt[0].height = 128;
        // Not the whole target, so the clear alone does not stand in for its contents.
        regs.surface_clip.width.Assign(120);
        regs.clear_surface.R.Assign(1);
        regs.clear_surface.G.Assign(1);
        regs.clear_surface.B.Assign(1);
        regs.clear_surface.A.Assign(alpha ? 1 : 0);
        Access::Clear(cache);
        CHECK(f.runtime.downloads == (alpha ? 0U : 1U));
    }
    SECTION("One in another format is still saved") {
        regs.rt[0].format = Tegra::RenderTargetFormat::R16G16B16A16_FLOAT;
        draw(64, 128);
        CHECK(f.runtime.downloads == 1);
        CHECK(f.runtime.finishes == 1);
        CHECK(guest_filled(0, 0x4000, 0xA1));
    }
    SECTION("The other titles still save it") {
        Settings::SetCurrentProgramID(
            GENERATE(DuskbloodsNetworkTestProgramId, FireEmblemFortunesWeaveProgramId));
        draw(128, 128);
        CHECK(f.runtime.downloads == 1);
        CHECK(f.runtime.finishes == 1);
        CHECK(guest_filled(0, 0x4000, 0xA1));
    }
}

TEST_CASE("Hinted BC7 lookup waits while there is no memory to read its bytes back",
          "[video_core][texture_cache][gob_layout]") {
    using namespace VideoCommon;

    Fixture f;
    auto& cache = *f.cache;
    f.runtime.separate_downloads = true;
    constexpr GPUVAddr gpu_addr = 0x100000;
    constexpr DAddr cpu_addr = 0x10000;
    auto native = MakeInfo();
    native.native_tiling = true;
    auto gob = MakeInfo();
    gob.format = PixelFormat::BC7_UNORM;
    gob.maxwell_gob_layout = true;
    const auto target = Access::Insert(cache, native, gpu_addr, cpu_addr);
    const auto hinted = Access::Insert(cache, gob, gpu_addr, cpu_addr);
    Access::WriteGpu(cache, target, std::vector<u8>(CalculateUnswizzledSizeBytes(native), 0x5A));

    const bool helper = GENERATE(false, true);
    CAPTURE(helper);
    f.runtime.no_download_memory = !helper;
    f.runtime.max_helpers = helper ? 0 : std::numeric_limits<u32>::max();
    for (int i = 0; i < 2; ++i) {
        bool retry = false;
        CHECK_FALSE(static_cast<bool>(Access::FindOrInsert(cache, gob, gpu_addr, retry)));
        CHECK(retry);
    }
    CHECK(f.runtime.refused_downloads + f.runtime.refused_helpers == 1);
    CHECK(f.runtime.reserved_downloads == 0);
    CHECK(Access::WaitingWritebacks(cache) == 0);
    CHECK(f.bytes[0] == 0);

    f.runtime.no_download_memory = false;
    f.runtime.max_helpers = std::numeric_limits<u32>::max();
    Access::AdvanceFrames(cache, 60);
    CHECK_FALSE(static_cast<bool>(Access::Find(cache, gob, gpu_addr)));
    CHECK(Access::WaitingWritebacks(cache) == 1);
    f.runtime.completed_tick = f.runtime.current_tick;
    Access::PollWritebacks(cache);
    CHECK(f.bytes[0] == 0x5A);
    CHECK(Access::Find(cache, gob, gpu_addr) == hinted);
}

TEST_CASE("A hinted cube array takes the Maxwell GOB order",
          "[video_core][texture_cache][gob_layout]") {
    using namespace Tegra::Texture;
    using VideoCore::Surface::PixelFormat;

    const auto make_tic = [](TextureFormat format, ComponentType type, TextureType texture_type,
                             u32 hint) {
        TICEntry tic{};
        tic.address_low = 0x100000;
        tic.format.Assign(format);
        tic.r_type.Assign(type);
        tic.g_type.Assign(type);
        tic.b_type.Assign(type);
        tic.a_type.Assign(type);
        tic.texture_type.Assign(texture_type);
        tic.header_version.Assign(TICHeaderVersion::BlockLinear);
        tic.load_store_hint.Assign(hint);
        tic.width_minus_one.Assign(63);
        tic.height_minus_1.Assign(63);
        tic.depth_minus_1.Assign(0);
        return tic;
    };

    SECTION("A hinted BC6H cube array keeps the Maxwell order") {
        const auto tic = make_tic(TextureFormat::BC6H_U16, ComponentType::FLOAT,
                                  TextureType::TextureCubeArray, 1);
        const VideoCommon::ImageInfo info{tic};
        CHECK(info.format == PixelFormat::BC6H_UFLOAT);
        CHECK(info.type == VideoCommon::ImageType::e2D);
        CHECK(info.resources.layers == 6);
        CHECK(info.maxwell_gob_layout);
    }

    SECTION("A hinted RGBA8 cube array keeps the Maxwell order") {
        const auto tic = make_tic(TextureFormat::A8B8G8R8, ComponentType::UNORM,
                                  TextureType::TextureCubeArray, 1);
        const VideoCommon::ImageInfo info{tic};
        CHECK(info.format == PixelFormat::A8B8G8R8_UNORM);
        CHECK(info.maxwell_gob_layout);
    }

    SECTION("The cache keeps the cube array's Maxwell order") {
        Fixture f;
        const auto tic = make_tic(TextureFormat::BC6H_U16, ComponentType::FLOAT,
                                  TextureType::TextureCubeArray, 1);
        const auto id = Access::Insert(*f.cache, VideoCommon::ImageInfo{tic}, 0x100000, 0x10000);
        CHECK(Access::Info(*f.cache, id).maxwell_gob_layout);
    }

    SECTION("An unhinted cube array and a hinted 2D or 3D image keep the native order") {
        CHECK_FALSE(VideoCommon::ImageInfo{make_tic(TextureFormat::BC6H_U16, ComponentType::FLOAT,
                                                    TextureType::TextureCubeArray, 0)}
                        .maxwell_gob_layout);
        CHECK_FALSE(VideoCommon::ImageInfo{make_tic(TextureFormat::BC6H_U16, ComponentType::FLOAT,
                                                    TextureType::Texture2D, 1)}
                        .maxwell_gob_layout);
        CHECK_FALSE(VideoCommon::ImageInfo{make_tic(TextureFormat::A8B8G8R8, ComponentType::UNORM,
                                                    TextureType::Texture3D, 1)}
                        .maxwell_gob_layout);
    }
}

TEST_CASE("A hinted Xenoblade R8 cube array prefers the authoritative GPU image",
          "[video_core][texture_cache][gob_layout]") {
    using namespace Tegra::Texture;
    Fixture f;
    const u64 program_id = Settings::GetCurrentProgramID();
    SCOPE_EXIT { Settings::SetCurrentProgramID(program_id); };
    Settings::SetCurrentProgramID(0x0400E95004038001ULL);

    TICEntry tic{};
    tic.address_low = 0x100000;
    tic.format.Assign(TextureFormat::R8);
    tic.r_type.Assign(ComponentType::UNORM);
    tic.g_type.Assign(ComponentType::UNORM);
    tic.b_type.Assign(ComponentType::UNORM);
    tic.a_type.Assign(ComponentType::UNORM);
    tic.texture_type.Assign(TextureType::TextureCubeArray);
    tic.header_version.Assign(TICHeaderVersion::BlockLinear);
    tic.width_minus_one.Assign(63);
    tic.height_minus_1.Assign(63);

    SECTION("A GPU-written native array is reused without readback") {
        VideoCommon::ImageInfo native{tic};
        native.native_tiling = true;
        const auto id = Access::Insert(*f.cache, native, tic.Address(), 0x10000);
        Access::WriteGpu(*f.cache, id, {});

        tic.load_store_hint.Assign(1);
        CHECK(Access::ImageForView(*f.cache, tic) == id);
        CHECK(f.runtime.downloads == 0);
    }

    SECTION("Guest bytes are uploaded in Maxwell order") {
        f.runtime.allow_cpu_uploads = true;
        tic.load_store_hint.Assign(1);
        const auto id = Access::ImageForView(*f.cache, tic);
        REQUIRE(id);
        CHECK(Access::Info(*f.cache, id).maxwell_gob_layout);
        CHECK_FALSE(Access::Info(*f.cache, id).native_tiling);
    }
}

TEST_CASE("A hinted Xenoblade colour cube array prefers the authoritative GPU image",
          "[video_core][texture_cache][gob_layout]") {
    using namespace Tegra::Texture;
    Fixture f;
    const u64 program_id = Settings::GetCurrentProgramID();
    SCOPE_EXIT { Settings::SetCurrentProgramID(program_id); };
    Settings::SetCurrentProgramID(0x0400E95004038001ULL);

    TICEntry tic{};
    tic.address_low = 0x100000;
    tic.format.Assign(TextureFormat::A8B8G8R8);
    tic.r_type.Assign(ComponentType::UNORM);
    tic.g_type.Assign(ComponentType::UNORM);
    tic.b_type.Assign(ComponentType::UNORM);
    tic.a_type.Assign(ComponentType::UNORM);
    tic.texture_type.Assign(TextureType::TextureCubeArray);
    tic.header_version.Assign(TICHeaderVersion::BlockLinear);
    tic.width_minus_one.Assign(63);
    tic.height_minus_1.Assign(63);

    SECTION("A GPU-written native array is reused without readback") {
        VideoCommon::ImageInfo native{tic};
        native.native_tiling = true;
        const auto id = Access::Insert(*f.cache, native, tic.Address(), 0x10000);
        Access::WriteGpu(*f.cache, id, {});

        tic.load_store_hint.Assign(1);
        CHECK(Access::ImageForView(*f.cache, tic) == id);
        CHECK(f.runtime.downloads == 0);
    }

    SECTION("Guest bytes are uploaded in Maxwell order") {
        f.runtime.allow_cpu_uploads = true;
        tic.load_store_hint.Assign(1);
        const auto id = Access::ImageForView(*f.cache, tic);
        REQUIRE(id);
        CHECK(Access::Info(*f.cache, id).maxwell_gob_layout);
        CHECK_FALSE(Access::Info(*f.cache, id).native_tiling);
    }
}

TEST_CASE("Zelda NS2E retires native layout override after guest CPU writes",
          "[video_core][texture_cache][gob_layout]") {
    using namespace Tegra::Texture;
    Fixture f;
    const u64 program_id = Settings::GetCurrentProgramID();
    SCOPE_EXIT { Settings::SetCurrentProgramID(program_id); };
    Settings::SetCurrentProgramID(VideoCommon::TotkNs2eProgramId);

    TICEntry tic{};
    tic.address_low = 0x100000;
    tic.format.Assign(TextureFormat::A8B8G8R8);
    tic.r_type.Assign(ComponentType::UNORM);
    tic.g_type.Assign(ComponentType::UNORM);
    tic.b_type.Assign(ComponentType::UNORM);
    tic.a_type.Assign(ComponentType::UNORM);
    tic.texture_type.Assign(TextureType::Texture2D);
    tic.header_version.Assign(TICHeaderVersion::BlockLinear);
    tic.width_minus_one.Assign(63);
    tic.height_minus_1.Assign(63);

    VideoCommon::ImageInfo native{tic};
    native.native_tiling = true;
    const size_t guest_size = VideoCommon::CalculateGuestSizeInBytes(native);
    const DAddr cpu_addr = *f.memory->GpuToCpuAddress(tic.Address());
    const auto id = Access::Insert(*f.cache, native, tic.Address(), cpu_addr);
    Access::WriteGpu(*f.cache, id, {});

    tic.load_store_hint.Assign(1);
    REQUIRE_FALSE(f.cache->UsesMaxwellGobLayoutAt(tic.Address(), guest_size));
    REQUIRE(Access::ImageForView(*f.cache, tic) == id);

    SECTION("Guest replacement clears native override while old image is still cached") {
        f.runtime.allow_cpu_uploads = true;
        f.cache->WriteMemory(cpu_addr, guest_size);

        CHECK(f.cache->UsesMaxwellGobLayoutAt(tic.Address(), guest_size));
        const auto hinted_id = Access::ImageForView(*f.cache, tic);
        REQUIRE(hinted_id);
        CHECK(hinted_id != id);
        CHECK(Access::Info(*f.cache, hinted_id).maxwell_gob_layout);
        CHECK_FALSE(Access::Info(*f.cache, hinted_id).native_tiling);
    }

    SECTION("Guest replacement clears native override for views, DMA, and deletion") {
        f.runtime.allow_cpu_uploads = true;
        f.cache->WriteMemory(cpu_addr, guest_size);

        CHECK(f.cache->UsesMaxwellGobLayoutAt(tic.Address(), guest_size));
        Access::Delete(*f.cache, id);
        CHECK(f.cache->UsesMaxwellGobLayoutAt(tic.Address(), guest_size));

        const auto hinted_id = Access::ImageForView(*f.cache, tic);
        REQUIRE(hinted_id);
        CHECK(Access::Info(*f.cache, hinted_id).maxwell_gob_layout);
        CHECK_FALSE(Access::Info(*f.cache, hinted_id).native_tiling);
    }

    SECTION("Flushed GPU-written target keeps native order across deletion until overwritten") {
        f.runtime.allow_cpu_uploads = true;
        Access::Image(*f.cache, id).flags &= ~VideoCommon::ImageFlagBits::GpuModified;
        CHECK_FALSE(f.cache->UsesMaxwellGobLayoutAt(tic.Address(), guest_size));

        Access::Delete(*f.cache, id);
        CHECK_FALSE(f.cache->UsesMaxwellGobLayoutAt(tic.Address(), guest_size));

        const auto native_again = Access::ImageForView(*f.cache, tic);
        REQUIRE(native_again);
        CHECK_FALSE(Access::Info(*f.cache, native_again).maxwell_gob_layout);
        CHECK(Access::Info(*f.cache, native_again).native_tiling);

        f.cache->WriteMemory(cpu_addr, guest_size);
        CHECK(f.cache->UsesMaxwellGobLayoutAt(tic.Address(), guest_size));

        // Software DMA writing native bytes restores native provenance after WriteMemory.
        f.cache->MarkNativeOrderAt(tic.Address(), guest_size);
        CHECK_FALSE(f.cache->UsesMaxwellGobLayoutAt(tic.Address(), guest_size));
    }

    SECTION("Software blit marking native order overrides a previously hinted Maxwell-GOB view") {
        f.runtime.allow_cpu_uploads = true;
        Settings::SetCurrentProgramID(VideoCommon::Mp4Ns2eProgramId);
        // Replace with guest bytes so a hinted lookup builds a Maxwell-GOB image first.
        f.cache->WriteMemory(cpu_addr, guest_size);
        const auto gob_id = Access::ImageForView(*f.cache, tic);
        REQUIRE(gob_id);
        REQUIRE(Access::Info(*f.cache, gob_id).maxwell_gob_layout);

        // Software 2D blit overwrites guest memory with native-tiled bytes and marks native order.
        f.cache->WriteMemory(cpu_addr, guest_size);
        f.cache->MarkNativeOrderAt(tic.Address(), guest_size);
        CHECK_FALSE(f.cache->UsesMaxwellGobLayoutAt(tic.Address(), guest_size));

        const auto native_after_blit = Access::ImageForView(*f.cache, tic);
        REQUIRE(native_after_blit);
        CHECK(native_after_blit != gob_id);
        CHECK_FALSE(Access::Info(*f.cache, native_after_blit).maxwell_gob_layout);
        CHECK(Access::Info(*f.cache, native_after_blit).native_tiling);
    }

    SECTION("Sub-page native writes keep provenance without classifying neighboring bytes") {
        f.runtime.allow_cpu_uploads = true;
        Settings::SetCurrentProgramID(VideoCommon::Mp4Ns2eProgramId);
        Access::Delete(*f.cache, id);
        f.cache->WriteMemory(cpu_addr, guest_size);

        TICEntry small_tic{};
        small_tic.address_low = 0x100000;
        small_tic.format.Assign(TextureFormat::A8B8G8R8);
        small_tic.r_type.Assign(ComponentType::UNORM);
        small_tic.g_type.Assign(ComponentType::UNORM);
        small_tic.b_type.Assign(ComponentType::UNORM);
        small_tic.a_type.Assign(ComponentType::UNORM);
        small_tic.texture_type.Assign(TextureType::Texture2D);
        small_tic.header_version.Assign(TICHeaderVersion::BlockLinear);
        small_tic.load_store_hint.Assign(1);
        small_tic.width_minus_one.Assign(63);
        small_tic.height_minus_1.Assign(7);
        const size_t small_size = VideoCommon::CalculateGuestSizeInBytes(VideoCommon::ImageInfo{small_tic});
        REQUIRE(small_size == 2048);

        // Mark only the first 2048 bytes of the 4 KiB page native.
        f.cache->MarkNativeOrderAt(0x100000, small_size);
        CHECK_FALSE(f.cache->UsesMaxwellGobLayoutAt(0x100000, small_size));
        CHECK(f.cache->UsesMaxwellGobLayoutAt(0x100800, small_size));

        const auto native_small = Access::ImageForView(*f.cache, small_tic);
        REQUIRE(native_small);
        CHECK_FALSE(Access::Info(*f.cache, native_small).maxwell_gob_layout);
        CHECK(Access::Info(*f.cache, native_small).native_tiling);

        // An unrelated hinted texture in the second half of the same 4 KiB page stays Maxwell.
        TICEntry neighbor_tic = small_tic;
        neighbor_tic.address_low = 0x100800;
        const auto maxwell_neighbor = Access::ImageForView(*f.cache, neighbor_tic);
        REQUIRE(maxwell_neighbor);
        CHECK(Access::Info(*f.cache, maxwell_neighbor).maxwell_gob_layout);
        CHECK_FALSE(Access::Info(*f.cache, maxwell_neighbor).native_tiling);

        // Overwriting the first half clears only that sub-page range.
        f.cache->WriteMemory(cpu_addr, small_size);
        CHECK(f.cache->UsesMaxwellGobLayoutAt(0x100000, small_size));
    }

    SECTION("Partial CPU write to a sparse-tiles target keeps native order until fully replaced") {
        Access::Image(*f.cache, id).flags |= VideoCommon::ImageFlagBits::SparseTiles;
        f.cache->WriteMemory(cpu_addr, 64);

        CHECK_FALSE(f.cache->UsesMaxwellGobLayoutAt(tic.Address(), guest_size));
        CHECK(Access::Image(*f.cache, id).gpu_written);

        f.cache->WriteMemory(cpu_addr, guest_size);
        CHECK(f.cache->UsesMaxwellGobLayoutAt(tic.Address(), guest_size));
        CHECK_FALSE(Access::Image(*f.cache, id).gpu_written);
    }
}

TEST_CASE("Xenoblade hints the rest of its colour formats in the Maxwell GOB order",
          "[video_core][texture_cache][gob_layout]") {
    using namespace VideoCommon;
    using Format = VideoCore::Surface::PixelFormat;

    // DE's skin, terrain and shading-ramp textures are A8B8G8R8. The R8 and BCn upload rule
    // misses them, so the cache takes the Maxwell order for any other 2D colour format.
    CHECK(IsXenobladeColourGobFormat(Format::A8B8G8R8_UNORM));
    CHECK(IsXenobladeColourGobFormat(Format::A2B10G10R10_UNORM));
    CHECK(IsXenobladeColourGobFormat(Format::B8G8R8A8_UNORM));
    CHECK_FALSE(IsXenobladeColourGobFormat(Format::R8_UNORM));
    CHECK_FALSE(IsXenobladeColourGobFormat(Format::BC7_UNORM));
    CHECK_FALSE(IsXenobladeColourGobFormat(Format::BC1_RGBA_UNORM));
    CHECK_FALSE(IsXenobladeColourGobFormat(Format::D32_FLOAT));
    CHECK_FALSE(IsXenobladeColourGobFormat(Format::S8_UINT));

    CHECK(IsXenobladeSwitch2Title(0x0400FF500E34A001ULL));
    CHECK(IsXenobladeSwitch2Title(0x0400E95004038001ULL));
    CHECK(IsXenobladeSwitch2Title(0x0400453019AA8001ULL));
    CHECK(IsXenobladeSwitch2Title(0x040074F013262001ULL));
    CHECK_FALSE(IsXenobladeSwitch2Title(0x0400C3F00006E000ULL));

    // A render target the GPU drew stays native only for the whole range the descriptor asks for,
    // so a partly covered range still takes the Maxwell order and a smaller target cannot force
    // an uploaded atlas native.
    CHECK(CoversGuestRange(0x1000, 0x2000, 0x1000, 0x1000));
    CHECK(CoversGuestRange(0x1000, 0x2000, 0x1800, 0x800));
    CHECK_FALSE(CoversGuestRange(0x1000, 0x2000, 0x1800, 0x900));
    CHECK_FALSE(CoversGuestRange(0x1100, 0x2000, 0x1000, 0x100));
}

TEST_CASE("Skyrim's textures are read in the order its headers ask for",
          "[video_core][texture_cache][gob_layout]") {
    using namespace Tegra::Texture;
    const u64 saved_program_id = Settings::GetCurrentProgramID();
    const bool saved_ampere = Tegra::g_nx2_ampere;
    SCOPE_EXIT {
        Settings::SetCurrentProgramID(saved_program_id);
        Tegra::g_nx2_ampere = saved_ampere;
    };
    Tegra::g_nx2_ampere = true;
    constexpr u64 program_id = 0x04008C6024BB4000ULL;
    Settings::SetCurrentProgramID(program_id);

    Fixture f;
    f.runtime.allow_cpu_uploads = true;
    Tegra::Control::ChannelState channel{1};
    channel.memory_manager = f.memory.get();
    channel.Init(f.system, program_id);

    // The 32x32x32 R8 texture Skyrim samples, as its log prints the header, at another address.
    constexpr GPUVAddr gpu_addr = 0x200000;
    constexpr DAddr cpu_addr = 0x10000;
    constexpr u32 size = 32;
    TICEntry tic{};
    tic.raw = {0x34f1d0007012491dULL, 0x0007010001600081ULL, 0x801f001fe900001fULL,
               0x0000000003000000ULL};
    tic.address_low = static_cast<u32>(gpu_addr);
    tic.address_high.Assign(0);
    REQUIRE(tic.load_store_hint == 1);
    REQUIRE(tic.block_depth == 4);

    std::vector<u8> texels(size_t{size} * size * size);
    for (size_t i = 0; i < texels.size(); ++i) {
        texels[i] = static_cast<u8>(i * 7 + (i >> 8));
    }
    const size_t guest_size = CalculateGuestSizeInBytes(VideoCommon::ImageInfo{tic});
    f.memory->Map(gpu_addr, cpu_addr, 0x20000, Tegra::PTEKind::PITCH, true);
    SwizzleTexture(std::span<u8>{f.bytes, guest_size}, texels, 1, size, size, size, 0, 4, 1, false);

    std::vector<u8> sampled(texels.size());
    f.runtime.inspect_upload = [&](std::span<const u8> data, auto copies) {
        for (const auto& copy : copies) {
            for (u32 z = 0; z < copy.image_extent.depth; ++z) {
                for (u32 y = 0; y < copy.image_extent.height; ++y) {
                    const auto row = data.subspan(copy.buffer_offset +
                                                      (size_t{z} * copy.buffer_image_height + y) *
                                                          copy.buffer_row_length,
                                                  copy.image_extent.width);
                    const size_t texel =
                        ((size_t{z} + copy.image_offset.z) * size + copy.image_offset.y + y) *
                            size +
                        copy.image_offset.x;
                    std::ranges::copy(row, sampled.begin() + texel);
                }
            }
        }
    };
    REQUIRE(Access::ImageForView(*f.cache, tic));
    REQUIRE(f.runtime.uploaded.size() == 1);
    CHECK(std::ranges::equal(sampled, texels));
}

TEST_CASE("Animal Crossing's Switch 2 Edition reads its files' textures in the Switch 1 order",
          "[video_core][texture_cache][gob_layout]") {
    using namespace Tegra::Texture;
    const u64 saved_program_id = Settings::GetCurrentProgramID();
    const bool saved_ampere = Tegra::g_nx2_ampere;
    SCOPE_EXIT {
        Settings::SetCurrentProgramID(saved_program_id);
        Tegra::g_nx2_ampere = saved_ampere;
    };
    Tegra::g_nx2_ampere = true;
    constexpr u64 program_id = 0x04006F8002326000ULL;
    Settings::SetCurrentProgramID(program_id);

    Fixture f;
    f.runtime.allow_cpu_uploads = true;
    Tegra::Control::ChannelState channel{1};
    channel.memory_manager = f.memory.get();
    channel.Init(f.system, program_id);

    const auto [format, block_bytes] =
        GENERATE(std::pair{TextureFormat::DXT1, 8U}, std::pair{TextureFormat::DXN1, 8U},
                 std::pair{TextureFormat::DXN2, 16U}, std::pair{TextureFormat::BC7U, 16U});
    CAPTURE(format);
    constexpr GPUVAddr gpu_addr = 0x200000;
    constexpr DAddr cpu_addr = 0x10000;
    constexpr u32 size = 128;
    constexpr u32 blocks = size / 4;
    constexpr u32 block_height = 2;
    TICEntry tic{};
    tic.address_low = static_cast<u32>(gpu_addr);
    tic.format.Assign(format);
    tic.r_type.Assign(ComponentType::UNORM);
    tic.g_type.Assign(ComponentType::UNORM);
    tic.b_type.Assign(ComponentType::UNORM);
    tic.a_type.Assign(ComponentType::UNORM);
    tic.texture_type.Assign(TextureType::Texture2D);
    tic.header_version.Assign(TICHeaderVersion::BlockLinear);
    tic.block_height.Assign(block_height);
    tic.load_store_hint.Assign(1);
    tic.width_minus_one.Assign(size - 1);
    tic.height_minus_1.Assign(size - 1);

    std::vector<u8> texels(size_t{blocks} * blocks * block_bytes);
    for (size_t i = 0; i < texels.size(); ++i) {
        texels[i] = static_cast<u8>(i * 7 + (i >> 8));
    }
    const size_t guest_size = CalculateGuestSizeInBytes(VideoCommon::ImageInfo{tic});
    f.memory->Map(gpu_addr, cpu_addr, 0x10000, Tegra::PTEKind::PITCH, true);
    SwizzleTexture(std::span<u8>{f.bytes, guest_size}, texels, block_bytes, blocks, blocks, 1,
                   block_height, 0, 1, false);

    std::vector<u8> sampled(texels.size());
    f.runtime.inspect_upload = [&](std::span<const u8> data, auto copies) {
        for (const auto& copy : copies) {
            const size_t row_bytes = size_t{copy.image_extent.width} / 4 * block_bytes;
            for (u32 y = 0; y < copy.image_extent.height / 4; ++y) {
                const auto row = data.subspan(
                    copy.buffer_offset + size_t{y} * copy.buffer_row_length / 4 * block_bytes,
                    row_bytes);
                const size_t block =
                    size_t{copy.image_offset.y / 4 + y} * blocks + copy.image_offset.x / 4;
                std::ranges::copy(row, sampled.begin() + block * block_bytes);
            }
        }
    };
    REQUIRE(Access::ImageForView(*f.cache, tic));
    REQUIRE(f.runtime.uploaded.size() == 1);
    CHECK(std::ranges::equal(sampled, texels));
}

TEST_CASE("A game on no GOB order list whose headers ask for the Switch 1 order is logged once",
          "[video_core][texture_cache][gob_layout]") {
    using namespace Tegra::Texture;
    const u64 saved_program_id = Settings::GetCurrentProgramID();
    const bool saved_ampere = Tegra::g_nx2_ampere;
    Tests::InitializeTestLog();
    Common::Log::SetGlobalFilter(Common::Log::Filter{Common::Log::Level::Warning});
    Common::Log::SetRingCapacity(0);
    Common::Log::SetRingCapacity(256);
    SCOPE_EXIT {
        Common::Log::SetRingCapacity(0);
        Common::Log::Filter filter;
        filter.ParseFilterString(Settings::values.log_filter.GetValue());
        Common::Log::SetGlobalFilter(filter);
        Settings::SetCurrentProgramID(saved_program_id);
        Tegra::g_nx2_ampere = saved_ampere;
    };
    Tegra::g_nx2_ampere = true;

    Fixture f;
    f.runtime.allow_cpu_uploads = true;
    f.memory->Map(0x200000, 0x10000, 0x40000, Tegra::PTEKind::PITCH, true);
    constexpr u64 unlisted = 0x0400C3F00006E000ULL;
    constexpr u64 applet = 0x0100000000001000ULL;
    constexpr std::array<u64, 4> programs{unlisted, VideoCommon::TotkNs2eProgramId,
                                          0x04006F8002326000ULL, applet};
    std::deque<Tegra::Control::ChannelState> channels;
    for (const u64 program_id : programs) {
        auto& channel = channels.emplace_back(static_cast<s32>(channels.size()) + 1);
        channel.memory_manager = f.memory.get();
        channel.payload.emplace(f.system, *f.memory, channel);
        channel.program_id = program_id;
        f.cache->CreateChannel(channel);
    }
    SCOPE_EXIT {
        f.cache->BindToChannel(0);
        for (const auto& channel : channels) {
            f.cache->EraseChannel(channel.bind_id);
        }
    };
    const auto sample = [&](u64 program_id, u32 index, bool hint) {
        const auto program = std::ranges::find(programs, program_id) - programs.begin();
        f.cache->BindToChannel(channels[program].bind_id);
        TICEntry tic{};
        tic.address_low = 0x200000 + index * 0x1000;
        tic.format.Assign(TextureFormat::A8B8G8R8);
        tic.r_type.Assign(ComponentType::UNORM);
        tic.g_type.Assign(ComponentType::UNORM);
        tic.b_type.Assign(ComponentType::UNORM);
        tic.a_type.Assign(ComponentType::UNORM);
        tic.texture_type.Assign(TextureType::Texture2D);
        tic.header_version.Assign(TICHeaderVersion::BlockLinear);
        tic.load_store_hint.Assign(hint);
        tic.width_minus_one.Assign(15);
        tic.height_minus_1.Assign(7);
        REQUIRE(Access::ImageForView(*f.cache, tic));
    };
    const auto lines = [](std::string_view text) {
        return std::ranges::count_if(Common::Log::ReadRing(0), [&](const auto& line) {
            return line.text.find("is on no GOB order list") != std::string::npos &&
                   line.text.find(text) != std::string::npos;
        });
    };

    // An applet that draws over the game gets its own line and leaves the game's for the game.
    Settings::SetCurrentProgramID(unlisted);
    sample(applet, 0, true);
    CHECK(lines("0100000000001000") == 1);
    CHECK(lines("") == 1);

    sample(unlisted, 1, false);
    CHECK(lines("") == 1);
    sample(unlisted, 2, true);
    CHECK(lines("0400C3F00006E000") == 1);
    sample(unlisted, 3, true);
    CHECK(lines("") == 2);

    // Listed games: by texture, and as a whole.
    Settings::SetCurrentProgramID(VideoCommon::TotkNs2eProgramId);
    sample(VideoCommon::TotkNs2eProgramId, 4, true);
    Settings::SetCurrentProgramID(0x04006F8002326000ULL);
    sample(0x04006F8002326000ULL, 5, true);
    CHECK(lines("") == 2);
}

TEST_CASE("A Xenoblade Switch 2 render target reads back in the order its saves are read in",
          "[video_core][texture_cache][gob_layout]") {
    using namespace Tegra::Texture;
    const u64 saved_program_id = Settings::GetCurrentProgramID();
    const bool saved_ampere = Tegra::g_nx2_ampere;
    SCOPE_EXIT {
        Settings::SetCurrentProgramID(saved_program_id);
        Tegra::g_nx2_ampere = saved_ampere;
    };
    Tegra::g_nx2_ampere = true;
    // Xenoblade Chronicles 3, Animal Crossing, ARMS and, with the console's own order, Mario Kart
    // World.
    const u64 program_id = GENERATE(0x040074F013262001ULL, 0x04006F8002326000ULL,
                                    0x04009B500007C000ULL, 0x0400C3F00006E000ULL);
    const bool native = program_id == 0x0400C3F00006E000ULL;
    CAPTURE(program_id, native);
    Settings::SetCurrentProgramID(program_id);

    Fixture f;
    f.runtime.allow_cpu_uploads = true;
    f.runtime.immediate_downloads = true;
    f.runtime.separate_downloads = true;
    f.runtime.allow_finish = true;
    Tegra::Control::ChannelState channel{1};
    channel.memory_manager = f.memory.get();
    channel.Init(f.system, program_id);
    CHECK(f.memory->UsesNativeTiling());
    CHECK(f.memory->UsesNativeGobOrder() == native);

    // The save picture: 320x180 RGBA8, drawn by the GPU and read by the guest CPU.
    constexpr GPUVAddr gpu_addr = 0x200000;
    constexpr DAddr cpu_addr = 0x10000;
    constexpr u32 width = 320;
    constexpr u32 height = 180;
    constexpr u32 block_height = 3;
    f.memory->Map(gpu_addr, cpu_addr, 0x40000, Tegra::PTEKind::PITCH, true);
    TICEntry tic{};
    tic.address_low = static_cast<u32>(gpu_addr);
    tic.format.Assign(TextureFormat::A8B8G8R8);
    tic.r_type.Assign(ComponentType::UNORM);
    tic.g_type.Assign(ComponentType::UNORM);
    tic.b_type.Assign(ComponentType::UNORM);
    tic.a_type.Assign(ComponentType::UNORM);
    tic.texture_type.Assign(TextureType::Texture2D);
    tic.header_version.Assign(TICHeaderVersion::BlockLinear);
    tic.block_height.Assign(block_height);
    tic.load_store_hint.Assign(native ? 0 : 1);
    tic.width_minus_one.Assign(width - 1);
    tic.height_minus_1.Assign(height - 1);

    auto target_info = VideoCommon::ImageInfo{tic};
    target_info.maxwell_gob_layout = false;
    bool retry = false;
    const auto target = Access::FindOrInsert(*f.cache, target_info, gpu_addr, retry);
    REQUIRE(target);
    CHECK(Access::Info(*f.cache, target).native_tiling == native);
    std::vector<u8> drawn(size_t{width} * height * 4);
    for (size_t i = 0; i < drawn.size(); ++i) {
        drawn[i] = static_cast<u8>(i * 7 + (i >> 8));
    }
    Access::WriteGpu(*f.cache, target, drawn);

    // Sampling it before it is read back takes the same image.
    CHECK(Access::ImageForView(*f.cache, tic) == target);

    const size_t guest_size = Access::Image(*f.cache, target).guest_size_bytes;
    REQUIRE(guest_size == 245760);
    f.cache->DownloadMemory(cpu_addr, guest_size);
    std::vector<u8> expected(guest_size);
    SwizzleTexture(expected, drawn, 4, width, height, 1, block_height, 0, 1, native);
    CHECK(std::ranges::equal(std::span<const u8>{f.bytes, guest_size}, expected));

    // Loading the save: the guest writes the bytes back and samples them.
    f.cache->WriteMemory(cpu_addr, guest_size);
    const auto loaded = Access::ImageForView(*f.cache, tic);
    REQUIRE(loaded);
    CHECK(Access::Info(*f.cache, loaded).native_tiling == native);
    CHECK_FALSE(Access::Info(*f.cache, loaded).maxwell_gob_layout);
    std::vector<u8> sampled(drawn.size());
    f.runtime.inspect_upload = [&](std::span<const u8> data, auto copies) {
        for (const auto& copy : copies) {
            for (u32 y = 0; y < copy.image_extent.height; ++y) {
                const auto row = data.subspan(copy.buffer_offset + y * copy.buffer_row_length * 4,
                                              copy.image_extent.width * 4);
                const size_t texel = (copy.image_offset.y + y) * width + copy.image_offset.x;
                std::ranges::copy(row, sampled.begin() + texel * 4);
            }
        }
    };
    const auto uploads = f.runtime.uploaded.size();
    Access::PrepareRead(*f.cache, loaded);
    CHECK(f.runtime.uploaded.size() == uploads + 1);
    CHECK(std::ranges::equal(sampled, drawn));
}

TEST_CASE("Xenoblade Switch 2 preserves native-order provenance across DMA, blits, flushes, and CPU writes",
          "[video_core][texture_cache][gob_layout]") {
    using namespace Tegra::Texture;
    Fixture f;
    f.runtime.allow_cpu_uploads = true;
    const u64 saved_program_id = Settings::GetCurrentProgramID();
    SCOPE_EXIT { Settings::SetCurrentProgramID(saved_program_id); };
    Settings::SetCurrentProgramID(0x040074F013262001ULL);

    const auto make_colour_tic = [](GPUVAddr addr, u32 width, u32 height, u32 block_height = 0) {
        TICEntry tic{};
        tic.address_low = static_cast<u32>(addr);
        tic.address_high.Assign(static_cast<u32>(addr >> 32));
        tic.format.Assign(TextureFormat::A8B8G8R8);
        tic.r_type.Assign(ComponentType::UNORM);
        tic.g_type.Assign(ComponentType::UNORM);
        tic.b_type.Assign(ComponentType::UNORM);
        tic.a_type.Assign(ComponentType::UNORM);
        tic.texture_type.Assign(TextureType::Texture2D);
        tic.header_version.Assign(TICHeaderVersion::BlockLinear);
        tic.block_height.Assign(block_height);
        tic.load_store_hint.Assign(1);
        tic.width_minus_one.Assign(width - 1);
        tic.height_minus_1.Assign(height - 1);
        return tic;
    };

    SECTION("Software DMA upload to uncovered 320x180 colour texture round-trips cleanly") {
        constexpr GPUVAddr gpu_addr = 0x200000;
        constexpr u32 width = 320;
        constexpr u32 height = 180;
        constexpr u32 bpp = 4;
        constexpr u32 block_height = 3;
        f.memory->Map(gpu_addr, 0x10000, 0x40000, Tegra::PTEKind::PITCH, true);

        const TICEntry tic = make_colour_tic(gpu_addr, width, height, block_height);
        const size_t guest_size = VideoCommon::CalculateGuestSizeInBytes(VideoCommon::ImageInfo{tic});
        REQUIRE(guest_size == 245760);

        std::vector<u8> src_linear(size_t{width} * height * bpp);
        for (u32 y = 0; y < height; ++y) {
            for (u32 x = 0; x < width; ++x) {
                const size_t off = (size_t{y} * width + x) * bpp;
                const bool stripe = (x % 8) >= 4 && (x % 8) < 6;
                src_linear[off + 0] = stripe ? 230 : static_cast<u8>((x * 3) & 0xFF);
                src_linear[off + 1] = stripe ? 235 : static_cast<u8>((y * 5) & 0xFF);
                src_linear[off + 2] = stripe ? 240 : static_cast<u8>((x + y) & 0xFF);
                src_linear[off + 3] = 255;
            }
        }

        // Exact MaxwellDMA::CopyPitchToBlockLinear selection and write path on uncovered memory.
        const bool dst_native = f.memory->UsesNativeTiling() &&
                                !f.cache->UsesMaxwellGobLayoutAt(gpu_addr, guest_size);
        std::span<u8> guest_span{f.bytes, guest_size};
        SwizzleSubrect(guest_span, src_linear, bpp, width, height, 1, 0, 0, width, height,
                       block_height, 0, width * bpp, dst_native);
        if (dst_native) {
            f.cache->MarkNativeOrderAt(gpu_addr, guest_size);
        }

        const auto id = Access::ImageForView(*f.cache, tic);
        REQUIRE(id);
        CHECK(Access::Info(*f.cache, id).native_tiling == dst_native);
        CHECK(Access::Info(*f.cache, id).maxwell_gob_layout == !dst_native);

        std::vector<u8> out_linear(src_linear.size(), 0);
        UnswizzleTexture(out_linear, guest_span, bpp, width, height, 1, block_height, 0, 1,
                         Access::Info(*f.cache, id).native_tiling);
        CHECK(std::ranges::equal(out_linear, src_linear));
    }

    SECTION("Software 2D blit into a previously hinted Maxwell-GOB texture switches to native order") {
        constexpr GPUVAddr src_gpu = 0x100000;
        constexpr GPUVAddr dst_gpu = 0x108000;
        constexpr u32 width = 64;
        constexpr u32 height = 8;
        const TICEntry dst_tic = make_colour_tic(dst_gpu, width, height, 0);
        const size_t guest_size = VideoCommon::CalculateGuestSizeInBytes(VideoCommon::ImageInfo{dst_tic});
        REQUIRE(guest_size == 2048);

        // First lookup builds and caches a Maxwell-GOB view.
        const auto gob_id = Access::ImageForView(*f.cache, dst_tic);
        REQUIRE(gob_id);
        REQUIRE(Access::Info(*f.cache, gob_id).maxwell_gob_layout);
        Access::CacheLutView(*f.cache, gob_id, dst_tic);
        REQUIRE(Access::HasCachedView(*f.cache, dst_tic));

        // Populate pitch-linear source bytes and execute SoftwareBlitEngine::Blit to block-linear.
        std::vector<u8> src_linear(size_t{width} * height * 4);
        for (size_t i = 0; i < src_linear.size(); ++i) {
            src_linear[i] = static_cast<u8>((i * 17 + 9) & 0xFF);
        }
        std::memcpy(f.bytes, src_linear.data(), src_linear.size());

        Tegra::Engines::Fermi2D::Surface src{};
        src.format = Tegra::RenderTargetFormat::A8B8G8R8_UNORM;
        src.linear = Tegra::Engines::Fermi2D::MemoryLayout::Pitch;
        src.pitch = width * 4;
        src.width = width;
        src.height = height;
        src.depth = 1;
        src.addr_lower = static_cast<u32>(src_gpu);

        Tegra::Engines::Fermi2D::Surface dst{};
        dst.format = Tegra::RenderTargetFormat::A8B8G8R8_UNORM;
        dst.linear = Tegra::Engines::Fermi2D::MemoryLayout::BlockLinear;
        dst.width = width;
        dst.height = height;
        dst.depth = 1;
        dst.addr_lower = static_cast<u32>(dst_gpu);

        Tegra::Engines::Fermi2D::Config cfg{};
        cfg.operation = Tegra::Engines::Fermi2D::Operation::SrcCopy;
        cfg.src_x1 = width;
        cfg.src_y1 = height;
        cfg.dst_x1 = width;
        cfg.dst_y1 = height;

        Tegra::Engines::Blitter::SoftwareBlitEngine blitter{*f.memory};
        std::pair<GPUVAddr, size_t> written_native{};
        REQUIRE(blitter.Blit(src, dst, cfg, &written_native));
        REQUIRE(written_native.first == dst_gpu);
        REQUIRE(written_native.second == guest_size);

        const DAddr dst_cpu = *f.memory->GpuToCpuAddress(dst_gpu);
        f.cache->WriteMemory(dst_cpu, written_native.second);
        f.cache->MarkNativeOrderAt(written_native.first, written_native.second);

        CHECK_FALSE(Access::HasCachedView(*f.cache, dst_tic));
        CHECK_FALSE(f.cache->UsesMaxwellGobLayoutAt(dst_gpu, guest_size));

        const auto native_id = Access::ImageForView(*f.cache, dst_tic);
        REQUIRE(native_id);
        CHECK(native_id != gob_id);
        CHECK_FALSE(Access::Info(*f.cache, native_id).maxwell_gob_layout);
        CHECK(Access::Info(*f.cache, native_id).native_tiling);

        std::vector<u8> out_linear(src_linear.size(), 0);
        UnswizzleTexture(out_linear, std::span<const u8>{f.bytes + 0x8000, guest_size}, 4, width,
                         height, 1, 0, 0, 1, Access::Info(*f.cache, native_id).native_tiling);
        CHECK(std::ranges::equal(out_linear, src_linear));
    }

    SECTION("Flushed and deleted GPU-written native colour target keeps native order until guest CPU overwrite") {
        constexpr GPUVAddr gpu_addr = 0x100000;
        const TICEntry tic = make_colour_tic(gpu_addr, 64, 64, 0);
        VideoCommon::ImageInfo native_info{tic};
        native_info.maxwell_gob_layout = false;
        native_info.native_tiling = true;
        const size_t guest_size = VideoCommon::CalculateGuestSizeInBytes(native_info);
        const DAddr cpu_addr = *f.memory->GpuToCpuAddress(gpu_addr);
        const auto id = Access::Insert(*f.cache, native_info, gpu_addr, cpu_addr);
        Access::WriteGpu(*f.cache, id, {});

        // Flush clears GpuModified while guest memory still holds native-order bytes.
        Access::Image(*f.cache, id).flags &= ~VideoCommon::ImageFlagBits::GpuModified;
        CHECK_FALSE(f.cache->UsesMaxwellGobLayoutAt(gpu_addr, guest_size));
        const auto after_flush = Access::ImageForView(*f.cache, tic);
        REQUIRE(after_flush == id);
        CHECK_FALSE(Access::Info(*f.cache, after_flush).maxwell_gob_layout);
        CHECK(Access::Info(*f.cache, after_flush).native_tiling);

        // Collector deletion preserves native-order provenance in native_order_pages.
        Access::Delete(*f.cache, id);
        CHECK_FALSE(f.cache->UsesMaxwellGobLayoutAt(gpu_addr, guest_size));
        const auto after_delete = Access::ImageForView(*f.cache, tic);
        REQUIRE(after_delete);
        CHECK_FALSE(Access::Info(*f.cache, after_delete).maxwell_gob_layout);
        CHECK(Access::Info(*f.cache, after_delete).native_tiling);

        // Guest CPU write retires native-order provenance so Switch 1 Maxwell-GOB uploads work.
        f.cache->WriteMemory(cpu_addr, guest_size);
        const auto after_cpu_write = Access::ImageForView(*f.cache, tic);
        REQUIRE(after_cpu_write);
        CHECK(after_cpu_write != after_delete);
        CHECK(Access::Info(*f.cache, after_cpu_write).maxwell_gob_layout);
        CHECK_FALSE(Access::Info(*f.cache, after_cpu_write).native_tiling);
    }

    SECTION("Partial native-order coverage does not force a larger hinted Maxwell-GOB atlas native") {
        constexpr GPUVAddr atlas_gpu = 0x100000;
        const TICEntry atlas_tic = make_colour_tic(atlas_gpu, 64, 64, 0);
        const TICEntry small_tic = make_colour_tic(atlas_gpu, 64, 8, 0);
        const size_t atlas_size = VideoCommon::CalculateGuestSizeInBytes(VideoCommon::ImageInfo{atlas_tic});
        const size_t small_size = VideoCommon::CalculateGuestSizeInBytes(VideoCommon::ImageInfo{small_tic});
        REQUIRE(atlas_size == 16384);
        REQUIRE(small_size == 2048);

        const auto atlas_gob_id = Access::ImageForView(*f.cache, atlas_tic);
        REQUIRE(atlas_gob_id);
        REQUIRE(Access::Info(*f.cache, atlas_gob_id).maxwell_gob_layout);
        Access::CacheLutView(*f.cache, atlas_gob_id, atlas_tic);

        // Marking only the first 2 KiB native must keep the 16 KiB atlas in Maxwell-GOB order.
        f.cache->MarkNativeOrderAt(atlas_gpu, small_size);
        CHECK(Access::HasCachedView(*f.cache, atlas_tic));
        CHECK(f.cache->UsesMaxwellGobLayoutAt(atlas_gpu, atlas_size));
        CHECK_FALSE(f.cache->UsesMaxwellGobLayoutAt(atlas_gpu, small_size));

        const auto small_id = Access::ImageForView(*f.cache, small_tic);
        REQUIRE(small_id);
        CHECK_FALSE(Access::Info(*f.cache, small_id).maxwell_gob_layout);
        CHECK(Access::Info(*f.cache, small_id).native_tiling);

        const auto atlas_still_gob = Access::ImageForView(*f.cache, atlas_tic);
        REQUIRE(atlas_still_gob == atlas_gob_id);
        CHECK(Access::Info(*f.cache, atlas_still_gob).maxwell_gob_layout);
        CHECK_FALSE(Access::Info(*f.cache, atlas_still_gob).native_tiling);

        // Completing native coverage across the remaining 14 KiB invalidates and flips the atlas.
        f.cache->MarkNativeOrderAt(atlas_gpu + small_size, atlas_size - small_size);
        CHECK_FALSE(Access::HasCachedView(*f.cache, atlas_tic));
        CHECK_FALSE(f.cache->UsesMaxwellGobLayoutAt(atlas_gpu, atlas_size));
        const auto atlas_now_native = Access::ImageForView(*f.cache, atlas_tic);
        REQUIRE(atlas_now_native);
        CHECK(atlas_now_native != atlas_gob_id);
        CHECK_FALSE(Access::Info(*f.cache, atlas_now_native).maxwell_gob_layout);
        CHECK(Access::Info(*f.cache, atlas_now_native).native_tiling);
    }

    SECTION("Hinted R8 upload respects full-range native-order provenance and retires on CPU write") {
        constexpr GPUVAddr gpu_addr = 0x104000;
        TICEntry r8_tic{};
        r8_tic.address_low = static_cast<u32>(gpu_addr);
        r8_tic.format.Assign(TextureFormat::R8);
        r8_tic.r_type.Assign(ComponentType::UNORM);
        r8_tic.g_type.Assign(ComponentType::UNORM);
        r8_tic.b_type.Assign(ComponentType::UNORM);
        r8_tic.a_type.Assign(ComponentType::UNORM);
        r8_tic.texture_type.Assign(TextureType::Texture2D);
        r8_tic.header_version.Assign(TICHeaderVersion::BlockLinear);
        r8_tic.load_store_hint.Assign(1);
        r8_tic.width_minus_one.Assign(63);
        r8_tic.height_minus_1.Assign(63);
        const size_t guest_size = VideoCommon::CalculateGuestSizeInBytes(VideoCommon::ImageInfo{r8_tic});
        REQUIRE(guest_size == 4096);
        const DAddr cpu_addr = *f.memory->GpuToCpuAddress(gpu_addr);

        // Partial native mark leaves the 4 KiB R8 upload in Maxwell-GOB order.
        f.cache->MarkNativeOrderAt(gpu_addr, 2048);
        const auto partial_id = Access::ImageForView(*f.cache, r8_tic);
        REQUIRE(partial_id);
        CHECK(Access::Info(*f.cache, partial_id).maxwell_gob_layout);

        // Full native coverage switches the lookup to native order.
        f.cache->MarkNativeOrderAt(gpu_addr + 2048, 2048);
        const auto native_id = Access::ImageForView(*f.cache, r8_tic);
        REQUIRE(native_id);
        CHECK(native_id != partial_id);
        CHECK_FALSE(Access::Info(*f.cache, native_id).maxwell_gob_layout);
        CHECK(Access::Info(*f.cache, native_id).native_tiling);

        // Guest CPU write retires native order back to Maxwell-GOB.
        f.cache->WriteMemory(cpu_addr, guest_size);
        const auto retired_id = Access::ImageForView(*f.cache, r8_tic);
        REQUIRE(retired_id);
        CHECK(retired_id != native_id);
        CHECK(Access::Info(*f.cache, retired_id).maxwell_gob_layout);
        CHECK_FALSE(Access::Info(*f.cache, retired_id).native_tiling);
    }

    SECTION("Provenance retirement invalidates cached native views through the descriptor table") {
        constexpr GPUVAddr tex_gpu = 0x108000;
        constexpr GPUVAddr tic_table_gpu = 0x10C000;
        const TICEntry tic = make_colour_tic(tex_gpu, 64, 8, 0);
        const size_t guest_size = VideoCommon::CalculateGuestSizeInBytes(VideoCommon::ImageInfo{tic});
        REQUIRE(guest_size == 2048);
        const DAddr tex_cpu = *f.memory->GpuToCpuAddress(tex_gpu);

        std::memcpy(f.bytes + 0xC000, &tic, sizeof(tic));
        Access::ImageTable(*f.cache).Refresh(tic_table_gpu, 4);

        f.cache->MarkNativeOrderAt(tex_gpu, guest_size);
        std::array views{
            VideoCommon::ImageViewInOut{.index = 0, .id = VideoCommon::NULL_IMAGE_VIEW_ID}};
        f.cache->FillImageViews(views, false, false);
        REQUIRE(views[0].id != VideoCommon::NULL_IMAGE_VIEW_ID);
        const auto native_id = f.cache->GetImageView(views[0].id).image_id;
        REQUIRE(native_id);
        CHECK_FALSE(Access::Info(*f.cache, native_id).maxwell_gob_layout);
        CHECK(Access::Info(*f.cache, native_id).native_tiling);
        CHECK(Access::HasCachedView(*f.cache, tic));

        // Guest CPU replaces texture bytes without changing the TIC descriptor.
        f.cache->WriteMemory(tex_cpu, guest_size);
        CHECK_FALSE(Access::HasCachedView(*f.cache, tic));

        views[0].id = VideoCommon::NULL_IMAGE_VIEW_ID;
        f.cache->FillImageViews(views, false, false);
        REQUIRE(views[0].id != VideoCommon::NULL_IMAGE_VIEW_ID);
        const auto retired_id = f.cache->GetImageView(views[0].id).image_id;
        REQUIRE(retired_id);
        CHECK(retired_id != native_id);
        CHECK(Access::Info(*f.cache, retired_id).maxwell_gob_layout);
        CHECK_FALSE(Access::Info(*f.cache, retired_id).native_tiling);

        // Same retirement through the descriptor table for the xenoblade_gob (R8) branch.
        constexpr GPUVAddr r8_gpu = 0x109000;
        TICEntry r8_tic = make_colour_tic(r8_gpu, 64, 8, 0);
        r8_tic.format.Assign(TextureFormat::R8);
        const size_t r8_size = VideoCommon::CalculateGuestSizeInBytes(VideoCommon::ImageInfo{r8_tic});
        REQUIRE(r8_size == 512);
        const DAddr r8_cpu = *f.memory->GpuToCpuAddress(r8_gpu);

        std::memcpy(f.bytes + 0xC000 + sizeof(TICEntry), &r8_tic, sizeof(r8_tic));
        Access::ImageTable(*f.cache).Refresh(tic_table_gpu, 4);

        f.cache->MarkNativeOrderAt(r8_gpu, r8_size);
        std::array r8_views{
            VideoCommon::ImageViewInOut{.index = 1, .id = VideoCommon::NULL_IMAGE_VIEW_ID}};
        f.cache->FillImageViews(r8_views, false, false);
        REQUIRE(r8_views[0].id != VideoCommon::NULL_IMAGE_VIEW_ID);
        const auto r8_native_id = f.cache->GetImageView(r8_views[0].id).image_id;
        REQUIRE(r8_native_id);
        CHECK_FALSE(Access::Info(*f.cache, r8_native_id).maxwell_gob_layout);
        CHECK(Access::Info(*f.cache, r8_native_id).native_tiling);
        CHECK(Access::HasCachedView(*f.cache, r8_tic));

        f.cache->WriteMemory(r8_cpu, r8_size);
        CHECK_FALSE(Access::HasCachedView(*f.cache, r8_tic));

        r8_views[0].id = VideoCommon::NULL_IMAGE_VIEW_ID;
        f.cache->FillImageViews(r8_views, false, false);
        REQUIRE(r8_views[0].id != VideoCommon::NULL_IMAGE_VIEW_ID);
        const auto r8_retired_id = f.cache->GetImageView(r8_views[0].id).image_id;
        REQUIRE(r8_retired_id);
        CHECK(r8_retired_id != r8_native_id);
        CHECK(Access::Info(*f.cache, r8_retired_id).maxwell_gob_layout);
        CHECK_FALSE(Access::Info(*f.cache, r8_retired_id).native_tiling);
    }

    SECTION("Split-mapped textures require coverage of every mapped device piece") {
        // Map GPU 0x300000..0x308000 (32 KiB) across two non-contiguous 16 KiB device pieces
        // separated by an unrelated 16 KiB gap at device 0x14000..0x18000.
        constexpr GPUVAddr split_gpu = 0x300000;
        constexpr GPUVAddr piece1_gpu = 0x304000;
        constexpr GPUVAddr gap_gpu = 0x310000;
        constexpr GPUVAddr tic_table_gpu = 0x10C000;
        f.memory->Map(split_gpu, 0x10000, 0x4000, Tegra::PTEKind::PITCH, false);
        f.memory->Map(piece1_gpu, 0x18000, 0x4000, Tegra::PTEKind::PITCH, false);
        f.memory->Map(gap_gpu, 0x14000, 0x4000, Tegra::PTEKind::PITCH, false);

        const TICEntry split_tic = make_colour_tic(split_gpu, 64, 128, 0);
        const size_t guest_size =
            VideoCommon::CalculateGuestSizeInBytes(VideoCommon::ImageInfo{split_tic});
        REQUIRE(guest_size == 0x8000);

        // Mark piece 0 (0x10000..0x14000) and the unrelated gap (0x14000..0x18000) native,
        // leaving piece 1 (0x18000..0x1C000) unmarked.
        f.cache->MarkNativeOrderAt(split_gpu, 0x4000);
        f.cache->MarkNativeOrderAt(gap_gpu, 0x4000);

        // Flat [0x10000, 0x18000) is marked, but piece 1 is not: the split texture stays Maxwell.
        std::memcpy(f.bytes + 0xC000, &split_tic, sizeof(split_tic));
        Access::ImageTable(*f.cache).Refresh(tic_table_gpu, 4);
        std::array views{
            VideoCommon::ImageViewInOut{.index = 0, .id = VideoCommon::NULL_IMAGE_VIEW_ID}};
        f.cache->FillImageViews(views, false, false);
        REQUIRE(views[0].id != VideoCommon::NULL_IMAGE_VIEW_ID);
        const auto split_gob_id = f.cache->GetImageView(views[0].id).image_id;
        REQUIRE(split_gob_id);
        CHECK(Access::Info(*f.cache, split_gob_id).maxwell_gob_layout);
        CHECK_FALSE(Access::Info(*f.cache, split_gob_id).native_tiling);
        CHECK(f.cache->UsesMaxwellGobLayoutAt(split_gpu, guest_size));

        // Re-marking only piece 0 must not falsely invalidate the split Maxwell-GOB view.
        f.cache->MarkNativeOrderAt(split_gpu, 0x4000);
        CHECK(Access::HasCachedView(*f.cache, split_tic));

        // Clear the unrelated gap and mark piece 1 native: now both actual pieces are native while
        // the gap between them is unmarked.
        f.cache->WriteMemory(0x14000, 0x4000);
        f.cache->MarkNativeOrderAt(piece1_gpu, 0x4000);
        CHECK_FALSE(Access::HasCachedView(*f.cache, split_tic));
        CHECK_FALSE(f.cache->UsesMaxwellGobLayoutAt(split_gpu, guest_size));

        views[0].id = VideoCommon::NULL_IMAGE_VIEW_ID;
        f.cache->FillImageViews(views, false, false);
        REQUIRE(views[0].id != VideoCommon::NULL_IMAGE_VIEW_ID);
        const auto split_native_id = f.cache->GetImageView(views[0].id).image_id;
        REQUIRE(split_native_id);
        CHECK(split_native_id != split_gob_id);
        CHECK_FALSE(Access::Info(*f.cache, split_native_id).maxwell_gob_layout);
        CHECK(Access::Info(*f.cache, split_native_id).native_tiling);
    }

    SECTION("Flushed live native R8 render target stays native for hinted lookups") {
        constexpr GPUVAddr r8_gpu = 0x105000;
        TICEntry r8_tic = make_colour_tic(r8_gpu, 64, 64, 0);
        r8_tic.format.Assign(TextureFormat::R8);
        const VideoCommon::ImageInfo r8_info{r8_tic};
        const size_t guest_size = VideoCommon::CalculateGuestSizeInBytes(r8_info);
        REQUIRE(guest_size == 4096);
        const DAddr r8_cpu = *f.memory->GpuToCpuAddress(r8_gpu);

        VideoCommon::ImageInfo native_r8_info = r8_info;
        native_r8_info.maxwell_gob_layout = false;
        native_r8_info.native_tiling = true;
        const auto rt_id = Access::Insert(*f.cache, native_r8_info, r8_gpu, r8_cpu);
        REQUIRE(rt_id);
        Access::Image(*f.cache, rt_id).gpu_written = true;
        Access::Image(*f.cache, rt_id).flags &=
            ~(VideoCommon::ImageFlagBits::CpuModified | VideoCommon::ImageFlagBits::GpuModified);

        const auto live_id = Access::ImageForView(*f.cache, r8_tic);
        REQUIRE(live_id);
        CHECK_FALSE(Access::Info(*f.cache, live_id).maxwell_gob_layout);
        CHECK(Access::Info(*f.cache, live_id).native_tiling);

        // Guest CPU write retires the flushed live R8 target back to Maxwell-GOB.
        f.cache->WriteMemory(r8_cpu, guest_size);
        const auto retired_id = Access::ImageForView(*f.cache, r8_tic);
        REQUIRE(retired_id);
        CHECK(Access::Info(*f.cache, retired_id).maxwell_gob_layout);
        CHECK_FALSE(Access::Info(*f.cache, retired_id).native_tiling);
    }

    SECTION("Evicting a flushed native array with CPU-replaced layers preserves retirement") {
        constexpr GPUVAddr array_gpu = 0x100000;
        TICEntry layer0_tic = make_colour_tic(array_gpu, 64, 64, 0);
        const size_t layer_size =
            VideoCommon::CalculateGuestSizeInBytes(VideoCommon::ImageInfo{layer0_tic});
        REQUIRE(layer_size == 16384);
        TICEntry layer1_tic = make_colour_tic(array_gpu + layer_size, 64, 64, 0);

        VideoCommon::ImageInfo array_info{layer0_tic};
        array_info.type = VideoCommon::ImageType::e2D;
        array_info.resources.layers = 2;
        array_info.layer_stride = static_cast<u32>(layer_size);
        array_info.maxwell_gob_layout = false;
        array_info.native_tiling = true;

        const DAddr array_cpu = *f.memory->GpuToCpuAddress(array_gpu);
        const auto array_id = Access::Insert(*f.cache, array_info, array_gpu, array_cpu);
        REQUIRE(array_id);
        auto& array_img = Access::Image(*f.cache, array_id);
        array_img.gpu_written = true;
        array_img.flags &=
            ~(VideoCommon::ImageFlagBits::CpuModified | VideoCommon::ImageFlagBits::GpuModified);

        // Simulate guest CPU replacing layer 1 while layer 0 stays GPU-written native.
        array_img.flags |= VideoCommon::ImageFlagBits::CpuModified;
        array_img.dirty_layers.assign(1, u64{1} << 1);

        // While live, layer 0 stays native and CPU-replaced layer 1 takes Maxwell-GOB.
        const auto live_l0 = Access::ImageForView(*f.cache, layer0_tic);
        const auto live_l1 = Access::ImageForView(*f.cache, layer1_tic);
        REQUIRE(live_l0);
        REQUIRE(live_l1);
        CHECK_FALSE(Access::Info(*f.cache, live_l0).maxwell_gob_layout);
        CHECK(Access::Info(*f.cache, live_l0).native_tiling);
        CHECK(Access::Info(*f.cache, live_l1).maxwell_gob_layout);
        CHECK_FALSE(Access::Info(*f.cache, live_l1).native_tiling);

        // Evicting the array must preserve native provenance on layer 0 without restoring it over
        // CPU-replaced layer 1.
        Access::Delete(*f.cache, array_id);
        const auto post_l0 = Access::ImageForView(*f.cache, layer0_tic);
        const auto post_l1 = Access::ImageForView(*f.cache, layer1_tic);
        REQUIRE(post_l0);
        REQUIRE(post_l1);
        CHECK_FALSE(Access::Info(*f.cache, post_l0).maxwell_gob_layout);
        CHECK(Access::Info(*f.cache, post_l0).native_tiling);
        CHECK(Access::Info(*f.cache, post_l1).maxwell_gob_layout);
        CHECK_FALSE(Access::Info(*f.cache, post_l1).native_tiling);

        // Same exclusion for pending dirty_ranges on eviction.
        constexpr GPUVAddr range_gpu = 0x108000;
        TICEntry half0_tic = make_colour_tic(range_gpu, 64, 32, 0);
        const size_t half_size =
            VideoCommon::CalculateGuestSizeInBytes(VideoCommon::ImageInfo{half0_tic});
        REQUIRE(half_size == 8192);
        TICEntry half1_tic = make_colour_tic(range_gpu + half_size, 64, 32, 0);

        VideoCommon::ImageInfo range_info = VideoCommon::ImageInfo{make_colour_tic(range_gpu, 64, 64, 0)};
        range_info.maxwell_gob_layout = false;
        range_info.native_tiling = true;
        const DAddr range_cpu = *f.memory->GpuToCpuAddress(range_gpu);
        const auto range_id = Access::Insert(*f.cache, range_info, range_gpu, range_cpu);
        REQUIRE(range_id);
        auto& range_img = Access::Image(*f.cache, range_id);
        range_img.gpu_written = true;
        range_img.flags &=
            ~(VideoCommon::ImageFlagBits::CpuModified | VideoCommon::ImageFlagBits::GpuModified);
        range_img.flags |= VideoCommon::ImageFlagBits::CpuModified;
        range_img.dirty_ranges.emplace_back(half_size, half_size);

        Access::Delete(*f.cache, range_id);
        const auto post_h0 = Access::ImageForView(*f.cache, half0_tic);
        const auto post_h1 = Access::ImageForView(*f.cache, half1_tic);
        REQUIRE(post_h0);
        REQUIRE(post_h1);
        CHECK_FALSE(Access::Info(*f.cache, post_h0).maxwell_gob_layout);
        CHECK(Access::Info(*f.cache, post_h0).native_tiling);
        CHECK(Access::Info(*f.cache, post_h1).maxwell_gob_layout);
        CHECK_FALSE(Access::Info(*f.cache, post_h1).native_tiling);
    }

    SECTION("CPU-replaced layer stays Maxwell-GOB across RefreshContents/UploadWrittenLayers and eviction") {
        // Production path for #4982118523: flushed native array eligible for layer uploads
        // (StreamedLayers -> UploadsByLayer -> MarkLayersWritten -> UploadWrittenLayers).
        f.runtime.allow_cpu_uploads = true;
        constexpr GPUVAddr array_gpu = 0x100000;
        TICEntry layer0_tic = make_colour_tic(array_gpu, 64, 64, 0);
        const VideoCommon::ImageInfo layer0_info{layer0_tic};
        const size_t layer_size = VideoCommon::CalculateGuestSizeInBytes(layer0_info);
        REQUIRE(layer_size == 16384);
        TICEntry layer1_tic = make_colour_tic(array_gpu + layer_size, 64, 64, 0);
        const DAddr array_cpu = *f.memory->GpuToCpuAddress(array_gpu);
        const DAddr layer1_cpu = *f.memory->GpuToCpuAddress(array_gpu + layer_size);

        VideoCommon::ImageInfo array_info = layer0_info;
        array_info.type = VideoCommon::ImageType::e2D;
        array_info.resources.layers = 2;
        array_info.layer_stride = static_cast<u32>(layer_size);
        array_info.maxwell_gob_layout = false;
        array_info.native_tiling = true;

        const auto array_id = Access::Insert(*f.cache, array_info, array_gpu, array_cpu);
        REQUIRE(array_id);
        auto& array_img = Access::Image(*f.cache, array_id);
        array_img.flags |= VideoCommon::ImageFlagBits::StreamedLayers;
        array_img.gpu_written = true;
        array_img.flags &=
            ~(VideoCommon::ImageFlagBits::CpuModified | VideoCommon::ImageFlagBits::GpuModified);

        // Write known Maxwell-GOB bytes into layer 1 guest memory and notify via WriteMemory.
        std::vector<u8> linear(layer_size);
        for (size_t i = 0; i < linear.size(); ++i) {
            linear[i] = static_cast<u8>((i * 37 + 11) & 0xFF);
        }
        std::vector<u8> maxwell_bytes(layer_size);
        Tegra::Texture::SwizzleSubrect(maxwell_bytes, linear, 4, 64, 64, 1, 0, 0, 64, 64, 0, 0,
                                       64 * 4, false);
        std::memcpy(f.bytes + layer_size, maxwell_bytes.data(), layer_size);
        f.cache->WriteMemory(layer1_cpu, layer_size);
        REQUIRE(True(array_img.flags & VideoCommon::ImageFlagBits::CpuModified));
        REQUIRE_FALSE(array_img.dirty_layers.empty());

        // Complete RefreshContents -> UploadWrittenLayers so CpuModified and dirty_layers clear.
        Access::RefreshContents(*f.cache, array_id);
        REQUIRE(False(array_img.flags & VideoCommon::ImageFlagBits::CpuModified));
        REQUIRE(array_img.dirty_layers.empty());

        // Host native upload reads guest memory and does not rewrite guest bytes to native order.
        CHECK(std::memcmp(f.bytes + layer_size, maxwell_bytes.data(), layer_size) == 0);

        // While live after refresh, untouched layer 0 stays native and layer 1 stays Maxwell-GOB.
        const auto live_l0 = Access::ImageForView(*f.cache, layer0_tic);
        const auto live_l1 = Access::ImageForView(*f.cache, layer1_tic);
        REQUIRE(live_l0);
        REQUIRE(live_l1);
        CHECK_FALSE(Access::Info(*f.cache, live_l0).maxwell_gob_layout);
        CHECK(Access::Info(*f.cache, live_l0).native_tiling);
        CHECK(Access::Info(*f.cache, live_l1).maxwell_gob_layout);
        CHECK_FALSE(Access::Info(*f.cache, live_l1).native_tiling);

        // Eviction must still keep layer 0 native and NOT restore native provenance over layer 1.
        Access::Delete(*f.cache, array_id);
        const auto post_l0 = Access::ImageForView(*f.cache, layer0_tic);
        const auto post_l1 = Access::ImageForView(*f.cache, layer1_tic);
        REQUIRE(post_l0);
        REQUIRE(post_l1);
        CHECK_FALSE(Access::Info(*f.cache, post_l0).maxwell_gob_layout);
        CHECK(Access::Info(*f.cache, post_l0).native_tiling);
        CHECK(Access::Info(*f.cache, post_l1).maxwell_gob_layout);
        CHECK_FALSE(Access::Info(*f.cache, post_l1).native_tiling);

        // Unswizzling layer 1 using the selected layout must recover the exact linear bytes.
        std::vector<u8> decoded(layer_size);
        Tegra::Texture::UnswizzleSubrect(
            decoded, std::span<const u8>(f.bytes + layer_size, layer_size), 4, 64, 64, 1, 0, 0, 64,
            64, 0, 0, 64 * 4, Access::Info(*f.cache, post_l1).native_tiling);
        CHECK(decoded == linear);
    }

    SECTION("Two partial native targets evicted over a cached Maxwell atlas invalidate it only when complete") {
        // Production path for #4982118513: cached Maxwell-GOB atlas overlapped by two half-sized
        // native targets that individually do not cover the atlas.
        constexpr GPUVAddr atlas_gpu = 0x100000;
        constexpr GPUVAddr tic_table_gpu = 0x10C000;
        const TICEntry atlas_tic = make_colour_tic(atlas_gpu, 64, 64, 0);
        const size_t atlas_size =
            VideoCommon::CalculateGuestSizeInBytes(VideoCommon::ImageInfo{atlas_tic});
        REQUIRE(atlas_size == 16384);
        const size_t half_size = atlas_size / 2;

        std::memcpy(f.bytes + 0xC000, &atlas_tic, sizeof(atlas_tic));
        Access::ImageTable(*f.cache).Refresh(tic_table_gpu, 4);
        std::array views{
            VideoCommon::ImageViewInOut{.index = 0, .id = VideoCommon::NULL_IMAGE_VIEW_ID}};
        f.cache->FillImageViews(views, false, false);
        REQUIRE(views[0].id != VideoCommon::NULL_IMAGE_VIEW_ID);
        const auto atlas_gob_id = f.cache->GetImageView(views[0].id).image_id;
        REQUIRE(atlas_gob_id);
        CHECK(Access::Info(*f.cache, atlas_gob_id).maxwell_gob_layout);
        CHECK(Access::HasCachedView(*f.cache, atlas_tic));

        auto make_half_rt = [&](GPUVAddr gpu_addr) {
            VideoCommon::ImageInfo info{make_colour_tic(gpu_addr, 64, 32, 0)};
            info.maxwell_gob_layout = false;
            info.native_tiling = true;
            const DAddr cpu_addr = *f.memory->GpuToCpuAddress(gpu_addr);
            const auto id = Access::Insert(*f.cache, info, gpu_addr, cpu_addr);
            REQUIRE(id);
            Access::LinkOverlap(*f.cache, id, atlas_gob_id);
            Access::WriteGpu(*f.cache, id, {});
            return id;
        };
        const auto rt0_id = make_half_rt(atlas_gpu);
        const auto rt1_id = make_half_rt(atlas_gpu + half_size);

        // Neither partial target alone covers the atlas, so the cached Maxwell atlas survives.
        CHECK(Access::HasCachedView(*f.cache, atlas_tic));

        // Flush both targets (GpuModified cleared, gpu_written retained).
        Access::Image(*f.cache, rt0_id).flags &= ~VideoCommon::ImageFlagBits::GpuModified;
        Access::Image(*f.cache, rt1_id).flags &= ~VideoCommon::ImageFlagBits::GpuModified;

        // Evicting only the first target leaves half uncovered: cached atlas must stay cached.
        Access::Delete(*f.cache, rt0_id);
        CHECK(Access::HasCachedView(*f.cache, atlas_tic));
        const auto partial_fresh = Access::ImageForView(*f.cache, atlas_tic);
        CHECK(Access::Info(*f.cache, partial_fresh).maxwell_gob_layout);

        // Evicting the second target completes full native coverage: cached and fresh lookups
        // must agree on native order.
        Access::Delete(*f.cache, rt1_id);
        CHECK_FALSE(Access::HasCachedView(*f.cache, atlas_tic));

        views[0].id = VideoCommon::NULL_IMAGE_VIEW_ID;
        f.cache->FillImageViews(views, false, false);
        REQUIRE(views[0].id != VideoCommon::NULL_IMAGE_VIEW_ID);
        const auto cached_id = f.cache->GetImageView(views[0].id).image_id;
        const auto fresh_id = Access::ImageForView(*f.cache, atlas_tic);
        REQUIRE(cached_id);
        REQUIRE(fresh_id);
        CHECK(cached_id == fresh_id);
        CHECK_FALSE(Access::Info(*f.cache, cached_id).maxwell_gob_layout);
        CHECK(Access::Info(*f.cache, cached_id).native_tiling);
    }

    SECTION("Split Maxwell atlas agrees across cached and fresh lookups") {
        constexpr GPUVAddr gpu = 0x300000;
        constexpr size_t piece = 0x4000;
        f.memory->Map(gpu, 0x10000, piece, Tegra::PTEKind::PITCH, false);
        f.memory->Map(gpu + piece, 0x18000, piece, Tegra::PTEKind::PITCH, false);
        const TICEntry tic = make_colour_tic(gpu, 64, 128);
        REQUIRE(VideoCommon::CalculateGuestSizeInBytes(VideoCommon::ImageInfo{tic}) == 2 * piece);
        const auto pieces = f.memory->GetSubmappedDeviceRange(gpu, 2 * piece);
        REQUIRE(pieces.size() == 2);
        REQUIRE(pieces[0].first == 0x10000);
        REQUIRE(pieces[1].first == 0x18000);
        std::memcpy(f.bytes + 0xC000, &tic, sizeof(tic));
        Access::ImageTable(*f.cache).Refresh(0x10C000, 4);
        const auto lookup = [&] {
            std::array views{
                VideoCommon::ImageViewInOut{.index = 0, .id = VideoCommon::NULL_IMAGE_VIEW_ID}};
            f.cache->FillImageViews(views, false, false);
            return views[0].id != VideoCommon::NULL_IMAGE_VIEW_ID
                       ? f.cache->GetImageView(views[0].id).image_id
                       : VideoCommon::ImageId{};
        };
        const auto atlas = lookup();
        REQUIRE(atlas);
        REQUIRE(True(Access::Image(*f.cache, atlas).flags &
                     VideoCommon::ImageFlagBits::NonContiguous));
        REQUIRE(Access::Info(*f.cache, atlas).maxwell_gob_layout);
        REQUIRE(Access::HasCachedView(*f.cache, tic));
        const auto write = [&](GPUVAddr addr) {
            VideoCommon::ImageInfo info{make_colour_tic(addr, 64, 64)};
            info.maxwell_gob_layout = false;
            info.native_tiling = true;
            bool retry = false;
            const auto id = Access::FindOrInsert(*f.cache, info, addr, retry);
            REQUIRE(id);
            REQUIRE_FALSE(retry);
            REQUIRE(id != atlas);
            REQUIRE(Access::Image(*f.cache, id).guest_size_bytes == piece);
            Access::WriteGpu(*f.cache, id, std::vector<u8>(piece, addr == gpu ? 0x31 : 0x62));
            return id;
        };
        const auto flush = [&](VideoCommon::ImageId id) {
            Access::Image(*f.cache, id).flags &= ~VideoCommon::ImageFlagBits::GpuModified;
        };
        const auto check = [&](bool native) {
            CHECK(Access::HasCachedView(*f.cache, tic) == !native);
            const auto cached = lookup();
            const auto fresh = Access::ImageForView(*f.cache, tic);
            REQUIRE(cached);
            REQUIRE(fresh);
            REQUIRE(fresh != VideoCommon::NULL_IMAGE_ID);
            CHECK(cached == fresh);
            CHECK(Access::Info(*f.cache, cached).native_tiling == native);
            CHECK(Access::Info(*f.cache, fresh).maxwell_gob_layout == !native);
        };

        const auto first = write(gpu);
        REQUIRE(Access::HasCachedView(*f.cache, tic));
        SECTION("Incomplete coverage") {
            flush(first);
            check(false);
        }
        SECTION("A stored mark completes live coverage") {
            flush(first);
            f.cache->MarkNativeOrderAt(gpu + piece, piece);
            check(true);
        }
        SECTION("A repeat native write supersedes the newer Maxwell atlas") {
            flush(first);
            Access::WriteGpu(*f.cache, atlas, std::vector<u8>(2 * piece, 0xA1));
            std::fill_n(f.bytes + 0x8000, piece, 0x62);
            f.cache->MarkNativeOrderAt(gpu + piece, piece);
            REQUIRE(Access::HasCachedView(*f.cache, tic));
            REQUIRE(Access::ImageForView(*f.cache, tic) == atlas);

            Access::WriteGpu(*f.cache, first, std::vector<u8>(piece, 0xB2));
            CHECK_FALSE(Access::HasCachedView(*f.cache, tic));
            REQUIRE_FALSE(lookup());
            f.runtime.completed_tick = f.runtime.current_tick;
            Access::PollWritebacks(*f.cache);
            flush(first);
            check(true);
            REQUIRE(f.runtime.staging.size() == 2 * piece);
            CHECK(f.runtime.staging[0] == 0xB2);
            CHECK(f.runtime.staging[piece] == 0x62);
        }
        SECTION("A live write completes stored coverage") {
            flush(first);
            Access::Delete(*f.cache, first);
            REQUIRE(Access::HasCachedView(*f.cache, tic));
            write(gpu + piece);
            REQUIRE_FALSE(lookup());
            f.runtime.completed_tick = f.runtime.current_tick;
            Access::PollWritebacks(*f.cache);
            CHECK(f.bytes[0x8000] == 0x62);
            check(true);
        }
        SECTION("Two native targets") {
            const auto second = write(gpu + piece);
            REQUIRE(first != second);
            SECTION("Both GPU modified") {
                f.runtime.separate_downloads = true;
                REQUIRE_FALSE(lookup());
                f.runtime.completed_tick = f.runtime.current_tick;
                Access::PollWritebacks(*f.cache);
                REQUIRE_FALSE(lookup());
                Access::PollWritebacks(*f.cache);
                CHECK(f.runtime.downloads == 2);
                CHECK(f.bytes[0] == 0x31);
                CHECK(f.bytes[0x8000] == 0x62);
                CHECK(f.bytes[0x4000] == 0);
                check(true);
                REQUIRE(f.runtime.staging.size() == 2 * piece);
                CHECK(f.runtime.staging[0] == 0x31);
                CHECK(f.runtime.staging[piece] == 0x62);
            }
            SECTION("Both live after flush") {
                flush(first);
                flush(second);
                check(true);
            }
            SECTION("One evicted") {
                flush(first);
                flush(second);
                Access::Delete(*f.cache, first);
                check(true);
            }
            SECTION("Both evicted") {
                flush(first);
                flush(second);
                Access::Delete(*f.cache, first);
                Access::Delete(*f.cache, second);
                check(true);
            }
        }
    }

    SECTION("A split atlas reads a native layer without overwriting its CPU-written sibling") {
        using namespace VideoCommon;
        constexpr GPUVAddr gpu = 0x300000;
        constexpr GPUVAddr array_gpu = 0x400000;
        constexpr size_t piece = 0x4000;
        f.memory->Map(gpu, 0x20000, piece, Tegra::PTEKind::PITCH, false);
        f.memory->Map(gpu + piece, 0x10000, piece, Tegra::PTEKind::PITCH, false);
        f.memory->Map(array_gpu, 0x20000, 2048 * piece, Tegra::PTEKind::PITCH, true);
        ImageInfo info{make_colour_tic(array_gpu, 64, 64)};
        info.native_tiling = true;
        info.maxwell_gob_layout = false;
        info.resources.layers = 2048;
        info.layer_stride = piece;
        const auto target = Access::Insert(*f.cache, info, array_gpu, 0x20000);
        auto& image = Access::Image(*f.cache, target);
        REQUIRE(Access::UploadsByLayer<Policy>(image));
        Access::WriteGpu(*f.cache, target, std::vector<u8>(piece, 0x31));
        std::fill_n(f.bytes + 0x14000, piece, 0x99);
        f.cache->WriteMemory(0x24000, piece);
        REQUIRE(True(image.flags & ImageFlagBits::CpuModified));
        REQUIRE(HasNativeGpuWrittenLayoutAt(image, 0x20000, piece));
        REQUIRE_FALSE(HasNativeGpuWrittenLayoutAt(image, 0x24000, piece));
        std::fill_n(f.bytes, piece, 0x62);
        f.cache->MarkNativeOrderAt(gpu + piece, piece);

        const auto tic = make_colour_tic(gpu, 64, 128);
        std::memcpy(f.bytes + 0xC000, &tic, sizeof(tic));
        Access::ImageTable(*f.cache).Refresh(0x10C000, 4);
        std::array views{ImageViewInOut{.index = 0, .id = NULL_IMAGE_VIEW_ID}};
        f.cache->FillImageViews(views, false, false);
        REQUIRE(views[0].id == NULL_IMAGE_VIEW_ID);
        REQUIRE(f.runtime.downloads == 1);
        CHECK(f.runtime.staging.size() == piece);
        f.runtime.completed_tick = f.runtime.current_tick;
        Access::PollWritebacks(*f.cache);
        CHECK(f.bytes[0x10000] == 0x31);
        CHECK(std::all_of(f.bytes + 0x14000, f.bytes + 0x18000, [](u8 b) { return b == 0x99; }));
        f.cache->FillImageViews(views, false, false);
        REQUIRE(views[0].id != NULL_IMAGE_VIEW_ID);
        const auto cached = f.cache->GetImageView(views[0].id).image_id;
        CHECK(cached == Access::ImageForView(*f.cache, tic));
        CHECK(Access::Info(*f.cache, cached).native_tiling);
        REQUIRE(f.runtime.staging.size() == 2 * piece);
        CHECK(f.runtime.staging[0] == 0x31);
        CHECK(f.runtime.staging[piece] == 0x62);
    }

    SECTION("Collector publishes native order only for targets written back to the guest") {
        using namespace VideoCommon;
        constexpr GPUVAddr gpu = 0x100000;
        constexpr size_t size = 0x4000;
        const bool discard = GENERATE(false, true);
        CAPTURE(discard);
        f.runtime.allow_finish = true;
        f.runtime.separate_downloads = true;
        const auto tic = make_colour_tic(gpu, 64, 64);
        ImageInfo info{tic};
        info.native_tiling = true;
        info.maxwell_gob_layout = false;
        f.bytes[0x20] = 0x51;
        f.bytes[0x40] = 0x73;
        bool retry = false;
        const auto target = Access::FindOrInsert(*f.cache, info, gpu, retry);
        REQUIRE(target);
        REQUIRE_FALSE(retry);
        if (discard) {
            const auto left = Access::ImageForView(*f.cache, make_colour_tic(gpu, 64, 32));
            const auto right =
                Access::ImageForView(*f.cache, make_colour_tic(gpu + size / 2, 64, 32));
            REQUIRE(left != right);
        }
        REQUIRE(True(Access::Image(*f.cache, target).flags & ImageFlagBits::BadOverlap) == discard);
        std::vector<u8> pixels(size);
        pixels[16] = 0xB7;
        Access::WriteGpu(*f.cache, target, std::move(pixels));
        Access::CollectOutOfMemory(*f.cache);
        REQUIRE(Access::ImagesIn(*f.cache, 0x10000, size) == 0);
        CHECK(f.runtime.downloads == (discard ? 0u : 1u));
        CHECK(f.bytes[0x20] == (discard ? 0x51 : 0));
        CHECK(f.bytes[0x40] == (discard ? 0x73 : 0xB7));

        std::memcpy(f.bytes + 0xC000, &tic, sizeof(tic));
        Access::ImageTable(*f.cache).Refresh(0x10C000, 4);
        std::array views{ImageViewInOut{.index = 0, .id = NULL_IMAGE_VIEW_ID}};
        f.cache->FillImageViews(views, false, false);
        REQUIRE(views[0].id != NULL_IMAGE_VIEW_ID);
        const auto cached = f.cache->GetImageView(views[0].id).image_id;
        CHECK(cached == Access::ImageForView(*f.cache, tic));
        CHECK(Access::Info(*f.cache, cached).maxwell_gob_layout == discard);
        REQUIRE(f.runtime.staging.size() == size);
        CHECK(f.runtime.staging[16] == (discard ? 0x51 : 0xB7));
    }
}

TEST_CASE("NativeOrderRanges::Covers distinguishes full coverage from partial coverage",
          "[video_core][texture_cache][gob_layout]") {
    VideoCommon::NativeOrderRanges ranges;
    const auto noop = [](DAddr, u64) {};

    CHECK_FALSE(ranges.Covers(0x10000, 0));
    CHECK_FALSE(ranges.Covers(0x10000, 2048));

    // Sub-page mark covers only the marked half.
    ranges.Mark(0x10000, 2048, noop);
    CHECK(ranges.Covers(0x10000, 2048));
    CHECK(ranges.Covers(0x10200, 1024));
    CHECK_FALSE(ranges.Covers(0x10000, 4096));
    CHECK_FALSE(ranges.Covers(0x10800, 2048));

    // Completing the page promotes coverage to the whole 4 KiB page.
    ranges.Mark(0x10800, 2048, noop);
    CHECK(ranges.Covers(0x10000, 4096));
    CHECK(ranges.Covers(0x10800, 2048));

    // Multi-page range spanning partial head, full middle page, and partial tail.
    ranges.Mark(0x20800, 0x2000, noop);
    CHECK(ranges.Covers(0x20800, 0x2000));
    CHECK(ranges.Covers(0x21000, 0x1000));
    CHECK_FALSE(ranges.Covers(0x20000, 0x2800));
    CHECK_FALSE(ranges.Covers(0x20800, 0x2400));

    // Clearing a sub-range in the middle breaks full-range coverage.
    ranges.Clear(0x21400, 512, noop);
    CHECK_FALSE(ranges.Covers(0x20800, 0x2000));
    CHECK(ranges.Covers(0x20800, 0x0C00));
    CHECK(ranges.Covers(0x21600, 0x1200));
}

TEST_CASE("A texture memo never keeps a view still waiting for its bytes",
          "[video_core][texture_cache][gob_layout][texture_memo]") {
    using VideoCommon::ImageViewInOut;
    using VideoCommon::NULL_IMAGE_VIEW_ID;
    Fixture f;
    auto& cache = *f.cache;
    // Both pools and the handle word sit in mapped, zeroed memory: handle 0 selects entry 0.
    auto& images = Access::ImageTable(cache);
    auto& samplers = Access::SamplerTable(cache);
    images.Refresh(0x100000, 4);
    samplers.Refresh(0x101000, 4);
    REQUIRE(images.Read(*f.memory, 0).second);
    REQUIRE(samplers.Read(*f.memory, 0).second);
    const std::array reads{VideoCommon::TextureHandleRead{.address = 0x102000, .raw = 0}};
    const std::array views{ImageViewInOut{.index = 0, .id = NULL_IMAGE_VIEW_ID}};
    const std::array sampler_ids{VideoCommon::NULL_SAMPLER_ID};
    VideoCommon::SampledTextureMemo memo;

    SECTION("The null view a descriptor resolved to is kept") {
        cache.MemoizeTextures(memo, reads, views, sampler_ids);
        CHECK(memo.valid);
    }
    SECTION("A view whose lookup asked to retry is not kept") {
        // VisitImageView's deferral: the descriptor is read again on the next draw.
        images.Retry(0);
        images.PrepareRead(*f.memory);
        cache.MemoizeTextures(memo, reads, views, sampler_ids);
        CHECK_FALSE(memo.valid);
        REQUIRE(images.ReadIfChangedPrepared(*f.memory, 0) != nullptr);
        cache.MemoizeTextures(memo, reads, views, sampler_ids);
        CHECK(memo.valid);
    }
    SECTION("An evicted descriptor is not kept until it is read again") {
        REQUIRE(images.EvictIndex(0, NULL_IMAGE_VIEW_ID));
        images.PrepareRead(*f.memory);
        cache.MemoizeTextures(memo, reads, views, sampler_ids);
        CHECK_FALSE(memo.valid);
        REQUIRE(images.ReadIfChangedPrepared(*f.memory, 0) != nullptr);
        cache.MemoizeTextures(memo, reads, views, sampler_ids);
        CHECK(memo.valid);
    }
    SECTION("A bound view returned as null until its bytes land is not kept") {
        const auto id = Access::Insert(cache, MakeInfo(), 0x104000, 0x14000);
        images.bound_ids[0] = Access::View(cache, id);
        cache.MemoizeTextures(memo, reads, views, sampler_ids);
        CHECK_FALSE(memo.valid);
    }
}

TEST_CASE("A render target's guest bytes are all pixels only without tiling padding",
          "[video_core][texture_cache][zero_clear]") {
    using VideoCore::Surface::PixelFormat;
    auto info = MakeInfo();
    // XC3 S2E's DLSS scratch alias: 1536x1408 RGBA16F, block height 16 GOBs (128 rows). 12288-byte
    // rows are 192 whole GOBs and 1408 rows 11 whole blocks: 17301504 bytes, every one a pixel.
    info.format = PixelFormat::R16G16B16A16_FLOAT;
    info.size = {1536, 1408, 1};
    info.block = {0, 4, 0};
    REQUIRE(VideoCommon::CalculateGuestSizeInBytes(info) == 17301504);
    CHECK(VideoCommon::GuestBytesArePixels(info));

    // 720 rows end inside a 128-row block: the last block's padding rows are no pixels.
    info.format = PixelFormat::R8_UNORM;
    info.size = {1280, 720, 1};
    CHECK_FALSE(VideoCommon::GuestBytesArePixels(info));

    // 100-byte rows end inside a 64-byte GOB.
    info.size = {100, 128, 1};
    CHECK_FALSE(VideoCommon::GuestBytesArePixels(info));

    // A second layer or level is not covered by one surface's clear.
    info.format = PixelFormat::R16G16B16A16_FLOAT;
    info.size = {1536, 1408, 1};
    info.resources.levels = 2;
    CHECK_FALSE(VideoCommon::GuestBytesArePixels(info));
}

TEST_CASE("NativeOrderRanges balances page traps across sub-page and full-page transitions",
          "[video_core][texture_cache][gob_layout]") {
    VideoCommon::NativeOrderRanges ranges;
    std::map<DAddr, int> refcounts;
    const auto add = [&](DAddr addr, u64 size) {
        REQUIRE(addr % VideoCommon::NativeOrderRanges::PAGE_SIZE == 0);
        REQUIRE(size % VideoCommon::NativeOrderRanges::PAGE_SIZE == 0);
        for (DAddr p = addr; p < addr + size; p += VideoCommon::NativeOrderRanges::PAGE_SIZE) {
            ++refcounts[p];
        }
    };
    const auto remove = [&](DAddr addr, u64 size) {
        REQUIRE(addr % VideoCommon::NativeOrderRanges::PAGE_SIZE == 0);
        REQUIRE(size % VideoCommon::NativeOrderRanges::PAGE_SIZE == 0);
        for (DAddr p = addr; p < addr + size; p += VideoCommon::NativeOrderRanges::PAGE_SIZE) {
            --refcounts[p];
        }
    };

    // Sub-page mark arms the page once without classifying the sibling half.
    ranges.Mark(0x10000, 2048, add);
    CHECK(ranges.Any(0x10000, 2048));
    CHECK_FALSE(ranges.Any(0x10800, 2048));
    CHECK(refcounts[0x10000] == 1);

    // Marking the second half promotes the page to full_pages without double-arming.
    ranges.Mark(0x10800, 2048, add);
    CHECK(ranges.Any(0x10000, 4096));
    CHECK(ranges.Any(0x10800, 2048));
    CHECK(refcounts[0x10000] == 1);

    // Partial clear splits the full page back into a sub-page range, keeping the trap armed.
    ranges.Clear(0x10000, 2048, remove);
    CHECK_FALSE(ranges.Any(0x10000, 2048));
    CHECK(ranges.Any(0x10800, 2048));
    CHECK(refcounts[0x10000] == 1);

    // Clearing the remaining half disarms the trap and returns to empty.
    ranges.Clear(0x10800, 2048, remove);
    CHECK(ranges.Empty());
    CHECK(refcounts[0x10000] == 0);
}

TEST_CASE("SoftwareBlitEngine reports native ranges only for complete nonempty block-linear writes",
          "[video_core][texture_cache][gob_layout]") {
    Fixture f;
    Tegra::Engines::Blitter::SoftwareBlitEngine blitter{*f.memory};

    auto make_surface = [](GPUVAddr addr, u32 width, u32 height) {
        Tegra::Engines::Fermi2D::Surface s{};
        s.format = Tegra::RenderTargetFormat::A8B8G8R8_UNORM;
        s.linear = Tegra::Engines::Fermi2D::MemoryLayout::BlockLinear;
        s.block_width.Assign(0);
        s.block_height.Assign(0);
        s.block_depth.Assign(0);
        s.depth = 1;
        s.width = width;
        s.height = height;
        s.addr_upper = static_cast<u32>(addr >> 32);
        s.addr_lower = static_cast<u32>(addr);
        return s;
    };

    SECTION("Empty copy reports nothing") {
        auto src = make_surface(0x100000, 64, 64);
        auto dst = make_surface(0x108000, 64, 64);
        Tegra::Engines::Fermi2D::Config cfg{};
        cfg.operation = Tegra::Engines::Fermi2D::Operation::SrcCopy;
        std::pair<GPUVAddr, size_t> written{0xDEAD, 0xBEEF};
        REQUIRE(blitter.Blit(src, dst, cfg, &written));
        CHECK(written.first == 0);
        CHECK(written.second == 0);
    }

    SECTION("Partial 4x1 copy into a 256x8 destination does not report the untouched 8 KiB band") {
        auto src = make_surface(0x100000, 256, 8);
        auto dst = make_surface(0x108000, 256, 8);
        Tegra::Engines::Fermi2D::Config cfg{};
        cfg.operation = Tegra::Engines::Fermi2D::Operation::SrcCopy;
        cfg.src_x1 = 4;
        cfg.src_y1 = 1;
        cfg.dst_x1 = 4;
        cfg.dst_y1 = 1;
        std::pair<GPUVAddr, size_t> written{};
        REQUIRE(blitter.Blit(src, dst, cfg, &written));
        CHECK(written.second == 0);
    }

    SECTION("Complete 64x8 copy reports its exact 2048-byte native span") {
        auto src = make_surface(0x100000, 64, 8);
        auto dst = make_surface(0x108000, 64, 8);
        Tegra::Engines::Fermi2D::Config cfg{};
        cfg.operation = Tegra::Engines::Fermi2D::Operation::SrcCopy;
        cfg.src_x1 = 64;
        cfg.src_y1 = 8;
        cfg.dst_x1 = 64;
        cfg.dst_y1 = 8;
        std::pair<GPUVAddr, size_t> written{};
        REQUIRE(blitter.Blit(src, dst, cfg, &written));
        CHECK(written.first == 0x108000);
        CHECK(written.second == 2048);
    }
}

TEST_CASE("TextureCache DmaImageId validates before arming dma_downloaded",
          "[video_core][texture_cache][d24s8_download]") {
    Fixture f;
    auto info = MakeInfo();
    info.type = VideoCommon::ImageType::e2D;
    info.format = VideoCore::Surface::PixelFormat::D24_UNORM_S8_UINT;
    info.size = {64, 64, 1};
    info.block = {0, 2, 0};
    info.resources = {1, 1};
    info.native_tiling = false;
    const auto id = Access::Insert(*f.cache, info, 0x100000, 0x10000);
    REQUIRE(id != VideoCommon::NULL_IMAGE_ID);
    Access::WriteGpu(*f.cache, id, std::vector<u8>(64 * 64 * 4, 0x11));
    REQUIRE_FALSE(Access::IsDmaDownloaded(*f.cache, id));

    Tegra::DMA::ImageOperand op{};
    op.address = 0x100000;
    op.bytes_per_pixel = 4;
    op.params.block_size.height.Assign(2);
    op.params.width = 64;
    op.params.height = 64;
    op.params.depth = 1;
    op.params.origin.x.Assign(0);
    op.params.origin.y.Assign(0);

    Tegra::DMA::ImageCopy copy_info{};
    copy_info.length_x = 64;
    copy_info.length_y = 64;
    op.remap = Tegra::DMA::RemapKind::RotateRight1;

    Tegra::DMA::BufferOperand buf{};
    buf.address = 0x108000;
    buf.pitch = 64 * 4;
    buf.width = 64;
    buf.height = 64;

    // Rejected upload (DepthStencil / RotateRight1) must return null and not mutate dma_downloaded.
    CHECK(Access::CallDmaImageId(*f.cache, op, copy_info, buf, true) == VideoCommon::NULL_IMAGE_ID);
    CHECK_FALSE(Access::IsDmaDownloaded(*f.cache, id));

    // Rejected download (unaligned byte-unit operand) must return null and keep dma_downloaded false.
    auto bad_dl = op;
    bad_dl.bytes_per_pixel = 1;
    bad_dl.params.width = 64 * 4;
    bad_dl.params.origin.x.Assign(2);
    auto bad_copy = copy_info;
    bad_copy.length_x = 64 * 4;
    CHECK(Access::CallDmaImageId(*f.cache, bad_dl, bad_copy, buf, false) ==
          VideoCommon::NULL_IMAGE_ID);
    CHECK_FALSE(Access::IsDmaDownloaded(*f.cache, id));

    // First valid RotateRight1 download arms dma_downloaded and returns null for CPU fallback;
    // second call succeeds and returns the image id.
    CHECK(Access::CallDmaImageId(*f.cache, op, copy_info, buf, false) ==
          VideoCommon::NULL_IMAGE_ID);
    CHECK(Access::IsDmaDownloaded(*f.cache, id));
    CHECK(Access::CallDmaImageId(*f.cache, op, copy_info, buf, false) == id);
}

TEST_CASE("DownloadImageIntoBuffer preserves guest row padding, final-row padding, and stale "
          "page tracking across non-packed and packed formats",
          "[video_core][texture_cache][d24s8_download]") {
    using VideoCore::Surface::PixelFormat;

    SECTION("Padded non-packed color and single-aspect depth downloads preserve row padding "
            "including final row and trailing rows") {
        struct FormatCase {
            PixelFormat format;
            u32 bpp;
            u32 width_texels;
            u32 row_length_texels;
            u32 copy_rows;
            u32 buffer_rows;
            size_t copy_offset;
            size_t staging_offset;
        };
        const std::array cases{
            FormatCase{PixelFormat::A8B8G8R8_UNORM, 4, 5, 8, 3, 4, 0, 0},
            FormatCase{PixelFormat::D16_UNORM, 2, 7, 16, 3, 3, 0, 0},
            FormatCase{PixelFormat::R8_UNORM, 1, 9, 16, 4, 5, 0, 0},
            FormatCase{PixelFormat::R16G16B16A16_FLOAT, 8, 3, 6, 2, 3, 16, 32},
            FormatCase{PixelFormat::D24_UNORM_S8_UINT, 4, 5, 8, 3, 3, 0, 0},
        };

        for (const auto& tc : cases) {
            Fixture f;
            constexpr GPUVAddr src_gpu = 0x100000;
            constexpr DAddr src_cpu = 0x10000;
            constexpr GPUVAddr dst_gpu = 0x108000;
            constexpr size_t dst_off_in_bytes = 0x8000;

            auto info = MakeInfo();
            info.type = VideoCommon::ImageType::e2D;
            info.format = tc.format;
            info.size = {64, 64, 1};
            info.block = {0, 0, 0};
            info.resources = {1, 1};
            info.native_tiling = false;

            const auto id = Access::Insert(*f.cache, info, src_gpu, src_cpu);
            REQUIRE(id != VideoCommon::NULL_IMAGE_ID);

            const size_t row_bytes = size_t{tc.width_texels} * tc.bpp;
            const size_t row_pitch = size_t{tc.row_length_texels} * tc.bpp;
            const size_t buffer_size = tc.copy_offset + row_pitch * tc.buffer_rows;
            REQUIRE(dst_off_in_bytes + buffer_size <= 0x10000);

            std::vector<u8> gpu_pixels(row_bytes * tc.copy_rows);
            for (size_t i = 0; i < gpu_pixels.size(); ++i) {
                gpu_pixels[i] = static_cast<u8>(0x20 + (i % 0x70));
            }
            Access::WriteGpu(*f.cache, id, gpu_pixels);

            // Distinct known guest sentinel vs distinct recycled staging garbage.
            constexpr u8 guest_sentinel = 0x5A;
            constexpr u8 staging_garbage = 0xEE;
            std::memset(f.bytes + dst_off_in_bytes, guest_sentinel, buffer_size);
            f.runtime.download_staging_fill = staging_garbage;
            f.runtime.download_staging_offset = tc.staging_offset;

            VideoCommon::BufferImageCopy copy{};
            copy.buffer_offset = tc.copy_offset;
            copy.buffer_size = buffer_size - tc.copy_offset;
            copy.buffer_row_length = tc.row_length_texels;
            copy.buffer_image_height = tc.buffer_rows;
            copy.image_subresource = {.base_level = 0, .base_layer = 0, .num_layers = 1};
            copy.image_offset = {0, 0, 0};
            copy.image_extent = {tc.width_texels, tc.copy_rows, 1};
            const std::array copies{copy};

            f.cache->DownloadImageIntoBuffer(&Access::Image(*f.cache, id), TestBufferType{}, 0,
                                             copies, dst_gpu, buffer_size);
            f.cache->CommitAsyncFlushes();
            f.cache->PopAsyncFlushes();

            // Leading bytes before copy_offset must remain untouched.
            for (size_t i = 0; i < tc.copy_offset; ++i) {
                CHECK(f.bytes[dst_off_in_bytes + i] == guest_sentinel);
            }
            // Copied rows: [0, row_bytes) gets GPU pixels, [row_bytes, row_pitch) stays sentinel
            // including on the final row.
            for (u32 y = 0; y < tc.copy_rows; ++y) {
                const size_t row_base = dst_off_in_bytes + tc.copy_offset + size_t{y} * row_pitch;
                for (size_t x = 0; x < row_bytes; ++x) {
                    CHECK(f.bytes[row_base + x] == gpu_pixels[size_t{y} * row_bytes + x]);
                }
                for (size_t x = row_bytes; x < row_pitch; ++x) {
                    CHECK(f.bytes[row_base + x] == guest_sentinel);
                }
            }
            // Trailing rows [copy_rows, buffer_rows) must remain untouched.
            for (size_t i = tc.copy_offset + size_t{tc.copy_rows} * row_pitch; i < buffer_size;
                 ++i) {
                CHECK(f.bytes[dst_off_in_bytes + i] == guest_sentinel);
            }
        }
    }

    SECTION("Tight rows (width == pitch and buffer_row_length == 0) write only copied rows") {
        for (const u32 row_length : std::array{8U, 0U}) {
            Fixture f;
            auto info = MakeInfo();
            info.type = VideoCommon::ImageType::e2D;
            info.format = PixelFormat::A8B8G8R8_UNORM;
            info.size = {64, 64, 1};
            info.block = {0, 0, 0};
            info.resources = {1, 1};
            info.native_tiling = false;

            const auto id = Access::Insert(*f.cache, info, 0x100000, 0x10000);
            REQUIRE(id != VideoCommon::NULL_IMAGE_ID);

            constexpr u32 width_texels = 8;
            constexpr u32 copy_rows = 2;
            constexpr u32 buffer_rows = 4;
            constexpr size_t row_bytes = width_texels * 4;
            constexpr size_t buffer_size = row_bytes * buffer_rows;

            std::vector<u8> gpu_pixels(row_bytes * copy_rows, 0x3C);
            Access::WriteGpu(*f.cache, id, gpu_pixels);

            constexpr size_t dst_off = 0x8000;
            std::memset(f.bytes + dst_off, 0x5A, buffer_size);
            f.runtime.download_staging_fill = 0xEE;

            VideoCommon::BufferImageCopy copy{};
            copy.buffer_offset = 0;
            copy.buffer_size = buffer_size;
            copy.buffer_row_length = row_length;
            copy.buffer_image_height = buffer_rows;
            copy.image_subresource = {.base_level = 0, .base_layer = 0, .num_layers = 1};
            copy.image_extent = {width_texels, copy_rows, 1};
            const std::array copies{copy};

            f.cache->DownloadImageIntoBuffer(&Access::Image(*f.cache, id), TestBufferType{}, 0,
                                             copies, 0x108000, buffer_size);
            f.cache->CommitAsyncFlushes();
            f.cache->PopAsyncFlushes();

            for (size_t i = 0; i < row_bytes * copy_rows; ++i) {
                CHECK(f.bytes[dst_off + i] == 0x3C);
            }
            for (size_t i = row_bytes * copy_rows; i < buffer_size; ++i) {
                CHECK(f.bytes[dst_off + i] == 0x5A);
            }
        }
    }

    SECTION("ClearStaleGpu only clears pages written by padded rows, keeping padding-only and "
            "trailing pages stale") {
        Fixture f;
        auto info = MakeInfo();
        info.type = VideoCommon::ImageType::e2D;
        info.format = PixelFormat::A8B8G8R8_UNORM;
        info.size = {64, 64, 1};
        info.block = {0, 0, 0};
        info.resources = {1, 1};
        info.native_tiling = false;

        const auto id = Access::Insert(*f.cache, info, 0x100000, 0x10000);
        REQUIRE(id != VideoCommon::NULL_IMAGE_ID);

        // 2-page pitch (8192 bytes = 2048 RGBA8 texels), 64-texel (256-byte) active row, 2 copied
        // rows out of 3 buffer rows -> 6 pages total at GPU 0x108000 (CPU 0x18000..0x1DFFF).
        constexpr u32 width_texels = 64;
        constexpr u32 row_length_texels = 2048;
        constexpr u32 copy_rows = 2;
        constexpr u32 buffer_rows = 3;
        constexpr size_t page_size = 0x1000;
        constexpr size_t buffer_size = size_t{row_length_texels} * 4 * buffer_rows;
        constexpr GPUVAddr dst_gpu = 0x108000;
        constexpr DAddr dst_cpu = 0x18000;

        Access::WriteGpu(*f.cache, id, std::vector<u8>(width_texels * 4 * copy_rows, 0x44));
        std::memset(f.bytes + 0x8000, 0x5A, buffer_size);
        f.runtime.download_staging_fill = 0xEE;
        Access::MarkStale(*f.cache, dst_cpu, buffer_size);
        REQUIRE(Access::IsStale(*f.cache, dst_cpu, buffer_size));

        VideoCommon::BufferImageCopy copy{};
        copy.buffer_offset = 0;
        copy.buffer_size = buffer_size;
        copy.buffer_row_length = row_length_texels;
        copy.buffer_image_height = buffer_rows;
        copy.image_subresource = {.base_level = 0, .base_layer = 0, .num_layers = 1};
        copy.image_extent = {width_texels, copy_rows, 1};
        const std::array copies{copy};

        f.cache->DownloadImageIntoBuffer(&Access::Image(*f.cache, id), TestBufferType{}, 0, copies,
                                         dst_gpu, buffer_size);
        f.cache->CommitAsyncFlushes();
        f.cache->PopAsyncFlushes();

        // Pages 0 and 2 hold the written active rows; pages 1, 3 (padding, including final row),
        // and 4, 5 (trailing unused row) were not written and must remain stale.
        CHECK_FALSE(Access::IsStale(*f.cache, dst_cpu + 0 * page_size, page_size));
        CHECK(Access::IsStale(*f.cache, dst_cpu + 1 * page_size, page_size));
        CHECK_FALSE(Access::IsStale(*f.cache, dst_cpu + 2 * page_size, page_size));
        CHECK(Access::IsStale(*f.cache, dst_cpu + 3 * page_size, page_size));
        CHECK(Access::IsStale(*f.cache, dst_cpu + 4 * page_size, page_size));
        CHECK(Access::IsStale(*f.cache, dst_cpu + 5 * page_size, page_size));
    }
}

TEST_CASE("TextureCache DmaImageId rejects rectangles exceeding operand height on both directions",
          "[video_core][texture_cache][d24s8_download]") {
    using VideoCore::Surface::PixelFormat;

    Fixture f;
    auto info = MakeInfo();
    info.type = VideoCommon::ImageType::e2D;
    info.format = PixelFormat::A8B8G8R8_UNORM;
    info.size = {64, 8, 1};
    info.block = {0, 0, 0};
    info.resources = {1, 1};
    info.native_tiling = false;

    const auto id = Access::Insert(*f.cache, info, 0x100000, 0x10000);
    REQUIRE(id != VideoCommon::NULL_IMAGE_ID);
    Access::WriteGpu(*f.cache, id, std::vector<u8>(64 * 8 * 4, 0x33));

    Tegra::DMA::ImageOperand op{};
    op.address = 0x100000;
    op.bytes_per_pixel = 4;
    op.remap = Tegra::DMA::RemapKind::Identity;
    op.params.block_size.height.Assign(0);
    op.params.width = 64;
    op.params.height = 4;
    op.params.depth = 1;
    op.params.origin.x.Assign(0);
    op.params.origin.y.Assign(2);

    Tegra::DMA::ImageCopy in_range_copy{.length_x = 64, .length_y = 2};
    Tegra::DMA::BufferOperand in_range_buf{
        .pitch = 64 * 4, .width = 64, .height = 2, .address = 0x108000};
    // Arm dma_downloaded with an in-range download first, then confirm valid in-range copies work.
    CHECK(Access::CallDmaImageId(*f.cache, op, in_range_copy, in_range_buf, false) ==
          VideoCommon::NULL_IMAGE_ID);
    REQUIRE(Access::IsDmaDownloaded(*f.cache, id));
    CHECK(Access::CallDmaImageId(*f.cache, op, in_range_copy, in_range_buf, false) == id);
    CHECK(Access::CallDmaImageId(*f.cache, op, in_range_copy, in_range_buf, true) == id);

    // Confirm CPU fallback clamps height=4, origin_y=2, length_y=4 to 2 rows and leaves rows 2..3 intact.
    std::vector<u8> linear_src(64 * 8 * 4);
    for (u32 y = 0; y < 8; ++y) {
        std::fill_n(linear_src.data() + y * 64 * 4, 64 * 4, static_cast<u8>(0x10 + y));
    }
    const size_t swizzled_size = Tegra::Texture::CalculateSize(true, 4, 64, 8, 1, 0, 0);
    std::vector<u8> swizzled_src(swizzled_size);
    Tegra::Texture::SwizzleTexture(swizzled_src, linear_src, 4, 64, 8, 1, 0, 0, 1, false);
    std::vector<u8> cpu_dst(4 * 64 * 4, 0x5A);
    Tegra::Texture::UnswizzleSubrect(cpu_dst, swizzled_src, 4, 64, 4, 1, 0, 2, 64, 4, 0, 0,
                                     64 * 4, false);
    CHECK(cpu_dst[0 * 64 * 4] == 0x12);
    CHECK(cpu_dst[1 * 64 * 4] == 0x13);
    CHECK(cpu_dst[2 * 64 * 4] == 0x5A);
    CHECK(cpu_dst[3 * 64 * 4] == 0x5A);

    // Bottom = origin_y (2) + length_y (4) = 6 <= cached height (8), but > operand height (4).
    // Both download and upload must reject acceleration to match CPU fallback clamping.
    Tegra::DMA::ImageCopy oob_copy{.length_x = 64, .length_y = 4};
    Tegra::DMA::BufferOperand oob_buf{
        .pitch = 64 * 4, .width = 64, .height = 4, .address = 0x108000};
    CHECK(Access::CallDmaImageId(*f.cache, op, oob_copy, oob_buf, false) ==
          VideoCommon::NULL_IMAGE_ID);
    CHECK(Access::CallDmaImageId(*f.cache, op, oob_copy, oob_buf, true) ==
          VideoCommon::NULL_IMAGE_ID);
}

TEST_CASE("TextureCache DmaImageId requires compatible effective GOB block layout including mips",
          "[video_core][texture_cache][d24s8_download]") {
    using VideoCore::Surface::PixelFormat;

    SECTION("Cached 64x64 RGBA block.height=2 rejects DMA block.height=0 on download and upload") {
        // Verify guest offset divergence: in block.height=2, texel (16,0) lives at offset 2048
        // while offset 512 holds texel (0,8), which block.height=0 at origin (16,0) selects.
        std::vector<u8> linear(64 * 64 * 4);
        for (u32 y = 0; y < 64; ++y) {
            for (u32 x = 0; x < 64; ++x) {
                const u32 tag = 0xA0000000U | (y << 8) | x;
                std::memcpy(linear.data() + (y * 64 + x) * 4, &tag, sizeof(tag));
            }
        }
        const size_t swizzled_size = Tegra::Texture::CalculateSize(true, 4, 64, 64, 1, 2, 0);
        std::vector<u8> swizzled(swizzled_size);
        Tegra::Texture::SwizzleTexture(swizzled, linear, 4, 64, 64, 1, 2, 0, 1, false);
        u32 word_at_512{};
        u32 word_at_2048{};
        std::memcpy(&word_at_512, swizzled.data() + 512, sizeof(word_at_512));
        std::memcpy(&word_at_2048, swizzled.data() + 2048, sizeof(word_at_2048));
        CHECK(word_at_512 == (0xA0000000U | (8U << 8) | 0U));
        CHECK(word_at_2048 == (0xA0000000U | (0U << 8) | 16U));

        std::vector<u8> cpu_out(16 * 4, 0);
        Tegra::Texture::UnswizzleSubrect(cpu_out, swizzled, 4, 64, 64, 1, 16, 0, 16, 1, 0, 0, 64,
                                         false);
        u32 fallback_first{};
        std::memcpy(&fallback_first, cpu_out.data(), sizeof(fallback_first));
        CHECK(fallback_first == word_at_512);

        Fixture f;
        auto info = MakeInfo();
        info.type = VideoCommon::ImageType::e2D;
        info.format = PixelFormat::A8B8G8R8_UNORM;
        info.size = {64, 64, 1};
        info.block = {0, 2, 0};
        info.resources = {1, 1};
        info.native_tiling = false;

        const auto id = Access::Insert(*f.cache, info, 0x100000, 0x10000);
        REQUIRE(id != VideoCommon::NULL_IMAGE_ID);
        Access::WriteGpu(*f.cache, id, linear);

        Tegra::DMA::ImageOperand bad_op{};
        bad_op.address = 0x100000;
        bad_op.bytes_per_pixel = 4;
        bad_op.remap = Tegra::DMA::RemapKind::Identity;
        bad_op.params.block_size.height.Assign(0);
        bad_op.params.width = 64;
        bad_op.params.height = 64;
        bad_op.params.depth = 1;
        bad_op.params.origin.x.Assign(16);
        bad_op.params.origin.y.Assign(0);
        Tegra::DMA::ImageCopy copy{.length_x = 16, .length_y = 1};
        Tegra::DMA::BufferOperand buf{.pitch = 64, .width = 16, .height = 1, .address = 0x108000};

        // Incompatible block.height=0 must be rejected without arming dma_downloaded.
        CHECK(Access::CallDmaImageId(*f.cache, bad_op, copy, buf, false) ==
              VideoCommon::NULL_IMAGE_ID);
        CHECK_FALSE(Access::IsDmaDownloaded(*f.cache, id));
        CHECK(Access::CallDmaImageId(*f.cache, bad_op, copy, buf, true) ==
              VideoCommon::NULL_IMAGE_ID);

        // Matching block.height=2 arms on first download, accelerates on second, and accelerates uploads.
        auto good_op = bad_op;
        good_op.params.block_size.height.Assign(2);
        CHECK(Access::CallDmaImageId(*f.cache, good_op, copy, buf, false) ==
              VideoCommon::NULL_IMAGE_ID);
        REQUIRE(Access::IsDmaDownloaded(*f.cache, id));
        CHECK(Access::CallDmaImageId(*f.cache, good_op, copy, buf, false) == id);
        CHECK(Access::CallDmaImageId(*f.cache, good_op, copy, buf, true) == id);

        // Even once dma_downloaded is armed, incompatible block.height=0 must still be rejected.
        CHECK(Access::CallDmaImageId(*f.cache, bad_op, copy, buf, false) ==
              VideoCommon::NULL_IMAGE_ID);
    }

    SECTION("Mipmapped cached image accepts valid shrunk mip block layout and rejects mismatched") {
        Fixture f;
        auto info = MakeInfo();
        info.type = VideoCommon::ImageType::e2D;
        info.format = PixelFormat::A8B8G8R8_UNORM;
        info.size = {64, 64, 1};
        info.block = {0, 3, 0};
        info.resources = {3, 1};
        info.native_tiling = false;

        const auto id = Access::Insert(*f.cache, info, 0x100000, 0x10000);
        REQUIRE(id != VideoCommon::NULL_IMAGE_ID);
        auto& image = Access::Image(*f.cache, id);
        Access::WriteGpu(*f.cache, id, std::vector<u8>(image.unswizzled_size_bytes, 0x22));
        const GPUVAddr mip1_addr = 0x100000 + image.mip_level_offsets[1];

        // Mip 1 is 32x32 with effective block.height=2 (shrunk from base block.height=3).
        Tegra::DMA::ImageOperand mip_op{};
        mip_op.address = mip1_addr;
        mip_op.bytes_per_pixel = 4;
        mip_op.remap = Tegra::DMA::RemapKind::Identity;
        mip_op.params.block_size.height.Assign(2);
        mip_op.params.width = 32;
        mip_op.params.height = 32;
        mip_op.params.depth = 1;
        mip_op.params.origin.x.Assign(0);
        mip_op.params.origin.y.Assign(0);
        Tegra::DMA::ImageCopy copy{.length_x = 32, .length_y = 32};
        Tegra::DMA::BufferOperand buf{
            .pitch = 32 * 4, .width = 32, .height = 32, .address = 0x108000};

        CHECK(Access::CallDmaImageId(*f.cache, mip_op, copy, buf, false) ==
              VideoCommon::NULL_IMAGE_ID);
        REQUIRE(Access::IsDmaDownloaded(*f.cache, id));
        CHECK(Access::CallDmaImageId(*f.cache, mip_op, copy, buf, false) == id);
        CHECK(Access::CallDmaImageId(*f.cache, mip_op, copy, buf, true) == id);

        for (u32 bad_bh : {0U, 1U, 3U}) {
            auto bad_mip = mip_op;
            bad_mip.params.block_size.height.Assign(bad_bh);
            CHECK(Access::CallDmaImageId(*f.cache, bad_mip, copy, buf, false) ==
                  VideoCommon::NULL_IMAGE_ID);
            CHECK(Access::CallDmaImageId(*f.cache, bad_mip, copy, buf, true) ==
                  VideoCommon::NULL_IMAGE_ID);
        }
    }
}

TEST_CASE("TextureCache DmaImageId rejects non-packable Vulkan depth-stencil downloads before arming",
          "[video_core][texture_cache][d24s8_download]") {
    using VideoCore::Surface::PixelFormat;

    const auto make_op = [](u32 bpp, Tegra::DMA::RemapKind remap) {
        Tegra::DMA::ImageOperand op{};
        op.address = 0x100000;
        op.bytes_per_pixel = bpp;
        op.remap = remap;
        op.params.block_size.height.Assign(2);
        op.params.width = 64;
        op.params.height = 64;
        op.params.depth = 1;
        return op;
    };
    const Tegra::DMA::ImageCopy copy{.length_x = 64, .length_y = 64};

    SECTION("D32_FLOAT_S8_UINT Identity download is rejected without arming dma_downloaded") {
        Fixture f;
        auto info = MakeInfo();
        info.type = VideoCommon::ImageType::e2D;
        info.format = PixelFormat::D32_FLOAT_S8_UINT;
        info.size = {64, 64, 1};
        info.block = {0, 2, 0};
        info.resources = {1, 1};
        info.native_tiling = false;
        const auto id = Access::Insert(*f.cache, info, 0x100000, 0x10000);
        REQUIRE(id != VideoCommon::NULL_IMAGE_ID);
        Access::WriteGpu(*f.cache, id, std::vector<u8>(64 * 64 * 8, 0x11));

        const auto op = make_op(8, Tegra::DMA::RemapKind::Identity);
        const Tegra::DMA::BufferOperand buf{
            .pitch = 64 * 8, .width = 64, .height = 64, .address = 0x108000};
        CHECK(Access::CallDmaImageId(*f.cache, op, copy, buf, false) == VideoCommon::NULL_IMAGE_ID);
        CHECK_FALSE(Access::IsDmaDownloaded(*f.cache, id));
        CHECK(Access::CallDmaImageId(*f.cache, op, copy, buf, false) == VideoCommon::NULL_IMAGE_ID);
        CHECK_FALSE(Access::IsDmaDownloaded(*f.cache, id));
    }

    SECTION("MSAA D24_UNORM_S8_UINT Identity download is rejected without arming dma_downloaded") {
        Fixture f;
        auto info = MakeInfo();
        info.type = VideoCommon::ImageType::e2D;
        info.format = PixelFormat::D24_UNORM_S8_UINT;
        info.size = {64, 64, 1};
        info.block = {0, 2, 0};
        info.resources = {1, 1};
        info.num_samples = 4;
        info.native_tiling = false;
        const auto id = Access::Insert(*f.cache, info, 0x100000, 0x10000);
        REQUIRE(id != VideoCommon::NULL_IMAGE_ID);
        Access::WriteGpu(*f.cache, id, std::vector<u8>(64 * 64 * 4, 0x11));

        const auto op = make_op(4, Tegra::DMA::RemapKind::Identity);
        const Tegra::DMA::BufferOperand buf{
            .pitch = 64 * 4, .width = 64, .height = 64, .address = 0x108000};
        CHECK(Access::CallDmaImageId(*f.cache, op, copy, buf, false) == VideoCommon::NULL_IMAGE_ID);
        CHECK_FALSE(Access::IsDmaDownloaded(*f.cache, id));
        CHECK(Access::CallDmaImageId(*f.cache, op, copy, buf, false) == VideoCommon::NULL_IMAGE_ID);
        CHECK_FALSE(Access::IsDmaDownloaded(*f.cache, id));
    }

    SECTION("Non-packable host fallback rejects D24S8 and S8D24 Identity and rotated downloads") {
        for (const auto& [format, rotated] :
             std::array<std::pair<PixelFormat, Tegra::DMA::RemapKind>, 2>{{
                 {PixelFormat::D24_UNORM_S8_UINT, Tegra::DMA::RemapKind::RotateRight1},
                 {PixelFormat::S8_UINT_D24_UNORM, Tegra::DMA::RemapKind::RotateLeft1},
             }}) {
            Fixture f;
            auto info = MakeInfo();
            info.type = VideoCommon::ImageType::e2D;
            info.format = format;
            info.size = {64, 64, 1};
            info.block = {0, 2, 0};
            info.resources = {1, 1};
            info.native_tiling = false;
            const auto id = Access::Insert(*f.cache, info, 0x100000, 0x10000);
            REQUIRE(id != VideoCommon::NULL_IMAGE_ID);
            Access::Image(*f.cache, id).can_pack_depth_stencil = false;
            Access::WriteGpu(*f.cache, id, std::vector<u8>(64 * 64 * 4, 0x11));

            const Tegra::DMA::BufferOperand buf{
                .pitch = 64 * 4, .width = 64, .height = 64, .address = 0x108000};
            for (const auto remap : {Tegra::DMA::RemapKind::Identity, rotated}) {
                const auto op = make_op(4, remap);
                CHECK(Access::CallDmaImageId(*f.cache, op, copy, buf, false) ==
                      VideoCommon::NULL_IMAGE_ID);
                CHECK_FALSE(Access::IsDmaDownloaded(*f.cache, id));
            }
        }
    }

    SECTION("Supported single-sample D24S8/S8D24 and single-aspect depth/color downloads still "
            "accelerate") {
        for (const auto& [format, remap] :
             std::array<std::pair<PixelFormat, Tegra::DMA::RemapKind>, 6>{{
                 {PixelFormat::D24_UNORM_S8_UINT, Tegra::DMA::RemapKind::Identity},
                 {PixelFormat::D24_UNORM_S8_UINT, Tegra::DMA::RemapKind::RotateRight1},
                 {PixelFormat::S8_UINT_D24_UNORM, Tegra::DMA::RemapKind::Identity},
                 {PixelFormat::S8_UINT_D24_UNORM, Tegra::DMA::RemapKind::RotateLeft1},
                 {PixelFormat::D32_FLOAT, Tegra::DMA::RemapKind::Identity},
                 {PixelFormat::A8B8G8R8_UNORM, Tegra::DMA::RemapKind::Identity},
             }}) {
            Fixture f;
            auto info = MakeInfo();
            info.type = VideoCommon::ImageType::e2D;
            info.format = format;
            info.size = {64, 64, 1};
            info.block = {0, 2, 0};
            info.resources = {1, 1};
            info.native_tiling = false;
            const auto id = Access::Insert(*f.cache, info, 0x100000, 0x10000);
            REQUIRE(id != VideoCommon::NULL_IMAGE_ID);
            Access::WriteGpu(*f.cache, id, std::vector<u8>(64 * 64 * 4, 0x11));

            const auto op = make_op(4, remap);
            const Tegra::DMA::BufferOperand buf{
                .pitch = 64 * 4, .width = 64, .height = 64, .address = 0x108000};
            CHECK(Access::CallDmaImageId(*f.cache, op, copy, buf, false) ==
                  VideoCommon::NULL_IMAGE_ID);
            REQUIRE(Access::IsDmaDownloaded(*f.cache, id));
            CHECK(Access::CallDmaImageId(*f.cache, op, copy, buf, false) == id);
        }
    }
}

TEST_CASE("An image with a fragment shader's state for each pixel takes the render targets' scale",
          "[video_core][texture_cache][rescaling]") {
    using namespace Tegra::Texture;
    using VideoCommon::ImageFlagBits;
    using VideoCommon::ImageViewInOut;
    using VideoCommon::NULL_IMAGE_VIEW_ID;
    Fixture f;
    f.runtime.allow_cpu_uploads = true;
    SCOPE_EXIT { g_images_scale = false; };
    g_images_scale = true;

    TICEntry tic{};
    tic.address_low = 0x108000;
    tic.format.Assign(TextureFormat::R32);
    tic.r_type.Assign(ComponentType::UINT);
    tic.g_type.Assign(ComponentType::UINT);
    tic.b_type.Assign(ComponentType::UINT);
    tic.a_type.Assign(ComponentType::UINT);
    tic.texture_type.Assign(TextureType::Texture2D);
    tic.header_version.Assign(TICHeaderVersion::BlockLinear);
    tic.width_minus_one.Assign(63);
    tic.height_minus_1.Assign(7);
    std::memcpy(f.bytes + 0xC000, &tic, sizeof(tic));
    Access::ImageTable(*f.cache).Refresh(0x10C000, 4);

    const auto resolve = [&](auto... views) {
        std::array list{views...};
        f.cache->FillImageViews(list, false, true);
        REQUIRE(list[0].id != NULL_IMAGE_VIEW_ID);
        return f.cache->GetImageView(list[0].id).image_id;
    };
    const ImageViewInOut follows{.index = 0, .follow_targets = true, .id = NULL_IMAGE_VIEW_ID};
    const ImageViewInOut written{.index = 0, .blacklist = true, .id = NULL_IMAGE_VIEW_ID};

    const auto id = resolve(follows);
    auto& image = Access::Image(*f.cache, id);
    const auto scaled = [&] { return True(image.flags & ImageFlagBits::Rescaled); };
    CHECK_FALSE(scaled());

    // An image that can't be scaled keeps its size.
    Access::SetRescaling(*f.cache, true);
    CHECK(resolve(follows) == id);
    CHECK_FALSE(scaled());

    image.info.rescaleable = true;
    CHECK(resolve(follows) == id);
    CHECK(scaled());

    // Another shader that writes it at the guest's positions, also in the same draw
    CHECK(resolve(written) == id);
    CHECK_FALSE(scaled());
    CHECK(resolve(follows, written) == id);
    CHECK_FALSE(scaled());

    CHECK(resolve(follows) == id);
    CHECK(scaled());
    Access::SetRescaling(*f.cache, false);
    CHECK(resolve(follows) == id);
    CHECK_FALSE(scaled());
}

TEST_CASE("Every image with a fragment shader's state for each pixel follows the targets' scale",
          "[video_core][texture_cache][rescaling]") {
    using namespace Tegra::Texture;
    using VideoCommon::ImageFlagBits;
    using VideoCommon::ImageViewInOut;
    using VideoCommon::NULL_IMAGE_VIEW_ID;
    constexpr u32 NumImages = 6;
    Fixture f;
    f.runtime.allow_cpu_uploads = true;
    SCOPE_EXIT { g_images_scale = false; };
    g_images_scale = true;

    std::array<ImageViewInOut, NumImages> views{};
    for (u32 index = 0; index < NumImages; ++index) {
        TICEntry tic{};
        tic.address_low = 0x102000 + index * 0x1000;
        tic.format.Assign(TextureFormat::R32);
        tic.r_type.Assign(ComponentType::UINT);
        tic.g_type.Assign(ComponentType::UINT);
        tic.b_type.Assign(ComponentType::UINT);
        tic.a_type.Assign(ComponentType::UINT);
        tic.texture_type.Assign(TextureType::Texture2D);
        tic.header_version.Assign(TICHeaderVersion::BlockLinear);
        tic.width_minus_one.Assign(63);
        tic.height_minus_1.Assign(7);
        std::memcpy(f.bytes + 0xC000 + index * sizeof(tic), &tic, sizeof(tic));
        views[index] = {.index = index, .follow_targets = true, .id = NULL_IMAGE_VIEW_ID};
    }
    Access::ImageTable(*f.cache).Refresh(0x10C000, NumImages - 1);

    const auto image_of = [&](const ImageViewInOut& view) -> auto& {
        REQUIRE(view.id != NULL_IMAGE_VIEW_ID);
        return Access::Image(*f.cache, f.cache->GetImageView(view.id).image_id);
    };
    const auto count_scaled = [&] {
        return std::ranges::count_if(views, [&](const ImageViewInOut& view) {
            return True(image_of(view).flags & ImageFlagBits::Rescaled);
        });
    };
    f.cache->FillImageViews(views, false, true);
    for (const ImageViewInOut& view : views) {
        image_of(view).info.rescaleable = true;
    }
    Access::SetRescaling(*f.cache, true);
    f.cache->FillImageViews(views, false, true);
    CHECK(count_scaled() == NumImages);
    Access::SetRescaling(*f.cache, false);
    f.cache->FillImageViews(views, false, true);
    CHECK(count_scaled() == 0);
}

TEST_CASE("A scaled image sampled while the targets are unscaled still reports its scale",
          "[video_core][texture_cache][rescaling]") {
    Fixture f;
    f.runtime.allow_cpu_uploads = true;
    SCOPE_EXIT { g_images_scale = false; };
    g_images_scale = true;
    const auto id = Access::Insert(*f.cache, MakeInfo(), 0x100000, 0x10000);
    const auto view = Access::View(*f.cache, id);
    auto& image = Access::Image(*f.cache, id);
    const auto reports_scale = [&] {
        return f.cache->IsRescaling(f.cache->GetImageView(view));
    };
    for (const bool targets_scaled : {false, true}) {
        Access::SetRescaling(*f.cache, targets_scaled);
        REQUIRE(image.ScaleUp());
        CHECK(reports_scale());
        REQUIRE(image.ScaleDown());
        CHECK_FALSE(reports_scale());
    }
}

namespace {

/// Resolution scaling at 2x, with images that take part in it.
struct DoubleResolution {
    DoubleResolution() {
        Settings::values.resolution_info = {
            .up_scale = 2, .up_factor = 2.0f, .down_factor = 0.5f, .active = true};
        g_images_scale = true;
    }
    ~DoubleResolution() {
        Settings::values.resolution_info = previous;
        g_images_scale = false;
    }
    const Settings::ResolutionScalingInfo previous = Settings::values.resolution_info;
};

VideoCommon::ImageInfo MakeScalableInfo() {
    auto info = MakeInfo();
    info.rescaleable = true;
    return info;
}

bool IsScaled(const TestImage& image) {
    return True(image.flags & VideoCommon::ImageFlagBits::Rescaled);
}

} // namespace

TEST_CASE("Texture memory traces count only retained images and their allocated copies",
          "[video_core][texture_cache][image_trace]") {
    const DoubleResolution scaling;
    Fixture f;
    auto& cache = *f.cache;
    CHECK(Access::TraceImageSizes(cache).empty());
    const auto info = MakeScalableInfo();
    const auto first = Access::Insert(cache, info, 0x100000, 0x10000);
    const auto second = Access::Insert(cache, info, 0x104000, 0x14000);
    constexpr u64 bytes = 64 * 64 * 4;
    CHECK(Access::TraceImageSizes(cache) == std::vector<u64>{bytes, bytes});
    auto& target = Access::Image(cache, second);
    target.has_scaled = true;
    CHECK_FALSE(IsScaled(target));
    CHECK(Access::TraceImageSizes(cache) == std::vector<u64>{bytes, 5 * bytes});
    Access::Image(cache, first).flags |= VideoCommon::ImageFlagBits::Unbacked;
    CHECK(Access::TraceImageSizes(cache) == std::vector<u64>{0, 5 * bytes});
}

TEST_CASE("Aliases stay at one scale when the scaled copy of one gets no memory",
          "[video_core][texture_cache][rescaling]") {
    const DoubleResolution scaling;
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_cpu_uploads = true;
    f.runtime.image_copies.emplace();
    const auto image = Access::Insert(cache, MakeScalableInfo(), 0x100000, 0x10000);
    const auto alias = Access::Insert(cache, MakeScalableInfo(), 0x104000, 0x14000);
    const auto other = Access::Insert(cache, MakeScalableInfo(), 0x108000, 0x18000);
    Access::PrepareRead(cache, image);
    Access::PrepareRead(cache, alias);
    Access::PrepareRead(cache, other);
    Access::Alias(cache, image, alias);
    Access::Alias(cache, image, other);
    // Every image has cached that it can scale.
    for (const auto id : {image, alias, other}) {
        REQUIRE(Access::CanRescale(cache, id));
    }
    const auto refused = GENERATE_COPY(values({image, alias}));
    CAPTURE(refused == image);
    f.runtime.refuses_scaled_copy = [&](const VideoCommon::ImageBase& base) {
        return &base == &Access::Image(cache, refused);
    };
    REQUIRE(Access::ScaleUp(cache, other));
    REQUIRE(Access::ScaleUp(cache, refused == image ? alias : image));

    for (u32 frame = 1; frame <= 3; ++frame) {
        CAPTURE(frame);
        // `other` is copied first, at the larger size when it's `alias` that is refused.
        Access::MarkWritten(cache, other);
        Access::MarkWritten(cache, alias);
        Access::PrepareRead(cache, image);
        CHECK(f.runtime.image_copies->size() == frame * 2);
        CHECK_FALSE(IsScaled(Access::Image(cache, image)));
        CHECK_FALSE(IsScaled(Access::Image(cache, alias)));
        CHECK(f.runtime.refused_scaled_copies == 1);
    }
    for (const auto id : {image, alias, other}) {
        CHECK_FALSE(IsScaled(Access::Image(cache, id)));
        CHECK_FALSE(Access::CanRescale(cache, id));
    }
}

TEST_CASE("A chain of aliases stays at one scale when the scaled copy at its end gets no memory",
          "[video_core][texture_cache][rescaling]") {
    const DoubleResolution scaling;
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_cpu_uploads = true;
    f.runtime.image_copies.emplace();
    const auto first = Access::Insert(cache, MakeScalableInfo(), 0x100000, 0x10000);
    const auto middle = Access::Insert(cache, MakeScalableInfo(), 0x104000, 0x14000);
    const auto last = Access::Insert(cache, MakeScalableInfo(), 0x108000, 0x18000);
    for (const auto id : {first, middle, last}) {
        Access::PrepareRead(cache, id);
    }
    Access::Alias(cache, first, middle);
    Access::Alias(cache, middle, last);
    REQUIRE(Access::CanRescale(cache, first));
    f.runtime.refuses_scaled_copy = [&](const VideoCommon::ImageBase& base) {
        return &base == &Access::Image(cache, last);
    };
    REQUIRE(Access::ScaleUp(cache, first));
    REQUIRE(Access::ScaleUp(cache, middle));
    // The middle one takes the contents of the last, or the other way around
    const bool last_is_read = GENERATE(false, true);
    CAPTURE(last_is_read);
    for (u32 frame = 1; frame <= 4; ++frame) {
        CAPTURE(frame);
        Access::MarkWritten(cache, last_is_read ? middle : last);
        Access::PrepareRead(cache, last_is_read ? last : middle);
        CHECK_FALSE(IsScaled(Access::Image(cache, middle)));
        Access::MarkWritten(cache, middle);
        Access::PrepareRead(cache, first);
        for (const auto id : {first, middle, last}) {
            CHECK_FALSE(IsScaled(Access::Image(cache, id)));
            CHECK_FALSE(Access::CanRescale(cache, id));
        }
        CHECK(f.runtime.refused_scaled_copies == 1);
    }
    for (const auto id : {first, middle}) {
        CHECK(Access::Image(cache, id).scale_ups == 1);
        CHECK(Access::Image(cache, id).scale_downs == 1);
    }
}

TEST_CASE("Aliases can scale again from the frame after every image that was refused is gone",
          "[video_core][texture_cache][rescaling]") {
    const DoubleResolution scaling;
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_cpu_uploads = true;
    f.runtime.image_copies.emplace();
    const auto first = Access::Insert(cache, MakeScalableInfo(), 0x100000, 0x10000);
    const auto middle = Access::Insert(cache, MakeScalableInfo(), 0x104000, 0x14000);
    const auto refused = Access::Insert(cache, MakeScalableInfo(), 0x108000, 0x18000);
    const auto also_refused = Access::Insert(cache, MakeScalableInfo(), 0x10c000, 0x1c000);
    for (const auto id : {first, middle, refused, also_refused}) {
        Access::PrepareRead(cache, id);
    }
    f.runtime.refuses_scaled_copy = [&](const VideoCommon::ImageBase& base) {
        return base.gpu_addr >= 0x108000;
    };
    REQUIRE_FALSE(Access::ScaleUp(cache, refused));
    REQUIRE_FALSE(Access::ScaleUp(cache, also_refused));
    Access::Alias(cache, first, middle);
    // Both cache that they can scale
    REQUIRE(Access::CanRescale(cache, first));
    REQUIRE(Access::CanRescale(cache, middle));
    Access::Alias(cache, middle, refused);
    Access::Alias(cache, middle, also_refused);
    CHECK_FALSE(Access::CanRescale(cache, first));
    Access::Delete(cache, refused);
    cache.TickFrame();
    CHECK_FALSE(Access::CanRescale(cache, first));
    CHECK_FALSE(Access::CanRescale(cache, middle));
    Access::Delete(cache, also_refused);
    // Looked at once, at the end of the frame
    CHECK_FALSE(Access::CanRescale(cache, first));
    cache.TickFrame();
    REQUIRE(Access::ScaleUp(cache, first));
    Access::MarkWritten(cache, middle);
    Access::PrepareRead(cache, first);
    CHECK(IsScaled(Access::Image(cache, first)));
    CHECK(IsScaled(Access::Image(cache, middle)));
}

TEST_CASE("Images that a refusal reached only through a deleted one can scale from the next frame",
          "[video_core][texture_cache][rescaling]") {
    const DoubleResolution scaling;
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_cpu_uploads = true;
    f.runtime.image_copies.emplace();
    const auto kept = Access::Insert(cache, MakeScalableInfo(), 0x100000, 0x10000);
    const auto refused = Access::Insert(cache, MakeScalableInfo(), 0x104000, 0x14000);
    const auto bridge = Access::Insert(cache, MakeScalableInfo(), 0x108000, 0x18000);
    const auto freed = Access::Insert(cache, MakeScalableInfo(), 0x10c000, 0x1c000);
    const auto also_freed = Access::Insert(cache, MakeScalableInfo(), 0x110000, 0x20000);
    for (const auto id : {kept, refused, bridge, freed, also_freed}) {
        Access::PrepareRead(cache, id);
    }
    const bool bridge_refused = GENERATE(false, true);
    const bool ring = GENERATE(false, true);
    CAPTURE(bridge_refused, ring);
    f.runtime.refuses_scaled_copy = [&](const VideoCommon::ImageBase& base) {
        return base.gpu_addr == 0x104000 || (bridge_refused && base.gpu_addr == 0x108000);
    };
    if (bridge_refused) {
        REQUIRE_FALSE(Access::ScaleUp(cache, bridge));
        REQUIRE_FALSE(Access::ScaleUp(cache, refused));
    }
    Access::Alias(cache, kept, refused);
    Access::Alias(cache, refused, bridge);
    Access::Alias(cache, bridge, freed);
    Access::Alias(cache, freed, also_freed);
    if (ring) {
        Access::Alias(cache, also_freed, bridge);
    }
    if (!bridge_refused) {
        REQUIRE_FALSE(Access::ScaleUp(cache, refused));
    }
    for (const auto id : {kept, refused, bridge, freed, also_freed}) {
        REQUIRE(Access::Image(cache, id).RefusesScale());
        CHECK_FALSE(Access::CanRescale(cache, id));
    }
    Access::Delete(cache, bridge);
    cache.TickFrame();
    CHECK(Access::Image(cache, kept).RefusesScale());
    CHECK_FALSE(Access::CanRescale(cache, kept));
    CHECK_FALSE(Access::CanRescale(cache, refused));
    CHECK(Access::CanRescale(cache, freed));
    CHECK(Access::CanRescale(cache, also_freed));
    CHECK(Access::ScaleUp(cache, freed));
}

TEST_CASE("Aliases can scale again after the frame whose collection deleted the refused image",
          "[video_core][texture_cache][rescaling]") {
    const DoubleResolution scaling;
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_cpu_uploads = true;
    f.runtime.image_copies.emplace();
    const auto kept = Access::Insert(cache, MakeScalableInfo(), 0x100000, 0x10000);
    const auto refused = Access::Insert(cache, MakeScalableInfo(), 0x104000, 0x14000);
    for (const auto id : {kept, refused}) {
        Access::RegisterAllocation(cache, id);
        Access::PrepareRead(cache, id);
    }
    f.runtime.refuses_scaled_copy = [&](const VideoCommon::ImageBase& base) {
        return base.gpu_addr == 0x104000;
    };
    Access::Alias(cache, kept, refused);
    REQUIRE_FALSE(Access::ScaleUp(cache, refused));
    REQUIRE_FALSE(Access::CanRescale(cache, kept));
    Access::AdvanceFrames(cache, 1000);
    Access::PrepareRead(cache, kept);
    REQUIRE(Access::ImagesIn(cache, 0x14000, 0x1000) == 1);
    // More than any threshold
    f.runtime.device_memory_usage = u64{1} << 40;
    cache.TickFrame();
    REQUIRE(Access::ImagesIn(cache, 0x14000, 0x1000) == 0);
    CHECK(Access::CanRescale(cache, kept));
}

TEST_CASE("A bound target that a join makes refuse goes back to its own size at the next draw",
          "[video_core][texture_cache][rescaling]") {
    const DoubleResolution scaling;
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_cpu_uploads = true;
    f.runtime.image_copies.emplace();
    auto info = MakeScalableInfo();
    info.native_tiling = true;
    info.layer_stride = VideoCommon::CalculateLayerStride(info);
    info.maybe_unaligned_layer_stride = VideoCommon::CalculateLayerSize(info);
    const u32 stride = info.layer_stride;
    const auto refused = Access::Insert(cache, info, 0x100000, 0x10000);
    const auto layer = Access::Insert(cache, info, 0x100000 + stride, 0x10000 + stride);
    const auto target = Access::Insert(cache, info, 0x10c000, 0x1c000);
    const auto unused = Access::Insert(cache, info, 0x140000, 0x50000);
    // The target last, so that nothing is newer in its aliases.
    for (const auto id : {refused, layer, unused, target}) {
        Access::RegisterAllocation(cache, id);
        Access::WriteGpu(cache, id, {});
    }
    f.runtime.refuses_scaled_copy = [&](const VideoCommon::ImageBase& base) {
        return base.gpu_addr == 0x100000;
    };
    REQUIRE_FALSE(Access::ScaleUp(cache, refused));
    Access::Alias(cache, layer, target);
    Access::Alias(cache, target, unused);
    for (const auto id : {layer, target, unused}) {
        REQUIRE(Access::ScaleUp(cache, id));
    }

    auto& regs = Access::Regs(cache);
    regs.rt_control.count.Assign(1);
    regs.rt_control.target0.Assign(0);
    regs.rt[0].address_low = 0x10c000;
    regs.rt[0].format = Tegra::RenderTargetFormat::A8B8G8R8_UNORM;
    regs.rt[0].width = regs.rt[0].height = 64;
    regs.rt[0].depth.Assign(1);
    regs.surface_clip.width.Assign(64);
    regs.surface_clip.height.Assign(64);
    const auto check_target = [&](bool scaled) {
        const auto& targets = Access::Targets(cache);
        REQUIRE(targets.color_buffer_ids[0]);
        CHECK(cache.GetImageView(targets.color_buffer_ids[0]).image_id == target);
        CHECK(targets.is_rescaled == scaled);
        CHECK(IsScaled(Access::Image(cache, target)) == scaled);
    };
    Access::Draw(cache);
    check_target(true);

    // As below: a smaller image over the two layers becomes an alias of both. The join takes the
    // layer down, and only marks what lies behind it.
    info.size = {60, 60, 1};
    info.resources.layers = 2;
    const auto joined = Access::Join(cache, info, 0x100000, 0x10000);
    REQUIRE(Access::Image(cache, joined).aliased_images.size() == 2);
    REQUIRE(Access::Image(cache, target).RefusesScale());
    REQUIRE(IsScaled(Access::Image(cache, target)));
    CHECK(Access::TargetsDirty(cache));
    cache.UpdateRenderTargets(false);
    check_target(false);

    // Working the refusals out again finds the same ones, which isn't a reason to look at the
    // targets again, although one of the images is still scaled.
    REQUIRE_FALSE(Access::TargetsDirty(cache));
    REQUIRE(IsScaled(Access::Image(cache, unused)));
    Access::StaleRefusals(cache);
    cache.TickFrame();
    CHECK(Access::Image(cache, target).RefusesScale());
    CHECK_FALSE(Access::TargetsDirty(cache));
}

TEST_CASE("Bound targets scale again at the first draw after the image that kept them down is gone",
          "[video_core][texture_cache][rescaling]") {
    const DoubleResolution scaling;
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_cpu_uploads = true;
    f.runtime.image_copies.emplace();
    enum class Bound { Color, Depth, TwoColors };
    const auto bound = GENERATE(Bound::Color, Bound::Depth, Bound::TwoColors);
    // Whether another image that refuses is left, or the target refuses by itself too
    enum class Left { Nothing, OtherAlias, Itself };
    const auto left = GENERATE(Left::Nothing, Left::OtherAlias, Left::Itself);
    CAPTURE(bound, left);
    auto info = MakeScalableInfo();
    info.native_tiling = true;
    const auto refused = Access::Insert(cache, info, 0x108000, 0x18000);
    const auto also_refused = Access::Insert(cache, info, 0x10c000, 0x1c000);
    if (bound == Bound::Depth) {
        info.format = VideoCore::Surface::PixelFormat::D32_FLOAT;
    }
    const auto target = Access::Insert(cache, info, 0x100000, 0x10000);
    const auto second = Access::Insert(cache, info, 0x104000, 0x14000);
    for (const auto id : {refused, also_refused}) {
        Access::PrepareRead(cache, id);
    }
    f.runtime.refuses_scaled_copy = [&](const VideoCommon::ImageBase& base) {
        return base.gpu_addr >= 0x108000;
    };
    auto& regs = Access::Regs(cache);
    regs.surface_clip.width.Assign(64);
    regs.surface_clip.height.Assign(64);
    if (bound == Bound::Depth) {
        regs.zeta_enable = 1;
        regs.zeta.address_low = 0x100000;
        regs.zeta.format = Tegra::DepthFormat::Z32_FLOAT;
        regs.zeta_size.width = regs.zeta_size.height = 64;
        regs.zeta_size.depth.Assign(1);
    } else {
        const u32 count = bound == Bound::TwoColors ? 2 : 1;
        regs.rt_control.count.Assign(count);
        regs.rt_control.target0.Assign(0);
        regs.rt_control.target1.Assign(1);
        for (u32 rt = 0; rt < count; ++rt) {
            regs.rt[rt].address_low = 0x100000 + rt * 0x4000;
            regs.rt[rt].format = Tegra::RenderTargetFormat::A8B8G8R8_UNORM;
            regs.rt[rt].width = regs.rt[rt].height = 64;
            regs.rt[rt].depth.Assign(1);
        }
    }
    const auto check_targets = [&](bool scaled) {
        const auto& targets = Access::Targets(cache);
        const auto check = [&](VideoCommon::ImageViewId view, VideoCommon::ImageId id) {
            REQUIRE(view);
            CHECK(cache.GetImageView(view).image_id == id);
            CHECK(IsScaled(Access::Image(cache, id)) == scaled);
        };
        check(bound == Bound::Depth ? targets.depth_buffer_id : targets.color_buffer_ids[0],
              target);
        if (bound == Bound::TwoColors) {
            check(targets.color_buffer_ids[1], second);
        }
        CHECK(targets.is_rescaled == scaled);
    };
    // Colour targets alone have to be drawn to in two frames first.
    Access::Draw(cache);
    cache.TickFrame();
    Access::Draw(cache);
    check_targets(true);

    REQUIRE_FALSE(Access::ScaleUp(cache, refused));
    Access::Alias(cache, target, refused);
    if (left == Left::OtherAlias) {
        REQUIRE_FALSE(Access::ScaleUp(cache, also_refused));
        Access::Alias(cache, target, also_refused);
    }
    cache.UpdateRenderTargets(false);
    check_targets(false);
    if (left == Left::Itself) {
        Access::Image(cache, target).scale_refused = true;
    }
    cache.TickFrame();
    cache.UpdateRenderTargets(false);
    check_targets(false);
    REQUIRE_FALSE(Access::TargetsDirty(cache));

    const bool fast_draw = VideoCommon::Nx2FastDraw::Enabled();
    VideoCommon::Nx2FastDraw::SetEnabledForTest(true);
    SCOPE_EXIT {
        VideoCommon::Nx2FastDraw::SetEnabledForTest(fast_draw);
    };
    Access::Delete(cache, refused);
    REQUIRE_FALSE(Access::TargetsDirty(cache));
    const u64 fast_draws = VideoCommon::Nx2FastDraw::Serial();
    const auto engine_flags = Access::EngineFlags(cache);
    cache.TickFrame();
    const bool lifted = left == Left::Nothing;
    CHECK(Access::TargetsDirty(cache) == lifted);
    CHECK((VideoCommon::Nx2FastDraw::Serial() != fast_draws) == lifted);
    // Another thread may be writing them while a frame ends.
    CHECK(Access::EngineFlags(cache) == engine_flags);
    // The registers of the targets don't change.
    const u32 scale_ups = Access::Image(cache, target).scale_ups;
    const u32 scale_downs = Access::Image(cache, target).scale_downs;
    for (u32 frame = 1; frame <= 4; ++frame) {
        CAPTURE(frame);
        cache.UpdateRenderTargets(false);
        check_targets(lifted);
        cache.TickFrame();
        CHECK_FALSE(Access::TargetsDirty(cache));
    }
    CHECK(Access::Image(cache, target).scale_ups == scale_ups + (lifted ? 1 : 0));
    CHECK(Access::Image(cache, target).scale_downs == scale_downs);
}

TEST_CASE("An image joined only to images that refuse to scale refuses too",
          "[video_core][texture_cache][rescaling]") {
    const DoubleResolution scaling;
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_cpu_uploads = true;
    f.runtime.image_copies.emplace();
    auto info = MakeScalableInfo();
    info.layer_stride = VideoCommon::CalculateLayerStride(info);
    info.maybe_unaligned_layer_stride = VideoCommon::CalculateLayerSize(info);
    f.runtime.refuses_scaled_copy = [](const VideoCommon::ImageBase&) { return true; };
    for (u32 i = 0; i < 2; ++i) {
        const u32 offset = i * info.layer_stride;
        const auto layer = Access::Insert(cache, info, 0x100000 + offset, 0x10000 + offset);
        Access::RegisterAllocation(cache, layer);
        Access::WriteGpu(cache, layer, {});
        REQUIRE_FALSE(Access::ScaleUp(cache, layer));
    }
    // As below: it becomes an alias of both layers
    info.size = {60, 60, 1};
    info.resources.layers = 2;
    const auto joined = Access::Join(cache, info, 0x100000, 0x10000);
    REQUIRE(Access::Image(cache, joined).aliased_images.size() == 2);
    CHECK(Access::Image(cache, joined).RefusesScale());
}

TEST_CASE("Images joined to one that was refused before go back to their own size once",
          "[video_core][texture_cache][rescaling]") {
    const DoubleResolution scaling;
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_cpu_uploads = true;
    f.runtime.image_copies.emplace();
    auto info = MakeScalableInfo();
    info.layer_stride = VideoCommon::CalculateLayerStride(info);
    info.maybe_unaligned_layer_stride = VideoCommon::CalculateLayerSize(info);
    const u32 stride = info.layer_stride;
    const auto refused = Access::Insert(cache, info, 0x100000, 0x10000);
    const auto layer = Access::Insert(cache, info, 0x100000 + stride, 0x10000 + stride);
    const auto last = Access::Insert(cache, info, 0x140000, 0x50000);
    const auto apart = Access::Insert(cache, info, 0x180000, 0x90000);
    for (const auto id : {refused, layer, last, apart}) {
        Access::RegisterAllocation(cache, id);
        Access::WriteGpu(cache, id, {});
    }
    f.runtime.refuses_scaled_copy = [&](const VideoCommon::ImageBase& base) {
        return &base == &Access::Image(cache, refused);
    };
    REQUIRE_FALSE(Access::ScaleUp(cache, refused));
    Access::Alias(cache, layer, last);
    for (const auto id : {layer, last, apart}) {
        REQUIRE(Access::ScaleUp(cache, id));
    }
    // A smaller image over the two layers can't take their place: it becomes an alias of both
    info.size = {60, 60, 1};
    info.resources.layers = 2;
    const auto joined = Access::Join(cache, info, 0x100000, 0x10000);
    REQUIRE(Access::Image(cache, joined).aliased_images.size() == 2);
    const bool reads_layer_first = GENERATE(true, false);
    CAPTURE(reads_layer_first);
    for (u32 frame = 1; frame <= 4; ++frame) {
        CAPTURE(frame);
        Access::MarkWritten(cache, layer);
        Access::PrepareRead(cache, reads_layer_first ? last : joined);
        Access::PrepareRead(cache, reads_layer_first ? joined : last);
        for (const auto id : {refused, layer, last, joined}) {
            CHECK_FALSE(IsScaled(Access::Image(cache, id)));
            CHECK_FALSE(Access::CanRescale(cache, id));
        }
        CHECK(f.runtime.refused_scaled_copies == 1);
    }
    for (const auto id : {layer, last}) {
        CHECK(Access::Image(cache, id).scale_ups == 1);
        CHECK(Access::Image(cache, id).scale_downs == 1);
    }
    CHECK(Access::Image(cache, joined).scale_ups == 0);
    CHECK(IsScaled(Access::Image(cache, apart)));
    CHECK(Access::CanRescale(cache, apart));
}

TEST_CASE("Aliases that get memory for their scaled copies are copied at the larger size",
          "[video_core][texture_cache][rescaling]") {
    const DoubleResolution scaling;
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_cpu_uploads = true;
    f.runtime.image_copies.emplace();
    const auto image = Access::Insert(cache, MakeScalableInfo(), 0x100000, 0x10000);
    const auto alias = Access::Insert(cache, MakeScalableInfo(), 0x104000, 0x14000);
    Access::PrepareRead(cache, image);
    Access::PrepareRead(cache, alias);
    Access::Alias(cache, image, alias);
    REQUIRE(Access::ScaleUp(cache, image));
    Access::MarkWritten(cache, alias);
    Access::PrepareRead(cache, image);
    CHECK(IsScaled(Access::Image(cache, image)));
    CHECK(IsScaled(Access::Image(cache, alias)));
    REQUIRE(f.runtime.image_copies->size() == 1);
    CHECK(f.runtime.image_copies->front().extent == VideoCommon::Extent3D{128, 128, 1});
}

TEST_CASE("A descriptor whose first read rescales its image samples the image's new scale",
          "[video_core][texture_cache][rescaling]") {
    using namespace Tegra::Texture;
    using VideoCommon::ImageViewInOut;
    const DoubleResolution scaling;
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_cpu_uploads = true;
    f.runtime.image_copies.emplace();
    TICEntry tic{};
    tic.address_low = 0x102000;
    tic.format.Assign(TextureFormat::R32);
    tic.r_type.Assign(ComponentType::UINT);
    tic.g_type.Assign(ComponentType::UINT);
    tic.b_type.Assign(ComponentType::UINT);
    tic.a_type.Assign(ComponentType::UINT);
    tic.texture_type.Assign(TextureType::Texture2D);
    tic.header_version.Assign(TICHeaderVersion::BlockLinear);
    tic.width_minus_one.Assign(63);
    tic.height_minus_1.Assign(7);
    // Two descriptors of one image.
    for (u32 index = 0; index < 2; ++index) {
        std::memcpy(f.bytes + 0xC000 + index * sizeof(tic), &tic, sizeof(tic));
    }
    Access::ImageTable(cache).Refresh(0x10C000, 1);

    const auto read = [&](u32 index) {
        std::array views{ImageViewInOut{.index = index}};
        cache.FillImageViews(views, false, false);
        return views[0].id;
    };
    const auto id = cache.GetImageView(read(0)).image_id;
    Access::Image(cache, id).info.rescaleable = true;

    // A render target over the same memory is drawn at the larger size.
    const auto target = Access::Insert(cache, MakeScalableInfo(), 0x104000, 0x14000);
    Access::PrepareRead(cache, target);
    Access::Alias(cache, id, target);
    REQUIRE(Access::ScaleUp(cache, target));
    Access::MarkWritten(cache, target);

    const auto& image = Access::Image(cache, id);
    // The second descriptor's first read copies it, which scales the image up.
    for (u32 pass = 0; pass < 2; ++pass) {
        CAPTURE(pass);
        for (const u32 index : {1U, 0U}) {
            CAPTURE(index);
            const auto view = read(index);
            CHECK(IsScaled(image));
            CHECK(std::ranges::find(image.image_view_ids, view) != image.image_view_ids.end());
        }
    }
}

TEST_CASE("An image made over others is copied at one scale when a scaled copy gets no memory",
          "[video_core][texture_cache][rescaling]") {
    const DoubleResolution scaling;
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_cpu_uploads = true;
    f.runtime.image_copies.emplace();
    auto info = MakeScalableInfo();
    info.layer_stride = VideoCommon::CalculateLayerStride(info);
    info.maybe_unaligned_layer_stride = VideoCommon::CalculateLayerSize(info);
    const u32 stride = info.layer_stride;
    std::array<VideoCommon::ImageId, 2> layers{};
    for (u32 i = 0; i < 2; ++i) {
        layers[i] = Access::Insert(cache, info, 0x100000 + i * stride, 0x10000 + i * stride);
        Access::RegisterAllocation(cache, layers[i]);
        Access::WriteGpu(cache, layers[i], {});
    }
    REQUIRE(Access::ScaleUp(cache, layers[0]));

    enum class Refused { Nothing, Overlap, NewImage };
    const auto refused = GENERATE(Refused::Nothing, Refused::Overlap, Refused::NewImage);
    CAPTURE(refused);
    f.runtime.refuses_scaled_copy = [&](const VideoCommon::ImageBase& image) {
        return image.info.resources.layers == 2 ? refused == Refused::NewImage
                                                : refused == Refused::Overlap;
    };
    info.resources.layers = 2;
    const auto made = Access::Join(cache, info, 0x100000, 0x10000);
    REQUIRE(made);
    const bool scaled = refused == Refused::Nothing;
    CHECK(IsScaled(Access::Image(cache, made)) == scaled);
    const u32 size = scaled ? 128 : 64;
    REQUIRE(f.runtime.image_copies->size() == 2);
    for (const auto& copy : *f.runtime.image_copies) {
        CHECK(copy.extent == VideoCommon::Extent3D{size, size, 1});
    }
}

TEST_CASE("Render targets stay at one scale when a target's alias gets no memory for its copy",
          "[video_core][texture_cache][rescaling]") {
    const DoubleResolution scaling;
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_cpu_uploads = true;
    f.runtime.image_copies.emplace();
    constexpr GPUVAddr color_addr = 0x100000;
    constexpr GPUVAddr depth_addr = 0x104000;
    auto color_info = MakeScalableInfo();
    color_info.native_tiling = true;
    auto depth_info = color_info;
    depth_info.format = VideoCore::Surface::PixelFormat::D32_FLOAT;
    const auto color = Access::Insert(cache, color_info, color_addr, 0x10000);
    const auto depth = Access::Insert(cache, depth_info, depth_addr, 0x14000);
    const auto alias = Access::Insert(cache, color_info, 0x108000, 0x18000);

    auto& regs = Access::Regs(cache);
    regs.rt_control.count.Assign(1);
    regs.rt_control.target0.Assign(0);
    regs.rt[0].address_low = static_cast<u32>(color_addr);
    regs.rt[0].format = Tegra::RenderTargetFormat::A8B8G8R8_UNORM;
    regs.rt[0].width = regs.rt[0].height = 64;
    regs.rt[0].depth.Assign(1);
    regs.zeta_enable = 1;
    regs.zeta.address_low = static_cast<u32>(depth_addr);
    regs.zeta.format = Tegra::DepthFormat::Z32_FLOAT;
    regs.zeta_size.width = regs.zeta_size.height = 64;
    regs.zeta_size.depth.Assign(1);
    regs.surface_clip.width.Assign(64);
    regs.surface_clip.height.Assign(64);

    const auto check_targets = [&](bool scaled) {
        const auto& targets = Access::Targets(cache);
        CHECK(targets.is_rescaled == scaled);
        const u32 size = scaled ? 128 : 64;
        CHECK(targets.size == VideoCommon::Extent2D{size, size});
        REQUIRE(targets.color_buffer_ids[0]);
        REQUIRE(targets.depth_buffer_id);
        CHECK(cache.GetImageView(targets.color_buffer_ids[0]).image_id == color);
        CHECK(cache.GetImageView(targets.depth_buffer_id).image_id == depth);
        CHECK(IsScaled(Access::Image(cache, color)) == scaled);
        CHECK(IsScaled(Access::Image(cache, depth)) == scaled);
    };
    Access::Draw(cache);
    check_targets(true);

    // The colour target takes over the newer contents of an alias that can't follow its scale.
    f.runtime.refuses_scaled_copy = [&](const VideoCommon::ImageBase& base) {
        return &base == &Access::Image(cache, alias);
    };
    Access::PrepareRead(cache, alias);
    // It was refused before it became an alias, or since, or is when the target takes over its
    // contents.
    enum class Refused { BeforeAlias, AsAlias, AtTheDraw };
    const auto refused = GENERATE(Refused::BeforeAlias, Refused::AsAlias, Refused::AtTheDraw);
    CAPTURE(refused);
    if (refused == Refused::BeforeAlias) {
        REQUIRE_FALSE(Access::ScaleUp(cache, alias));
    }
    Access::Alias(cache, color, alias);
    if (refused == Refused::AsAlias) {
        const bool fast_draw = VideoCommon::Nx2FastDraw::Enabled();
        VideoCommon::Nx2FastDraw::SetEnabledForTest(true);
        SCOPE_EXIT {
            VideoCommon::Nx2FastDraw::SetEnabledForTest(fast_draw);
        };
        const u64 fast_draws = VideoCommon::Nx2FastDraw::Serial();
        REQUIRE_FALSE(Access::ScaleUp(cache, alias));
        // The next draw can't take the short way, which keeps the targets.
        CHECK(VideoCommon::Nx2FastDraw::Serial() != fast_draws);
    }
    const bool looked_up = GENERATE(true, false);
    CAPTURE(looked_up);
    // Without newer contents in the alias, the draw doesn't look at it.
    const bool alias_written = GENERATE(true, false);
    CAPTURE(alias_written);
    if (!alias_written && refused == Refused::AtTheDraw) {
        // Nothing asks for the alias's copy, so nothing is refused.
        Access::Draw(cache);
        check_targets(true);
        CHECK(f.runtime.refused_scaled_copies == 0);
        return;
    }
    for (u32 draw = 1; draw <= 3; ++draw) {
        CAPTURE(draw);
        if (alias_written) {
            Access::MarkWritten(cache, alias);
        }
        if (looked_up) {
            Access::Draw(cache);
        } else {
            cache.UpdateRenderTargets(false);
        }
        check_targets(false);
        CHECK(f.runtime.image_copies->size() == (alias_written ? draw : 0));
        CHECK(f.runtime.refused_scaled_copies == 1);
    }
}

TEST_CASE("A texture of a multisampled target's samples gets what each frame drew",
          "[video_core][texture_cache][msaa_alias]") {
    using namespace VideoCommon;
    // Minecraft for Nintendo Switch 1.26.70 draws its last pass with two samples into a target
    // whose height is padded to whole blocks, then samples it at its own height without them.
    constexpr GPUVAddr gpu_addr = 0x4000000;
    constexpr DAddr cpu_addr = 0x10000;
    constexpr u32 size = 3840 * 1152 * 4;
    Fixture f{size};
    f.memory->Map(gpu_addr, cpu_addr, size, Tegra::PTEKind::PITCH, true);
    auto& cache = *f.cache;
    f.runtime.allow_cpu_uploads = true;
    f.runtime.msaa_copies.emplace();

    auto& regs = Access::Regs(cache);
    regs.rt_control.count.Assign(1);
    regs.rt_control.target0.Assign(0);
    regs.rt[0].address_low = static_cast<u32>(gpu_addr);
    regs.rt[0].format = Tegra::RenderTargetFormat::A8B8G8R8_UNORM;
    regs.rt[0].width = 3840;
    regs.rt[0].height = 1152;
    regs.rt[0].tile_mode.block_height.Assign(4);
    regs.rt[0].depth.Assign(1);
    regs.rt[0].array_pitch = size / 4;
    regs.surface_clip.width.Assign(1920);
    regs.surface_clip.height.Assign(1080);
    regs.anti_alias_samples_mode = Tegra::Texture::MsaaMode::Msaa2x1_D3D;

    ImageInfo texture = MakeInfo();
    texture.size = {3840, 1080, 1};
    texture.block = {0, 4, 0};
    texture.layer_stride = CalculateLayerStride(texture);
    texture.maybe_unaligned_layer_stride = CalculateLayerSize(texture);

    ImageId target{};
    ImageId sampled{};
    for (u32 frame = 1; frame <= 3; ++frame) {
        CAPTURE(frame);
        Access::Draw(cache);
        const auto view = Access::Targets(cache).color_buffer_ids[0];
        REQUIRE(view);
        const ImageId drawn = cache.GetImageView(view).image_id;
        CHECK(Access::Image(cache, drawn).info.num_samples == 2);

        bool retry = false;
        const ImageId read = Access::FindOrInsert(cache, texture, gpu_addr, retry);
        REQUIRE(read);
        Access::PrepareRead(cache, read);
        Access::PrepareRead(cache, read);
        CHECK(Access::Image(cache, read).info.num_samples == 1);
        CHECK(Access::Image(cache, read).modification_tick ==
              Access::Image(cache, drawn).modification_tick);
        REQUIRE(f.runtime.msaa_copies->size() == frame);
        const auto& copy = f.runtime.msaa_copies->back();
        CHECK(copy.dst_samples == 1);
        CHECK(copy.src_samples == 2);
        CHECK(copy.extent == Extent3D{3840, 1080, 1});

        // Both stay cached.
        CHECK((frame == 1 || (drawn == target && read == sampled)));
        target = drawn;
        sampled = read;
    }

    // What is written to the texture reaches the target, whose copies count pixels.
    Access::MarkWritten(cache, sampled);
    Access::PrepareWrite(cache, target);
    REQUIRE(f.runtime.msaa_copies->size() == 4);
    const auto& copy = f.runtime.msaa_copies->back();
    CHECK(copy.dst_samples == 2);
    CHECK(copy.src_samples == 1);
    CHECK(copy.extent == Extent3D{1920, 1080, 1});
}

TEST_CASE("A texture the CPU loads over an old multisampled target keeps the load",
          "[video_core][texture_cache][msaa_alias]") {
    using namespace VideoCommon;
    constexpr GPUVAddr gpu_addr = 0x100000;
    constexpr DAddr cpu_addr = 0x10000;
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_cpu_uploads = true;
    f.runtime.msaa_copies.emplace();
    ImageInfo target_info = MakeInfo();
    target_info.block = {0, 3, 0};
    target_info.num_samples = 2;
    ImageInfo texture_info = target_info;
    texture_info.size.height = 60;
    texture_info.num_samples = 1;
    const ImageId target = Access::Insert(cache, target_info, gpu_addr, cpu_addr);
    Access::RegisterAllocation(cache, target);
    Access::WriteGpu(cache, target, {});
    const ImageId texture = Access::Join(cache, texture_info, gpu_addr, cpu_addr);
    REQUIRE(texture);
    REQUIRE(f.runtime.msaa_copies->size() == 1);

    Access::PrepareWrite(cache, target);
    cache.WriteMemory(cpu_addr, CalculateGuestSizeInBytes(target_info));
    f.runtime.uploaded.clear();
    for (u32 draw = 0; draw < 2; ++draw) {
        Access::PrepareRead(cache, texture);
        CHECK(f.runtime.uploaded.size() == 1);
        CHECK(f.runtime.msaa_copies->size() == 1);
    }

    // The target's next draw is newer than the load.
    Access::PrepareWrite(cache, target);
    Access::PrepareRead(cache, texture);
    CHECK(f.runtime.msaa_copies->size() == 2);
}

TEST_CASE("Only colour images of one format share a multisampled target's samples",
          "[video_core][texture_cache][msaa_alias]") {
    using namespace VideoCommon;
    using VideoCore::Surface::PixelFormat;
    constexpr GPUVAddr gpu_addr = 0x100000;
    constexpr DAddr cpu_addr = 0x10000;
    Fixture f;
    auto& cache = *f.cache;
    f.runtime.allow_cpu_uploads = true;
    f.runtime.msaa_copies.emplace();
    ImageInfo target = MakeInfo();
    target.size = {64, 64, 1};
    target.block = {0, 3, 0};
    target.num_samples = 2;
    ImageInfo texture = target;
    texture.size.height = 60;
    texture.num_samples = 1;
    SECTION("Another format of the same size") {
        texture.format = PixelFormat::R32_FLOAT;
    }
    SECTION("Depth") {
        target.format = texture.format = PixelFormat::D32_FLOAT;
    }
    SECTION("Another number of samples") {
        texture.num_samples = 4;
    }
    SECTION("A part of a pixel's samples") {
        texture.size.width = 63;
    }
    const ImageId drawn = Access::Insert(cache, target, gpu_addr, cpu_addr);
    Access::RegisterAllocation(cache, drawn);
    Access::WriteGpu(cache, drawn, {});
    const ImageId read = Access::Join(cache, texture, gpu_addr, cpu_addr);
    REQUIRE(read);
    CHECK(f.runtime.msaa_copies->empty());
    CHECK(Access::Image(cache, read).aliased_images.empty());
}

TEST_CASE("Render-target history query reflects prior-frame draws and clears on CPU write or delete",
          "[video_core][texture_cache][rt_history]") {
    using namespace VideoCommon;
    constexpr GPUVAddr gpu_addr = 0x200000;
    constexpr DAddr cpu_addr = 0x20000;
    Fixture f;
    auto& cache = *f.cache;

    ImageInfo rt_info = MakeInfo();
    rt_info.size = {128, 64, 1};
    rt_info.block = {0, 0, 0};
    const ImageId rt_id = Access::Insert(cache, rt_info, gpu_addr, cpu_addr);

    Tegra::Engines::Maxwell3D::Regs regs{};
    regs.rt[0].address_high = static_cast<u32>(gpu_addr >> 32);
    regs.rt[0].address_low = static_cast<u32>(gpu_addr);
    regs.rt[0].width = 128;
    regs.rt[0].height = 64;
    regs.rt[0].format = Tegra::RenderTargetFormat::A8B8G8R8_UNORM;
    regs.rt[0].depth.Assign(1);

    // Not written yet.
    CHECK_FALSE(cache.ColorTargetWrittenBeforeThisFrameFromRegs(regs, 0));

    // A draw writes the render target in the current frame: no prior-frame history yet.
    Access::Image(cache, rt_id).flags &= ~ImageFlagBits::CpuModified;
    Access::PrepareRenderTargetWrite(cache, rt_id);
    CHECK_FALSE(cache.ColorTargetWrittenBeforeThisFrameFromRegs(regs, 0));

    // Next frame: now the render target has history from a prior frame.
    cache.TickFrame();
    CHECK(cache.ColorTargetWrittenBeforeThisFrameFromRegs(regs, 0));

    // Wrong dimensions or format do not falsely match.
    auto wrong_size = regs;
    wrong_size.rt[0].width = 256;
    CHECK_FALSE(cache.ColorTargetWrittenBeforeThisFrameFromRegs(wrong_size, 0));
    auto wrong_fmt = regs;
    wrong_fmt.rt[0].format = Tegra::RenderTargetFormat::R32_FLOAT;
    CHECK_FALSE(cache.ColorTargetWrittenBeforeThisFrameFromRegs(wrong_fmt, 0));

    // CPU write clears the history immediately.
    cache.WriteMemory(cpu_addr, CalculateGuestSizeInBytes(rt_info));
    CHECK_FALSE(cache.ColorTargetWrittenBeforeThisFrameFromRegs(regs, 0));

    // Re-draw, advance frame, then delete: delete also clears history.
    Access::Image(cache, rt_id).flags &= ~ImageFlagBits::CpuModified;
    Access::Image(cache, rt_id).first_written_frame = 0;
    Access::PrepareRenderTargetWrite(cache, rt_id);
    cache.TickFrame();
    CHECK(cache.ColorTargetWrittenBeforeThisFrameFromRegs(regs, 0));
    Access::Delete(cache, rt_id);
    CHECK_FALSE(cache.ColorTargetWrittenBeforeThisFrameFromRegs(regs, 0));

    // Depth-only shadow target (including padded-square normalization like OoT's 800x793 -> 793x793).
    constexpr GPUVAddr depth_gpu = 0x400000;
    constexpr DAddr depth_cpu = 0x40000;
    ImageInfo depth_info = MakeInfo();
    depth_info.format = VideoCore::Surface::PixelFormat::D32_FLOAT;
    depth_info.size = {793, 793, 1};
    depth_info.block = {0, 0, 0};
    const ImageId depth_id = Access::Insert(cache, depth_info, depth_gpu, depth_cpu);

    Tegra::Engines::Maxwell3D::Regs depth_regs{};
    depth_regs.zeta_enable = 1;
    depth_regs.zeta.address_high = static_cast<u32>(depth_gpu >> 32);
    depth_regs.zeta.address_low = static_cast<u32>(depth_gpu);
    depth_regs.zeta.format = Tegra::DepthFormat::Z32_FLOAT;
    depth_regs.zeta_size.width = 800;
    depth_regs.zeta_size.height = 793;
    depth_regs.zeta_size.depth.Assign(1);
    depth_regs.surface_clip.x.Assign(0);
    depth_regs.surface_clip.width.Assign(793);

    CHECK_FALSE(cache.DepthTargetWrittenBeforeThisFrameFromRegs(depth_regs));
    Access::Image(cache, depth_id).flags &= ~ImageFlagBits::CpuModified;
    Access::PrepareRenderTargetWrite(cache, depth_id);
    CHECK_FALSE(cache.DepthTargetWrittenBeforeThisFrameFromRegs(depth_regs));
    cache.TickFrame();
    CHECK(cache.DepthTargetWrittenBeforeThisFrameFromRegs(depth_regs));
    Access::Delete(cache, depth_id);
    CHECK_FALSE(cache.DepthTargetWrittenBeforeThisFrameFromRegs(depth_regs));
}
