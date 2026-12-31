// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later


#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <future>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>
#include <variant>
#include <vector>

#include "common/hdr.h"
#include "common/scratch_buffer.h"
#include "video_core/game_frame_size.h"
#include "video_core/nvn_draw_probe.h"
#include "video_core/nx2_debug_control.h"
#include "video_core/nvn/record.h"
#include "video_core/nvn/queue_sync.h"
#include "video_core/nvn/sink.h"
#include "video_core/pathdiff.h"
#include "video_core/upscaler.h"
#include "video_core/renderer_vulkan/nvn/nvn_debug.h"
#include "video_core/renderer_vulkan/nvn/nvn_debug_capture.h"
#include "video_core/renderer_vulkan/nvn/nvn_alias_gpu.h"
#include "video_core/renderer_vulkan/nvn/nvn_astc_gpu.h"
#include "video_core/renderer_vulkan/nvn/nvn_bc_encode.h"
#include "video_core/renderer_vulkan/nvn/nvn_scaled_copy.h"
#include "video_core/renderer_vulkan/nvn/nvn_mesh_indirect.h"
#include "video_core/renderer_vulkan/nvn/nvn_quad_indirect.h"
#include "video_core/renderer_vulkan/nvn/nvn_untile_gpu.h"
#include "video_core/renderer_vulkan/nvn/nvn_vertex_stage_gpu.h"
#include "video_core/renderer_vulkan/nvn/nvn_diag_textures.h"
#include "video_core/renderer_vulkan/nvn/nvn_context.h"
#include "video_core/renderer_vulkan/nvn/nvn_counters.h"
#include "video_core/renderer_vulkan/nvn/nvn_costsplit.h"
#include "video_core/renderer_vulkan/nvn/nvn_cpu_landings.h"
#include "video_core/renderer_vulkan/nvn/nvn_format.h"
#include "video_core/renderer_vulkan/nvn/nvn_gpu_writes.h"
#include "video_core/renderer_vulkan/nvn/nvn_gpu_profile.h"
#include "video_core/renderer_vulkan/nvn/nvn_guest_landing.h"
#include "video_core/renderer_vulkan/nvn/nvn_gpu_dirty.h"
#include "video_core/renderer_vulkan/nvn/nvn_host_import.h"
#include "video_core/renderer_vulkan/nvn/nvn_movie_network.h"
#include "video_core/renderer_vulkan/nvn/nvn_owed_landing.h"
#include "video_core/renderer_vulkan/nvn/nvn_pending_write_index.h"
#include "video_core/renderer_vulkan/nvn/nvn_pool_chunks.h"
#include "video_core/renderer_vulkan/nvn/nvn_pool_mirror.h"
#include "video_core/renderer_vulkan/nvn/nvn_screenshot.h"
#include "video_core/renderer_vulkan/nvn/nvn_rescale.h"
#include "video_core/renderer_vulkan/nvn/nvn_sparse_writes.h"
#include "video_core/renderer_vulkan/nvn/nvn_storage_pressure.h"
#include "video_core/renderer_vulkan/nvn/nvn_target_history.h"
#include "video_core/renderer_vulkan/nvn/nvn_texture_layout.h"
#include "video_core/renderer_vulkan/nvn/nvn_uniform_snapshot.h"
#include "video_core/renderer_vulkan/nvn/nvn_untile_staging.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/buffer_cache/raw_coverage.h"
#include "video_core/renderer_vulkan/vk_raw_coverage.h"

namespace Common {
class HostMemory;
}

namespace Vulkan {
class FSR;
namespace Dlss {
class Loader;
}
}


namespace Vulkan::Nvn {

struct ArenaChunk;
struct ShadowChunk;
class WriteBackMerge;
class SparseBacking;
class SparsePagePool;
struct DrawResources;
struct TextureViews;
class DrawContext;

namespace VC = VideoCommon::Nvn;

namespace PoolFlag {
constexpr u32 CpuNoAccess = 1u << 0;
constexpr u32 CpuUncached = 1u << 1;
constexpr u32 CpuCached = 1u << 2;
constexpr u32 GpuNoAccess = 1u << 3;
constexpr u32 ShaderCode = 1u << 6;
constexpr u32 Compressible = 1u << 7;
constexpr u32 Physical = 1u << 8;
constexpr u32 Virtual = 1u << 9;
}

/// The memory of a pool's sparse buffer, added where the buffer is used and kept until it goes.
struct PoolMemory {
    PoolMemory(const MemoryAllocator& allocator_, u64 size, const VkMemoryRequirements& needs_)
        : allocator{allocator_}, chunks{size}, needs{needs_} {}
    ~PoolMemory() {
        for (const VmaAllocation allocation : allocations) {
            allocator.FreeSparseMemory(allocation);
        }
    }
    PoolMemory(const PoolMemory&) = delete;
    PoolMemory& operator=(const PoolMemory&) = delete;

    const MemoryAllocator& allocator;
    PoolChunks chunks;
    VkMemoryRequirements needs;
    std::vector<VmaAllocation> allocations;
    std::vector<VkSparseMemoryBind> unbound; ///< To bind before the next submission.
};

struct Pool : std::enable_shared_from_this<Pool> {
    enum class Backing {
        None,
        Imported,
        Mirror,
        DeviceLocal,
        Virtual,
    };
    struct VirtualRun {
        u64 size;
        u64 physical_serial;
        u64 physical_offset;
    };

    u64 serial{};
    u64 address{};
    u64 size{};
    u32 flags{};
    Backing backing{Backing::None};
    std::atomic<bool> pending{false};
    std::atomic<bool> released{false};
    bool upload_pending{false};
    std::shared_ptr<ImportedChunk> chunk;
    ImportedBuffer imported;
    std::unique_ptr<PoolMemory> memory; ///< Of a sparse buffer. Goes after the buffer.
    vk::Buffer buffer;
    u8* host{};
    u64 device_address{};
    u64 last_use_seq{0};
    u64 takeover_track{};
    bool takeover_track_tried{false};
    std::mutex dirty_mutex;
    GpuDirtyRanges gpu_dirty;
    std::vector<std::pair<u64, u64>> landed_writebacks;
    std::atomic<bool> has_landed_writebacks{false};
    struct MirrorPage {
        u64 hash{};
        u32 checked{};
        bool valid{};
        bool hash_valid{};
        bool trusted{};
        MirrorHeat heat;
        u32 waits{}; ///< Impl::waits_passed when the page was hashed.
        u64 raw_epoch{};
        /// The last submission in which the GPU wrote it in the guest's memory, not in the copy
        u64 direct_write_seq{};
    };
    static constexpr u64 MIRROR_PAGE = 4096;
    std::vector<MirrorPage> mirror_pages;
    std::vector<u64> mirror_trusted_bits;
    u64 mirror_trusted_count{};
    /// Counts what can make a current page need an upload.
    u32 mirror_stale_gen{};

    void InitMirrorPages(size_t count) {
        ++mirror_stale_gen;
        mirror_pages.assign(count, MirrorPage{});
        mirror_trusted_bits.assign((count + 63) / 64, 0);
        mirror_trusted_count = 0;
    }

    void SetMirrorPageTrusted(size_t index, bool trusted) noexcept {
        MirrorPage& page = mirror_pages[index];
        page.trusted = trusted;
        mirror_stale_gen += trusted ? 0 : 1;
        const bool bit = trusted && page.valid;
        const u64 mask = u64{1} << (index & 63);
        u64& word = mirror_trusted_bits[index >> 6];
        const bool was = (word & mask) != 0;
        if (bit == was) {
            return;
        }
        if (bit) {
            word |= mask;
            ++mirror_trusted_count;
        } else {
            word &= ~mask;
            --mirror_trusted_count;
        }
    }

    void ClearAllMirrorTrusted() noexcept {
        if (mirror_trusted_count == 0) {
            return;
        }
        ++mirror_stale_gen;
        for (size_t w = 0; w < mirror_trusted_bits.size(); ++w) {
            u64 word = mirror_trusted_bits[w];
            mirror_trusted_bits[w] = 0;
            while (word != 0) {
                const unsigned bit = static_cast<unsigned>(std::countr_zero(word));
                mirror_pages[w * 64 + bit].trusted = false;
                word &= word - 1;
            }
        }
        mirror_trusted_count = 0;
    }

    [[nodiscard]] bool MirrorRangeAllTrusted(u64 first, u64 last) const noexcept {
        if (first > last || last >= mirror_pages.size() || mirror_trusted_count == 0) {
            return false;
        }
        if (mirror_trusted_count == mirror_pages.size()) {
            return true;
        }
        const size_t first_word = static_cast<size_t>(first >> 6);
        const size_t last_word = static_cast<size_t>(last >> 6);
        const u64 first_mask = ~u64{0} << (first & 63);
        const u64 last_mask = ~u64{0} >> (63u - (last & 63));
        if (first_word == last_word) {
            const u64 mask = first_mask & last_mask;
            return (mirror_trusted_bits[first_word] & mask) == mask;
        }
        if ((mirror_trusted_bits[first_word] & first_mask) != first_mask) {
            return false;
        }
        for (size_t w = first_word + 1; w < last_word; ++w) {
            if (mirror_trusted_bits[w] != ~u64{0}) {
                return false;
            }
        }
        return (mirror_trusted_bits[last_word] & last_mask) == last_mask;
    }
    u64 mirror_track{};
    /// Where the guest's bytes are in its memory's backing, for pools that the GPU lands.
    std::vector<BackingPages::Range> backing_ranges;
    std::shared_ptr<OwedLanding> owed;
    bool owed_tried{false};
    /// Before the emulator accesses guest memory through host, which goes past the traps.
    void HostAccess(u64 offset, u64 length) const {
        if (owed && owed->Any()) {
            owed->Touch(offset, offset + length, false);
        }
    }
    bool mirror_track_tried{false};
    std::vector<u64> mirror_armed_bits;
    bool raw_written_through{false};
    u64 split_raw_epoch_unaliased_seen{0};
    std::shared_ptr<const std::atomic<u64>> mirror_write_epoch;
    u64 mirror_epoch_clean{};
    std::vector<u32> page_write_gen;
    u32 cpu_write_gen{1};
    u32 raw_write_gen{0};
    std::unique_ptr<PoolMirror> vram_mirror;
    bool vram_mirror_refused{false};
    bool raw_mirror_enabled{false};
    bool raw_mirror_refused{false};
    std::map<u64, VirtualRun> virtual_runs;
    struct SplitRun {
        u64 offset{};
        u64 size{};
        ImportedBuffer imported;
        u64 device_address{};
        Common::HostMemory* pin_memory{};
        const void* pin_host{};
        u64 pin_size{};
    };
    std::vector<SplitRun> split_runs;
    Common::HostMemory* pin_memory{};
    const void* pin_host{};
    u64 pin_size{};
    [[nodiscard]] const SplitRun* FindSplitRun(u64 offset, u64 range_size) const noexcept {
        if (range_size == 0) {
            return nullptr;
        }
        const u64 end = offset + range_size;
        if (end < offset) {
            return nullptr;
        }
        for (const SplitRun& run : split_runs) {
            if (offset >= run.offset && end <= run.offset + run.size) {
                return &run;
            }
        }
        return nullptr;
    }
    [[nodiscard]] bool SharesGuestMemory() const noexcept {
        return backing == Backing::Imported ||
               (backing == Backing::Mirror && !split_runs.empty());
    }
    [[nodiscard]] bool HasPendingMirrorWrite(u64 offset, u64 range_size) {
        if (range_size == 0) {
            return false;
        }
        const u64 end = offset + range_size;
        if (end < offset) {
            return true;
        }
        std::scoped_lock lock{dirty_mutex};
        return gpu_dirty.Overlaps(offset, end);
    }
    u64 split_raw_epoch_seen{};

    [[nodiscard]] VkBuffer Handle() const noexcept {
        return backing == Backing::Imported ? *imported.buffer : *buffer;
    }
    [[nodiscard]] bool IsVirtual() const noexcept {
        return backing == Backing::Virtual;
    }
};

enum class StorageOrigin : u8 {
    None,
    Cpu,
    Gpu,
};

inline constexpr u64 FULL_VERIFY_PRESENTS = 90;
inline constexpr u64 FULL_HASH_BYTES_PER_PRESENT = u64{4} << 20;
inline u64 CheckBackoff(u32 unchanged_checks) {
    return unchanged_checks < 8 ? 0 : (std::min)(u64{1} << (unchanged_checks - 8), u64{30});
}

inline constexpr u64 DEFAULT_STORAGE_CACHE_BUDGET = u64{6} << 30;
inline constexpr u64 DEFAULT_STORAGE_TRIM_AGE_PRESENTS = 0;

[[nodiscard]] inline bool RangesCover(std::span<const std::pair<u64, u64>> ranges, u64 begin,
                                      u64 end) {
    u64 reached = begin;
    for (const auto& [from, to] : ranges) {
        if (reached >= end) {
            break;
        }
        if (from > reached) {
            return false;
        }
        reached = (std::max)(reached, to);
    }
    return reached >= end;
}

struct Storage : std::enable_shared_from_this<Storage> {
    vk::Image image;
    u32 image_gen{0};
    std::weak_ptr<TextureViews> views;
    u64 view_epoch{1};
    HostFormat host;
    VkImageType type{VK_IMAGE_TYPE_2D};
    VkExtent3D extent{};
    VkSampleCountFlagBits samples{VK_SAMPLE_COUNT_1_BIT};
    VkImageAspectFlags aspect{VK_IMAGE_ASPECT_COLOR_BIT};
    u32 levels{1};
    u32 layers{1};
    u64 pool_serial{};
    u64 pool_offset{};
    VkImageLayout current_layout{VK_IMAGE_LAYOUT_UNDEFINED};
    std::shared_ptr<VkImageLayout> flip_layout;
    bool contents_valid{false};
    u32 bindless_tracked_count{0};
    u32 bindless_active_count{0};
    bool bindless_layout_queued{false};

    VkImageCreateFlags create_flags{};
    VkImageUsageFlags usage{};
    bool can_upgrade_storage{false};
    bool pending_unrestricted_formats{false};
    std::array<VkFormat, 2> view_formats{};
    u32 view_format_count{0};
    [[nodiscard]] bool FormatListAllows(VkFormat fmt) const noexcept {
        return view_format_count == 0 || fmt == view_formats[0] ||
               (view_format_count > 1 && fmt == view_formats[1]);
    }
    bool image_failed{false};
    bool device_local{true};
    bool released_superseded{false};
    bool force_upload{false};
    u64 last_used_seq{0};
    u64 last_used_present{0};
    u64 retry_image_present{};
    u64 last_demoted_present{~u64{0}};
    u64 checked_seq{~u64{0}};
    u64 pool_gen_seen{~u64{0}};
    const void* pool_index{};
    u64 pool_index_epoch{0};
    u64 linear_writeback_seq{0};
    std::shared_ptr<SparseBacking> sparse;
    std::shared_ptr<Storage> scaled;
    Storage* scale_owner{};
    Rescale::State scale_state{Rescale::State::Native};

    [[nodiscard]] bool HasNewerTwin() const {
        return Rescale::NativeIsStale(scale_state) && scaled && scaled->image;
    }

    TextureLayoutDesc desc;
    TextureLayout layout;
    u64 vram_bytes{};

    StorageOrigin origin{StorageOrigin::None};
    u32 gpu_levels{0};
    std::vector<u64> gpu_level_hashes;
    [[nodiscard]] bool HasGuestLevels() const {
        return origin == StorageOrigin::Gpu && gpu_levels != 0;
    }
    u64 gpu_write_gen{0};
    u64 sync_gen{0};
    u64 feedback_epoch{0};
    u64 touched_seq{~u64{0}};

    [[nodiscard]] bool InUseAfter(u64 completed) const {
        return last_used_seq > completed || (touched_seq != ~u64{0} && touched_seq > completed);
    }
    u64 guest_hash{0};
    u64 sample_hash{0};
    bool coherency_unhashed{false};
    u64 gpu_guest_sig{0};
    bool gpu_guest_sig_valid{false};
    bool gpu_takeover_armed{false};
    u32 unchanged_checks{0};
    u64 next_check_tick{0};
    u64 next_full_tick{0};
    bool force_check{false};
    bool watch_valid{false};
    bool dynamic{false};
    u64 cpu_trusted_pool{0};
    u32 cpu_trusted_gen{0};
    u64 cpu_probe_epoch{0};
    u32 cpu_full_gen{0};
    std::vector<u64> page_hashes;
    bool wants_page_hashes{false};
    u64 last_rt_frame{0};
    u32 consecutive_rt_frames{0};
    bool redrawn_view{false};
    u64 last_full_clear_frame{0};
    u64 trim_checked_gen{~u64{0}};
    u64 superseded_gen{~u64{0}};
    u64 superseded_seq{0};
    const u8* guest_pointer{};
    bool guest_pointer_resolved{false};
    bool cached{false};
    size_t cache_slot{};
    bool astc_gpu{false};
    bool smart_standin{false};
    bool standin_pinned{false};
    bool standin_empty{false};
    bool standin_fresh{false};
    bool standin_srgb_view{false};
    std::optional<AstcStandin> pending_standin;
    Tegra::Texture::ASTC::Channels standin_class{Tegra::Texture::ASTC::Channels::Rgba};
};

inline AstcStandin SmartFilterFor(const Storage& s, AstcStandin standin, const SmartBc& smart) {
    if (s.extent.width < 4 || s.extent.height < 4) {
        return AstcStandin::Bc3;
    }
    if (smart.bc7 && s.levels == 1 &&
        (standin == AstcStandin::Bc1 || standin == AstcStandin::Bc3)) {
        const BlockInfo block = FormatBlockInfo(s.desc.format);
        if (block.width * block.height < 64) {
            return AstcStandin::Bc7;
        }
    }
    return standin;
}

struct ViewKey {
    VkFormat format{};
    VkImageViewType type{};
    VkImageAspectFlags aspect{};
    u32 base_level{};
    u32 levels{};
    u32 base_layer{};
    u32 layers{};
    u32 swizzle{};
    bool operator==(const ViewKey&) const = default;
};

struct DescriptorView {
    const Storage* storage{};
    VkFormat storage_format{};
    u32 kind{~0u};
    ViewKey key{};
    VkImageView view{};
    u64 epoch{};
    bool compatible{};
    bool anisotropy{};
};

struct Texture {
    u64 serial{};
    std::shared_ptr<Storage> storage;
    mutable std::shared_ptr<TextureViews> views;
    u64 last_use_seq{0};
    bool live{true};
    DescriptorView descriptor;
    std::shared_ptr<Texture> scaled;
    HostFormat host;
    VC::TextureDesc desc{};
};

[[nodiscard]] std::shared_ptr<Storage> MakeScaledTwin(Storage& native,
                                                      const Rescale::Factor& factor);

[[nodiscard]] inline s32 RenderTargetFormat(const Texture& texture, const VC::RenderTargetRef& ref) {
    if (ref.view.set_format) {
        return ref.view.format;
    }
    if (texture.desc.view_of != 0 && texture.desc.view.set_format) {
        return texture.desc.view.format;
    }
    return texture.desc.format;
}

struct RawTableBuffer;

struct InFlight {
    struct Readback {
        std::shared_ptr<Pool> pool;
        u64 pool_offset;
        u64 size;
        u64 download_offset;
        u64 row_bytes{0};
        u64 row_stride{0};
        u32 row_count{0};
        bool landed_by_gpu{false};
    };

    u64 seq{};
    bool submitted{false};
    std::atomic<bool> replay_processed{false};
    bool is_present{};
    bool queue_finish_marker{};
    bool queue_finish_observed{};
    bool wait_error_reported{};
    VkSemaphore semaphore{VK_NULL_HANDLE};
    u64 value{};
    u64 gpu_submitted_value{0};
    bool failed{false};

    std::vector<vk::Buffer> staging;
    vk::Buffer download;
    std::vector<Readback> readbacks;
    std::vector<std::shared_ptr<OwedLanding>> owed;
    std::vector<std::shared_ptr<Pool>> dirty_pools;
    std::vector<VkCommandBuffer> command_buffers;
    std::vector<std::shared_ptr<void>> keepalive;
    std::unordered_map<MirrorLineGuard*, MirrorLineGuard::Recording> line_merges;
    std::vector<std::shared_ptr<Storage>> touched;

    void RetainStorage(const std::shared_ptr<Storage>& storage) {
        if (storage->touched_seq == seq) {
            return;
        }
        if (storage->touched_seq == ~u64{0} || storage->touched_seq < seq) {
            storage->touched_seq = seq;
        } else if (!out_of_order.insert(storage.get()).second) {
            return;
        }
        touched.push_back(storage);
    }
    std::unordered_set<Storage*> out_of_order;

    const RawTableBuffer* raw_table_kept{nullptr};
    bool raw_writes{false};
    bool raw_writes_unaliased{false};
    std::vector<std::shared_ptr<ArenaChunk>> arena;
    std::vector<std::shared_ptr<ShadowChunk>> shadow;
    std::vector<std::shared_ptr<ShadowChunk>> scratch_shadows;
    std::vector<std::shared_ptr<vk::DescriptorPool>> descriptor_pools;
    std::unique_ptr<CounterFlight> counters;
    std::unique_ptr<GpuSpanFlight> gpu_spans;
    std::unique_ptr<GpuProf::Flight> gpu_prof;
    std::unique_ptr<BcUploadTimes> bc_times;
    struct MovieNetworkTimes {
        vk::QueryPool pool;
        double period{1.0};
        u64 mask{~u64{0}};
        bool ended{};
    };
    std::unique_ptr<MovieNetworkTimes> movie_times;

    struct Capture {
        vk::Buffer buffer;
        Picture picture;
        u64 index{};
        bool to_environment_directory{false};
        std::filesystem::path request_directory;
        std::filesystem::path gpu_capture_png;
        u64 debug_id{};
        std::filesystem::path debug_directory;
        std::string debug_manifest;
        std::string debug_summary;
        u64 debug_after_draws{};
        double debug_seconds{};
        vk::Buffer debug_raw_buffer;
        DebugCaptureRaw debug_raw;
        std::shared_ptr<DebugCaptureFrame> debug_frame;
    };
    std::optional<Capture> capture;

    struct DebugImage {
        vk::Buffer buffer;
        std::shared_ptr<DebugCaptureFrame> frame;
        size_t index{};
        size_t bytes{};
    };
    std::vector<DebugImage> debug_images;

    struct DebugBuffer {
        vk::Buffer buffer;
        std::shared_ptr<DebugCaptureFrame> frame;
        std::vector<std::tuple<size_t, u64, u64>> slices;
    };
    std::vector<DebugBuffer> debug_buffers;

    struct Screenshot {
        vk::Buffer buffer;
        Picture picture;
        u8* destination{};
        std::function<void(bool)> complete;
        VideoCore::RendererSettings* settings{};
    };
    std::optional<Screenshot> screenshot;

    struct Dump {
        vk::Buffer buffer;
        Debug::PendingDump info;
    };
    std::vector<Dump> dumps;
    struct Watch {
        vk::Buffer buffer;
        std::string tag;
        u32 size{};
    };
    std::vector<Watch> watches;
    struct TextureDump {
        vk::Buffer buffer;
        DiagTextures::Readback info;
    };
    std::vector<TextureDump> texture_dumps;
    u64 texture_dump_bytes{};
    struct PathDiff {
        VideoCommon::PathDiff::Capture capture;
        struct Copy {
            u32 range{};
            bool after{};
            u64 offset{};
            u64 size{};
            VkBuffer source{};
            u64 source_offset{};
        };
        std::vector<Copy> copies;
        vk::Buffer buffer;
    };
    std::vector<PathDiff> pathdiffs;
};

struct CmdCreatePool {
    VC::PoolDesc desc;
};
struct CmdCreateTexture {
    VC::TextureDesc desc;
};
struct CmdCreateSampler {
    VC::SamplerDesc desc;
};
struct CmdCreateProgram {
    VC::ProgramDesc desc;
};
struct CmdDestroy {
    u64 serial;
};
struct CmdSubmit {
    VC::Submission submission;
    std::shared_ptr<InFlight> flight;
};
struct CmdPresent {
    VC::PresentRequest request;
    std::shared_ptr<InFlight> flight;
};
struct CmdSetTitle {
    u64 title_id;
    std::array<u8, 32> build_id{};
};
struct CmdMapVirtual {
    u64 pool_serial;
    std::vector<VC::VirtualMapping> mappings;
};
struct CmdCpuWrite {
    u64 address;
    u64 size;
    bool host{};
};
struct CmdTextureWritten {
    u64 serial;
};
struct CmdFlushTexture {
    u64 serial;
    std::shared_ptr<std::promise<bool>> done;
};
struct CmdEventCpu {
    u64 address;
    VC::EventCpuChange change;
    u32 value;
};
struct CmdTextureHolders {
    VC::TextureHolderReport report;
};
using Command = std::variant<CmdCreatePool, CmdCreateTexture, CmdCreateSampler, CmdCreateProgram,
                             CmdDestroy, CmdSubmit, CmdPresent, CmdSetTitle, CmdMapVirtual,
                             CmdCpuWrite, CmdTextureWritten, CmdFlushTexture, CmdEventCpu,
                             CmdTextureHolders>;

struct QueueState {
    vk::Semaphore timeline;
    u64 next_value{1};
    bool occlusion_counting{false};
    u64 uncounted_draws{0};
};

struct SyncPoint {
    VkSemaphore semaphore{VK_NULL_HANDLE};
    u64 value{};
    u32 queue{};
};

struct Retired {
    u64 after_seq;
    std::function<void()> release;
};

struct RawGlobalRange {
    u64 guest;
    u64 device;
    u64 size;
};
static_assert(sizeof(RawGlobalRange) == 24);

struct RawGlobalSource {
    u64 guest;
    u64 device;
    u64 size;
    u32 priority;
};

struct RawTableBuffer {
    vk::Buffer buffer;
    u64 address{};
    u32 count{};
};

void AppendRawGlobalRange(std::vector<RawGlobalRange>& ranges, u64 guest, u64 device, u64 size);
[[nodiscard]] std::vector<RawGlobalRange> FlattenRawGlobalRanges(
    std::vector<RawGlobalSource> sources);
struct RawAliasHeader {
    const RawTableBuffer* table{};
    u64 low{};
    u64 high{};
};
void WriteRawGlobalTable(const RawTableBuffer* table, u64 coverage_ring, std::span<u8> bank,
                         const RawAliasHeader& alias = {});
[[nodiscard]] VideoCommon::RawMissVerdict ClassifyHleRawMiss(
    u64 guest, std::span<const VideoCommon::RawGlobalRange> ranges,
    const std::map<u64, std::shared_ptr<Pool>>& pools_by_address,
    const std::unordered_map<u64, std::shared_ptr<Pool>>& pools);

struct Context::Impl {
    Impl(const Device& device, std::mutex& submit_mutex, std::unique_ptr<PresentTarget> present,
         ContextOptions options);
    ~Impl();
    void StartWorkers();

    const Device& device;
    const vk::DeviceDispatch& dld;
    VkDevice logical;
    std::mutex& submit_mutex;
    std::unique_ptr<PresentTarget> present_target;
    ContextOptions options;
    struct AllocatorDeleter {
        void operator()(VmaAllocator handle) const;
    };
    std::unique_ptr<VmaAllocator_T, AllocatorDeleter> vma;
    AllocationSpills spills;
    bool vma_device_strict{false};
    std::unique_ptr<MemoryAllocator> allocator;
    std::optional<HostImporter> importer;
    std::atomic<bool> host_import_disabled{false};
    /// Where pools are mirrors because the driver refused guest memory.
    std::optional<GuestLanding> guest_landing;
    CpuLandings cpu_landings;
    /// Off with EDEN_NX2_NVN_OWED_LANDINGS=0, and with a line in the log now and then with 2.
    [[nodiscard]] static int OwedLandingsMode();
    /// Whether the CPU can map all of the graphics memory, so mirrors can stay readable.
    [[nodiscard]] bool OwedLandingsSupported() const;
    [[nodiscard]] vk::Buffer CreateMirrorBuffer(const Pool& pool);
    [[nodiscard]] std::vector<BackingPages::Range> BackingRangesOf(VC::GuestMemory& memory,
                                                                   const Pool& pool) const;
    void NotePoolBacking(Pool& pool);
    void ReleaseOwedLandings(Pool& pool);
    void RefuseOwed(OwedLanding& owed);
    std::shared_ptr<OwedLanding::Stats> owed_stats{std::make_shared<OwedLanding::Stats>()};
    std::shared_ptr<OwedIndex> owed_index{std::make_shared<OwedIndex>()};
    VC::GuestMemory* owed_hooked{};
    BackingPages backing_pages;
    /// Pools that are gone or refused, while pages of theirs are still to be copied.
    std::vector<std::pair<std::vector<BackingPages::Range>, std::shared_ptr<OwedLanding>>>
        owed_trailing;
    [[nodiscard]] bool HostImportEnabled() const noexcept {
        return options.allow_host_import && importer && importer->Available() &&
               !host_import_disabled.load(std::memory_order_acquire);
    }
    std::vector<VideoCore::Upscaler::Rect> game_dlss_outputs;
    bool ndsr_upscaled_since_present{};
    bool dlss_upscaled_since_present{};
    VideoCore::GameFrameSize::Stage upscaled_stage{VideoCore::GameFrameSize::Stage::Game};
    u32 upscaled_input_width{};
    u32 upscaled_input_height{};
    u32 upscaled_output_width{};
    u32 upscaled_output_height{};
    std::array<VideoCore::Upscaler::ComputeChainEntry, 16> compute_chain{};
    u32 compute_chain_count{};
    u32 compute_chain_next{};
    std::unordered_map<u64, bool> program_tensor_math;
    std::unordered_map<u64, bool> program_decodes_srgb;
    vk::Queue queue;
    vk::CommandPool command_pool;
    std::vector<vk::CommandPool> segment_command_pools;

    std::atomic<VC::GuestMemory*> guest{nullptr};
    std::atomic<u32> background_guest_reads{0};
    [[nodiscard]] bool ReadGuestInBackground(u64 address, u8* destination, size_t size);
    std::atomic<u32> device_window_origin{0};
    std::atomic<u32> device_depth_mode{0};

    struct AtomicStats {
        std::atomic<u64> pools_imported{};
        std::atomic<u64> pools_mirrored{};
        std::atomic<u64> pools_mirrored_discontiguous{};
        std::atomic<u64> pools_mirrored_no_import{};
        std::atomic<u64> pools_split_imported{};
        std::atomic<u64> split_runs{};
        std::atomic<u64> mirror_upload_bytes{};
        std::atomic<u64> mirror_upload_runs{};
        std::atomic<u64> mirror_uploads{};
        std::atomic<u64> staging_chunks_reused{};
        std::atomic<u64> mirror_pages_hashed{};
        std::atomic<u64> mirror_pages_trusted{};
        std::atomic<u64>
            mirror_pages_gpu_owned{};
        std::atomic<u64> mirror_ranges_clean{};
        std::atomic<u64> vram_mirrors{};
        std::atomic<u64> vram_mirror_refused{};
        std::atomic<u64> vram_copy_in_runs{};
        std::atomic<u64> vram_copy_in_bytes{};
        std::atomic<u64> vram_bindings{};
        std::atomic<u64> vram_bindings_host{};
        std::atomic<u64> vram_write_ranges{};
        std::atomic<u64> vram_write_bytes{};
        std::atomic<u64> vram_write_backs_plain{};
        std::atomic<u64> vram_invalidate_all{};
        std::atomic<u64> vram_mirrors_read_only{};
        std::atomic<u64> vram_mirrors_promoted{};
        std::atomic<u64> vram_invalidate_read_only{};
        std::atomic<u64> vram_ro_written_through{};
        std::atomic<u64> vram_raw_alias_rebuilds{};
        std::atomic<u64> vram_vertex_ranges{};
        std::atomic<u64> vram_vertex_budget_skips{};
        std::atomic<u64> vram_flush_pages_kept{};
        std::atomic<u64> vram_flush_pages_taken{};
        std::atomic<u64> pools_device_local{};
        std::atomic<u64> pools_unsupported{};
        std::atomic<u64> host_import_failures{};
        std::atomic<u64> textures_created{};
        std::atomic<u64> textures_failed{};
        std::atomic<u64> textures_transcode_unsupported{};
        std::atomic<u64> alias_unsupported{};
        std::atomic<u64> alias_events{};
        std::atomic<u64> alias_events_stale{};
        std::atomic<u64> alias_events_initial{};
        std::atomic<u64> overlaps_skipped_cpu_rewrite{};
        std::atomic<u64> storages_created{};
        std::atomic<u64> storages_recycled{};
        std::atomic<u64> storages_reused{};
        std::atomic<u64> storages_evicted{};
        std::atomic<u64> storages_superseded_evicted{};
        std::atomic<u64> storages_aged_evicted{};
        std::atomic<u64> storages_pressure_evicted{};
        std::atomic<u64> storages_pinned_released{};
        std::atomic<u64> storage_trim_capped{};
        std::atomic<u64> allocation_reclaimed_bytes{};
        std::atomic<u64> storages_returned_to_device{};
        std::atomic<u64> storages_taken_over{};
        std::atomic<u64> images_allocated{};
        std::atomic<u64> spare_images_freed{};
        std::atomic<u64> images_too_large_to_spare{};
        std::atomic<u64> spare_image_bytes{};
        std::atomic<u64> targets_new_shape{};
        std::atomic<u64> targets_new_place{};
        std::atomic<u64> targets_same_place{};
        std::atomic<u64> render_size{};
        std::atomic<u64> render_size_changes{};
        std::atomic<u64> reported_frames{};
        std::atomic<u64> reported_frames_slow{};
        std::atomic<u64> reported_span_ns{};
        std::atomic<u64> reported_idle_ns{};
        std::atomic<u64> reported_gpu_ns{};
        std::atomic<u64> storage_gpu_bytes{};
        std::atomic<u64> storage_gpu_pinned_bytes{};
        std::atomic<u64> storage_gpu_unnamed_bytes{};
        std::atomic<u64> storage_spilled_count{};
        std::atomic<u64> storage_spilled_bytes{};
        std::atomic<u64> device_peak_bytes{};
        std::atomic<u64> storage_trim_pressure_passes{};
        std::atomic<u64> storage_cache_bytes{};
        std::atomic<u64> alias_transfers{};
        std::atomic<u64> alias_byte_transfers{};
        std::atomic<u64> alias_byte_bytes{};
        std::atomic<u64> alias_overlaps_seen{};
        std::atomic<u64> rescale_passes{};
        std::atomic<u64> rescale_native_passes{};
        std::atomic<u64> rescale_downscales{};
        std::atomic<u64> rescale_upscales{};
        std::atomic<u64> rescale_copies{};
        std::atomic<u64> rescale_twin_samples{};
        std::atomic<u64> dispatch_barriers_left{};
        std::atomic<u64> memory_barriers{};
        std::atomic<u64> barrier_merge_ops_clean{};
        std::atomic<u64> barrier_merge_ops_left_out{};
        std::atomic<u64> barrier_merge_ops_hazard{};
        std::atomic<u64> barrier_merge_ops_unknown_writes{};
        std::atomic<u64> barrier_merge_folded{};
        std::atomic<u64> barrier_merge_emitted{};
        std::atomic<u64> uploads{};
        std::atomic<u64> astc_gpu_uploads{};
        std::atomic<u64> astc_gpu_bytes{};
        std::atomic<u64> astc_cpu_fallbacks{};
        std::atomic<u64> astc_bc_encodes{};
        std::atomic<u64> untile_gpu_uploads{};
        std::atomic<u64> untile_gpu_direct{};
        std::atomic<u64> sparse_imported_tiles{};
        std::atomic<u64> untile_gpu_bytes{};
        std::atomic<u64> untile_cpu_fallbacks{};
        std::atomic<u64> upload_bytes{};
        std::atomic<u64> cpu_checks{};
        std::atomic<u64> cpu_checks_trusted{};
        std::atomic<u64> cpu_checks_pages{};
        std::atomic<u64> cpu_pages_rehashed{};
        std::atomic<u64> cpu_changes{};
        std::atomic<u64> host_write_uploads{};
        std::atomic<u64> decode_ns{};
        std::atomic<u64> decode_bytes{};
        std::atomic<u64> hash_ns{};
        std::atomic<u64> hash_bytes{};
        std::atomic<u64> hash_bytes_compressed{};
        std::atomic<u64> hash_bytes_dynamic{};
        std::atomic<u64> depth_upload_unsupported{};
        std::atomic<u64> virtual_maps{};
        std::atomic<u64> virtual_unresolved{};
        std::atomic<u64> virtual_sparse_binds{};
        std::atomic<u64> sparse_write_pool_checks{};
        std::atomic<u64> texels_flushed{};
        std::atomic<u64> image_transitions{};
        std::atomic<u64> ops_unsupported{};
        std::atomic<u64> ops_failed{};
        std::atomic<u64> dropped_after_device_loss{};
        std::atomic<u64> submissions{};
        std::atomic<u64> presents{};
        std::atomic<u64> early_submits{};
        std::atomic<u64> held_back_submissions{};
        std::atomic<u64> parked_timeouts{};
        std::atomic<u64> event_signals{};
        std::atomic<u64> event_waits{};
        std::atomic<u64> event_waits_blocked{};
        std::atomic<u64> waits_unsatisfied{};
        std::atomic<u64> indirect_draws{};
        std::atomic<u64> indirect_counted_draws{};
        std::atomic<u64> indirect_unsupported{};
        std::atomic<u64> raw_global_draws{};
        std::atomic<u64> raw_global_pools_skipped{};
        std::atomic<u64> raw_global_ranges_dropped{};
        std::atomic<u64> raw_global_rebuilds{};
        std::atomic<u64> mesh_task_draws{};
        std::atomic<u64> draw_records{};
    } stats;

    std::mutex state_mutex;
    std::condition_variable work_cv;
    std::condition_variable complete_cv;
    std::deque<Command> commands;
    std::deque<std::shared_ptr<InFlight>> inflight;
    std::function<void(u64)> completion_callback;
    std::map<u64, u64> queue_finish_requests;
    std::function<void(u64)> queue_finish_callback;
    std::mutex callback_mutex;
    std::atomic<bool> device_lost{false};
    std::function<void(std::string)> failure_callback;
    std::mutex failure_mutex;
    bool stopping{false};
    std::atomic<u64> completed_seq{0};
    std::atomic<u64> gpu_completed_seq{0};
    std::atomic<u64> gpu_submitted_seq{0};
    std::atomic<u64> storage_image_upgrades{0};
    std::atomic<u64> format_list_upgrades{0};
    std::atomic<const char*> replay_stage{"starting"};
    std::atomic<u64> replay_seq{0};
    std::array<std::atomic<u64>, std::variant_size_v<Command>> command_count{};
    std::array<std::atomic<u64>, std::variant_size_v<Command>> command_ns{};
    std::atomic<u64> pool_ns_pointer{0};
    std::atomic<u64> pool_ns_import{0};
    std::atomic<u64> pool_ns_buffer{0};
    std::atomic<u64> pool_bytes{0};
    std::atomic<u64> pool_slow_logged{0};
    std::vector<std::shared_ptr<ImportedChunk>> import_chunks;
    std::atomic<bool> has_imported_guest_ranges{false};
    mutable std::mutex imported_ranges_mutex;
    std::vector<std::pair<u64, u64>> imported_guest_ranges;
    void NoteImportedGuestRange(u64 begin, u64 size);
    [[nodiscard]] bool OverlapsImportedGuestRange(u64 begin, u64 size) const;
    std::mutex backing_mutex;
    std::mutex backing_queue_mutex;
    std::condition_variable backing_cv;
    std::deque<std::shared_ptr<Pool>> backing_queue;
    bool backing_stop{false};
    std::thread backing_thread;
    std::atomic<u64> pools_backed_background{0};
    void BackingMain();
    void BackPoolLocked(Pool& pool);
    [[nodiscard]] bool InImportedChunk(const u8* host, u64 size) const;
    std::atomic<u64> chunk_imports{0};
    std::atomic<u64> chunk_import_ns{0};
    std::atomic<u64> chunk_import_bytes{0};
    std::atomic<u64> import_chunks_live{0};
    std::atomic<u64> import_chunks_live_bytes{0};
    std::atomic<u64> pools_in_chunks{0};
    std::atomic<u64> pool_import_fallbacks{0};
    std::string capture_directory;
    u64 presents_recorded{0};
    u64 capture_skip_frames_captured{0};
    std::vector<u64> capture_after_frames;
    u64 watch_pool_logged{0};
    void WriteCapture(const InFlight::Capture& capture, bool gpu_complete) const;
    struct DebugCapture {
        u64 ticket{};
        std::filesystem::path directory;
        u64 census{};
        bool collecting{};
        std::shared_ptr<DebugCaptureFrame> frame;
    };
    std::optional<DebugCapture> debug_capture;
    [[nodiscard]] DebugCaptureFrame* CollectingCapture() const noexcept {
        return debug_capture && debug_capture->collecting ? debug_capture->frame.get() : nullptr;
    }
    [[nodiscard]] std::shared_ptr<DebugCaptureFrame> CollectingCaptureShared() const {
        return debug_capture && debug_capture->collecting ? debug_capture->frame : nullptr;
    }
    void NoteDebugCapturePresent();
    std::unique_ptr<DebugCaptureWriter> debug_writer{std::make_unique<DebugCaptureWriter>()};
    void ServiceDebugRequests();
    void DropDebugCapture();
    [[nodiscard]] VideoCore::Nx2Debug::GpuReadResult ReadDebugGpuMemory(u64 address, u64 size);
    [[nodiscard]] bool TakeDueDebugCapture(InFlight::Capture& capture);
    void QueueDebugCapture(const InFlight::Capture& capture) const;
    std::atomic<VideoCore::RendererSettings*> screenshot_requests{nullptr};
    void DeliverScreenshot(InFlight& flight, bool gpu_complete);
    std::thread screenshot_thread;
    std::mutex wait_mutex;
    std::condition_variable wait_cv;
    std::thread replay_thread;
    std::thread complete_thread;
    void ReleaseFlight(InFlight& flight, bool gpu_complete);
    std::thread loss_report_thread;

    std::mutex free_commands_mutex;
    std::vector<VkCommandBuffer> free_command_buffers;

    Common::ScratchBuffer<u8> upload_scratch;

    static constexpr u64 STAGING_CHUNK = u64{8} << 20;
    std::mutex staging_cache_mutex;
    std::array<vk::Buffer, 12> staging_cache;
    LargeStagingCache<vk::Buffer> large_staging_cache;
    [[nodiscard]] vk::Buffer AcquireStaging(u64 size);
    std::mutex download_cache_mutex;
    std::array<vk::Buffer, 6> download_cache;
    [[nodiscard]] vk::Buffer AcquireDownload(u64 size);

    VkBufferUsageFlags pool_usage{POOL_BUFFER_USAGE};

    bool mario_kart_world{};
    bool replay_core_reserved{};
    bool limited_amd_vram{};
    bool mkw_lazy_raw{true};
    bool storage_snapshot{};
    std::atomic<bool> sync_replay{false};
    bool storage_mirror{true};
    bool state_cache{true};
    std::atomic<bool> sync_gpu{false};
    std::atomic<u64> last_submit_seq{0};
    std::atomic<u32> sync_gpu_timeouts{0};
    std::optional<bool> sparse_share_enabled;
    bool SparseShareEnabled();
    u64 sparse_prepare_epoch{0};
    std::optional<bool> mkw_bc3_atlas_supported;
    bool MkwBc3AtlasSupported();
    bool coalesce_early_submit{};
    VkSemaphore last_replay_submit_semaphore{VK_NULL_HANDLE};
    u64 last_replay_submit_value{};
    bool async_submit{true};
    bool async_release{true};
    u64 early_idle_us{500};
    bool gpu_idle_seen{};
    std::chrono::steady_clock::time_point gpu_idle_polled{};
    [[nodiscard]] bool ReplayGpuIdle(std::chrono::steady_clock::time_point now);
    struct SparseBindFlight {
        u64 value{};
        std::shared_ptr<const Storage> storage;
        std::vector<u32> detached_pages;
        std::vector<std::shared_ptr<Pool>> pools;
        u64 pool_bytes{};
        std::chrono::steady_clock::time_point submitted{};
        u32 image_binds{};
    };
    vk::Semaphore sparse_bind_timeline;
    u64 sparse_bind_submitted{};
    std::atomic<u64> sparse_bind_completed{};
    std::deque<SparseBindFlight> sparse_bind_flights;
    VkResult SubmitSparseBind(VkBindSparseInfo info, std::shared_ptr<const Storage> storage,
                              std::span<const u32> detached_pages, u32 image_binds, bool& queued);
    [[nodiscard]] std::pair<VkSemaphore, u64> SparseSubmitWait() const noexcept;
    void RetireSparseBinds(bool drain = false);
    void WaitSparseImageBinds(const Storage& storage);
    u64 pool_memory_total{};
    std::chrono::steady_clock::duration pool_memory_allocating{};
    std::vector<std::shared_ptr<Pool>> unbound_pools; ///< With PoolMemory::unbound.
    [[nodiscard]] vk::Buffer CreatePoolBuffer(Pool& pool);
    /// Gives the range of the pool's buffer memory. Call it before the commands that use the range
    /// are submitted. Replay thread. False when there is no memory left.
    bool CommitPoolRange(Pool& pool, u64 offset, u64 size) {
        return !pool.memory || CommitSparsePoolRange(pool, offset, size);
    }
    bool CommitSparsePoolRange(Pool& pool, u64 offset, u64 size);
    /// Binds what CommitPoolRange added. The submissions after it wait through SparseSubmitWait.
    void BindPoolMemory();
    void EnsureSparseBindTimeline();
    std::unordered_map<u64, std::shared_ptr<Pool>> pools;
    std::map<u64, std::shared_ptr<Pool>> pools_by_address;
    std::atomic<u64> pool_generation{0};
    std::atomic<u64> split_alias_generation{0};

    struct RawGlobalTable {
        u64 generation{~u64{0}};
        std::vector<RawGlobalRange> entries;
        std::shared_ptr<RawTableBuffer> device;
        std::vector<u64> pool_serials;
        std::vector<Pool*> pools;
        std::vector<Pool*> mirror_pools;
        Pool* imported_pool{nullptr};
    } raw_table;
    struct RawWriteThroughTable {
        u64 generation{0};
        u64 mirror_generation{~u64{0}};
        u64 split_generation{~u64{0}};
        bool read_only_enabled{};
        bool storage_enabled{};
        std::shared_ptr<RawTableBuffer> device;
        u64 low{};
        u64 high{};
        std::vector<u64> pool_serials;
        std::vector<Pool*> pools;
    } raw_write_through_table;
    u64 ro_alias_generation{0};
    u64 raw_write_through_table_generation{0};
    [[nodiscard]] const RawWriteThroughTable& RawStoreAliasTable();
    [[nodiscard]] std::shared_ptr<RawTableBuffer> UploadRawTable(
        std::span<const RawGlobalRange> entries);
    [[nodiscard]] const RawGlobalTable& RawGlobalMemoryTable();
    std::optional<::Vulkan::RawCoverageRings> raw_coverage;
    VideoCommon::RawCoverageReport raw_coverage_report{"hle"};
    VideoCommon::RawCoverageRing raw_coverage_window;
    u64 mirror_raw_write_epoch{0};
    std::chrono::steady_clock::time_point raw_miss_next_swap{
        std::chrono::steady_clock::time_point::min()};
    u64 raw_mirror_promoted_pools{0};
    u64 raw_mirror_promoted_bytes{0};
    [[nodiscard]] u32 PromoteMissedRawPools(const VideoCommon::RawCoverageRing& window);
    [[nodiscard]] bool PromoteRawMirrorPool(Pool& pool, u64 miss_address);
    [[nodiscard]] u64 RawCoverageRingFor(u64 seq);
    std::unordered_map<u64, std::shared_ptr<Texture>> textures;
    std::unordered_map<u64, VC::SamplerDesc> samplers;
    std::unordered_map<u64, std::shared_ptr<VC::ProgramDesc>> programs;
    std::unique_ptr<DrawResources> draw_resources;
    UniformSnapshotTracker uniform_snapshots;
    struct PendingPoolWrite {
        u64 begin;
        u64 end;
        u64 seq;
        std::vector<u8> inline_bytes;
    };
    std::vector<PendingPoolWrite> pending_pool_writes;
    size_t pending_dead{};
    size_t pending_inline{};
    u64 pending_pruned_done{~u64{0}};
    bool pending_prune_due{false};
    PendingWriteIndex pending_index;
    SmallPendingWrites pending_small;
    u64 pending_inline_begin{};
    u64 pending_inline_end{};
    void DropPendingInlineBytes(u64 begin, u64 end);
    bool noting_inline_pool_write{false};
    void IndexPendingPoolWrite(u32 index, bool add);
    void PushPendingPoolWrite(PendingPoolWrite&& write);
    void RemovePendingPoolWrite(u32 index);
    void RemovePendingPoolWritesWithin(u64 begin, u64 end);
    void SettlePendingPoolWrites();
    void RebuildPendingPoolIndex();
    void CollapsePendingPoolWrites();
    template <typename Visitor>
    bool VisitPendingPoolWrites(u64 begin, u64 end, Visitor&& visit) const;
    void PrunePendingPoolWrites();
    void NoteFlushedInlinePoolWrite(u64 address, const u8* data, u64 size, u64 seq);
    void NoteNonInlinePoolWrite(u64 address, u64 size, u64 seq);
    void InvalidatePendingInlineBytes(u64 seq);
    void InvalidatePendingInlineBytesOverlapping(u64 address, u64 size);
    void ErasePendingPoolWritesForSeq(u64 seq);
    /// Test build: EDEN_NX2_NVN_DRAWS_AB=<frames> switches the cheaper draws within a launch.
    void StepDrawsAb();
    [[nodiscard]] bool NeedsGpuFlushForUniform(u64 begin, u64 end, u64 current_seq);
    void ApplyPendingInlineWrites(u64 base_address, u8* dst, u64 size, u64 current_seq,
                                  std::vector<std::pair<u64, u64>>* written = nullptr) const;
    std::map<u32, std::unique_ptr<DrawContext>> draw_contexts;
    std::map<u32, QueueState> queues;
    std::unordered_map<u64, SyncPoint> syncs;
    VC::StreamScheduler streams{options.parked_timeout};
    std::atomic<size_t> streams_pending{0};
    VC::EventModel events{[this](u64 address) -> std::optional<u32> {
        VC::GuestMemory* memory = guest.load(std::memory_order_acquire);
        u32 word = 0;
        if (memory && memory->Read(address, &word, sizeof(word))) {
            return word;
        }
        return std::nullopt;
    }};
    std::unordered_map<u64, u64> last_use;
    u64 texture_epoch{1};
    u64 texture_change_epoch{1};
    std::array<u64, 4096> texture_erased{};
    u64 storage_index_epoch{1};
    struct UseSlot {
        u64 serial{~u64{0}};
        u64 seq{0};
    };
    std::array<UseSlot, 4096> use_cache{};
    struct ResolveSlot {
        u64 generation{};
        u64 mappings{};
        u64 begin{};
        u64 size{};
        Pool* pool{};
        u64 offset{};
    };
    static constexpr unsigned ResolveSetBits = 11;
    mutable std::array<std::array<ResolveSlot, 2>, 1U << ResolveSetBits> resolve_cache{};
    u64 mkw_mapping_generation{};
    mutable u64 mkw_resolve_hits{};
    mutable u64 mkw_resolve_misses{};
    std::vector<Retired> retired;
    u64 retired_checked_seq{};
    size_t retired_checked_count{};
    std::vector<std::weak_ptr<Storage>> pending_standins;
    struct PoolIndex {
        void Insert(Storage& storage);
        void AddImage(Storage& storage);
        void RemoveImage(Storage& storage);

        [[nodiscard]] u64 ScanFrom(u64 begin) const {
            const u64 earliest = begin > max_size ? begin - max_size : 0;
            const u64 page = begin / PAGE_SIZE;
            if (page >= MAX_PAGES) {
                return earliest;
            }
            const u64 extra = page < lookback.size() ? lookback[page] : 0;
            return (std::max)(earliest, page * PAGE_SIZE - extra);
        }

        static constexpr u64 PAGE_SIZE = 64 * 1024;
        static constexpr u64 MAX_PAGES = 1 << 17;
        std::vector<u64> lookback;
        std::multimap<u64, Storage*> spans;
        std::multimap<u64, Storage*> images;
        u64 max_size{};
        u64 write_gen{};
    };
    std::map<u64, PoolIndex> storage_index;
    struct StorageKey {
        u64 pool_serial;
        u64 offset;
        u64 size;
        s32 target;
        u32 width;
        u32 height;
        u32 depth;
        u32 levels;
        s32 samples;
        s32 flags_class;
        u32 stride;
        s32 pkg_block_h;
        u32 bytes_per_block;
        u32 block_width;
        u32 block_height;
        s32 identity;
        u32 vk_format;
        u32 host_caps;
        bool maxwell_gob_layout;
        auto operator<=>(const StorageKey&) const = default;
    };
    std::map<StorageKey, std::shared_ptr<Storage>> storage_cache;
    std::vector<decltype(storage_cache)::iterator> storage_entries;
    size_t resident_count{};
    u64 storage_cache_bytes{0};
    struct ImageRecycleKey {
        VkImageCreateFlags flags{};
        VkImageType type{};
        VkFormat format{};
        u32 width{};
        u32 height{};
        u32 depth{};
        u32 levels{};
        u32 layers{};
        VkSampleCountFlagBits samples{};
        VkImageUsageFlags usage{};
        u32 view_format_count{};
        std::array<VkFormat, 2> view_formats{};
        bool operator==(const ImageRecycleKey&) const = default;
        auto operator<=>(const ImageRecycleKey&) const = default;
    };
    struct RecycledImage {
        ImageRecycleKey key;
        vk::Image image;
        u64 vram_bytes{};
        u64 present{};
    };
    using RecycledImages = std::list<RecycledImage>;
    RecycledImages recycled_images;
    std::map<ImageRecycleKey, std::deque<RecycledImages::iterator>> image_recycle_pool;
    u64 image_recycle_bytes{};
    static constexpr VkImageUsageFlags TARGET_USAGE =
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
    std::map<ImageRecycleKey, std::vector<std::weak_ptr<Storage>>> superseded_images;
    u64 superseded_images_next_present{};
    using TargetShape = std::tuple<VkFormat, u32, u32, u32, u32, u32, VkSampleCountFlagBits>;
    std::map<TargetShape, std::set<std::pair<u64, u64>>> target_places;
    size_t target_place_count{};
    u64 storage_cache_budget{0};
    u64 trim_floor_bytes{0};
    u64 trim_next_present{0};
    u64 trim_demote_present{~u64{0}};
    u64 trim_hard_next_present{0};
    u64 trim_superseded_next_present{0};
    u64 trim_unnamed_cursor{0};
    u64 trim_named_cursor{0};
    bool trim_superseded_pending{};
    u64 allocation_reclaim_present{~u64{0}};
    u32 allocation_reclaim_passes{};
    u64 census_next_present{0};
    bool trim_legacy{false};
    bool trim_budget_pending{};
    struct TrimCandidate {
        std::weak_ptr<Storage> storage;
        u64 last_used;
    };
    std::vector<TrimCandidate> trim_candidates;
    u64 trim_age_presents{DEFAULT_STORAGE_TRIM_AGE_PRESENTS};
    u64 trim_device_excess{0};
    u64 trim_seen_over_budget{0};
    u32 trim_seen_allocator_pressure{};
    u64 trim_allocator_next_present{};
    u64 trim_slack_credit_resume_present{};
    u64 spill_return_credit{};
    u64 spill_return_present{};
    u64 storage_use_next_present{};
    std::unordered_map<u64, VC::TextureHolder> texture_holders;
    u64 texture_holders_present{0};
    std::array<std::atomic<u64>, VC::TEXTURE_HOLDER_KINDS> holder_storages{};
    std::array<std::atomic<u64>, VC::TEXTURE_HOLDER_KINDS> holder_storage_bytes{};
    std::atomic<bool> holder_report_seen{false};
    [[nodiscard]] std::unordered_map<const Storage*, VC::TextureHolder> StorageHolders() const;
    void NoteTextureHoldersNow(VC::TextureHolderReport& report);
    std::shared_ptr<SparsePagePool> sparse_pages;
    u32 mkw_height_refill_lines{};
    std::set<u64> sparse_virtual_pools;
    struct SparseUser {
        u64 serial;
        SparseWriteRanges ranges;
    };
    std::vector<SparseUser> sparse_physical_users;
    bool sparse_users_dirty{true};
    void NotifySparseWrite(u64 address, u64 size);
    u64 sparse_verify_tick{~u64{0}};
    u32 sparse_verify_count{0};
    u32 virtual_storages_logged{0};
    u64 write_clock{0};
    u64 poll_tick{0};
    u64 poll_presents_seen{0};
    u64 poll_tick_at_change{0};
    std::chrono::steady_clock::time_point poll_last_change{};
    u64 poll_frame_ticks_x8{0};
    u64 full_hash_tick{~u64{0}};
    u64 full_hash_bytes{0};
    [[nodiscard]] u64 PollTick();
    std::set<std::pair<u64, u64>> alias_logged;
    std::set<s32> unsupported_formats_logged;
    std::set<std::string> logged_messages;
    std::set<u64> parked_timeout_logged;
    std::set<std::tuple<u64, u32, u32>> unsatisfied_logged;
    std::vector<vk::CommandBuffers> command_buffer_allocations;
    std::unordered_map<VkFormat, vk::RenderPass> clear_render_passes;
    struct PresentScratch {
        vk::Image image;
        VkFormat format{VK_FORMAT_UNDEFINED};
        u32 width{};
        u32 height{};
    } present_scratch;

    std::unique_ptr<CounterEngine> counters_engine;
    std::atomic<CounterEngine*> counters_published{nullptr};
    bool counters_failed{false};
    std::unique_ptr<MeshIndirectGpu> mesh_indirect;
    bool mesh_indirect_failed{false};
    [[nodiscard]] MeshIndirectGpu* MeshIndirect();
    std::unique_ptr<QuadIndirectGpu> quad_indirect;
    bool quad_indirect_failed{false};
    [[nodiscard]] QuadIndirectGpu* QuadIndirect();
    std::unique_ptr<VertexStageGpu> vertex_stage;
    bool vertex_stage_failed{false};
    [[nodiscard]] VertexStageGpu* VertexStage();
    std::unique_ptr<WriteBackMerge> write_back_merge;
    bool write_back_merge_failed{false};
    std::future<std::unique_ptr<WriteBackMerge>> write_back_merge_future;
    [[nodiscard]] WriteBackMerge* WriteBackMerger();
    PoolMirror* VramMirror(Pool& pool, bool create, bool storage = true);
    void AttachStorageState(Pool& pool, PoolMirror& mirror);
    void MirrorCollectCpuWrites(Pool& pool, PoolMirror& mirror, u64 offset, u64 size);
    void MirrorArmRuns(Pool& pool, PoolMirror& mirror, VC::GuestMemory* memory, size_t first_new,
                       const std::vector<std::pair<u64, u64>>& runs);
    void MirrorTakeStaleWanted(Pool& pool, std::vector<std::pair<u64, u64>>& runs);
    void MirrorMarkPrefetch(Pool& pool, u64 offset, u64 size);
    void MirrorInvalidateReadOnly(bool written_through);
    [[nodiscard]] bool MirrorCurrent(Pool& pool, u64 offset, u64 size);
    void MirrorTakeStale(Pool& pool, u64 offset, u64 size, std::vector<std::pair<u64, u64>>& runs);
    void MirrorInvalidate(Pool& pool, u64 offset, u64 size);
    void MirrorInvalidateAll();
    void ReleaseVramMirror(Pool& pool);
    std::vector<Pool*> vram_mirrored;
    std::vector<Pool*> vram_storage_mirrored;
    struct PrefetchMirrorGroup {
        MirrorPrefetchMask pending;
        std::array<Pool*, MirrorPrefetchMask::Capacity> pools{};
        const VC::GuestMemory* tracker{};
    };
    std::vector<std::unique_ptr<PrefetchMirrorGroup>> vram_prefetch_mirrors;
    std::atomic<u64> vram_mirror_bytes{0};
    bool vram_mirror_no_tracker_logged{false};
    std::mutex mirror_monitors_mutex;
    std::vector<std::shared_ptr<MirrorMonitor>> mirror_monitors;
    vk::Buffer mirror_merge_stats;
    static constexpr u32 MIRROR_STAT_SLOTS = 256;
    std::shared_ptr<LineGuardStats> line_guard_stats{std::make_shared<LineGuardStats>()};
    u32 pool_mirror_mode{0};
    bool ubo_mirror{false};
    bool vtx_mirror{false};
    u32 vtxcov{0};
    std::array<bool, VideoCommon::NvnDrawProbe::SwitchCount> live_switch_startup{};
    u32 live_vtxcov_startup{0};
    u64 live_switch_generation{0};
    bool live_switch_published{false};
    void ApplyLiveSwitches();
    bool vtxcov_diag{false};
    std::array<std::array<std::atomic<u64>, VTXCOV_REASONS>, 2> vtxcov_binds{};
    std::array<std::array<std::atomic<u64>, VTXCOV_REASONS>, 2> vtxcov_bytes{};
    VtxCovCounts vtxcov_logged{};
    u64 vtxcov_logged_copy_in{};
    u64 vtxcov_logged_staged{};
    u64 vtxcov_logged_presents{};
    std::chrono::steady_clock::time_point vtxcov_logged_at{};
    void NoteVtxCov(bool index, VtxCov reason, u64 bytes) {
        const size_t r = static_cast<size_t>(reason);
        vtxcov_binds[index ? 1 : 0][r].fetch_add(1, std::memory_order_relaxed);
        vtxcov_bytes[index ? 1 : 0][r].fetch_add(bytes, std::memory_order_relaxed);
    }
    [[nodiscard]] VtxCovCounts VtxCovSnapshot() const;
    void VtxCovOnPresent();
    [[nodiscard]] VtxCov ReadOnlyMirrorMiss(const Pool& pool) const;
    bool try_storage_vram{false};
    u64 try_storage_vram_max_bytes{u64{64} << 20};
    bool dispatch_order_by_barriers{false};
    std::atomic<bool> raw_split_import{true};
    std::atomic<u64> split_raw_epoch{0};
    std::atomic<u64> split_raw_epoch_unaliased{0};
    u32 barrier_merge{0};
    bool flush_tracked{false};
    bool mirror_hash_tracked{false};
    bool tex_hash_tracked{false};
    bool tex_page_hash{false};
    bool tex_flush_trusted{false};
    u32 invalidate_wait_ms{0};
    GpuWriteLog gpu_writes;
    std::atomic<u64> commands_enqueued{0};
    std::atomic<u64> commands_dispatched{0};
    bool raw_keep_entries{false};
    bool refused_shadow{false};
    bool vram_mirror_budget_logged{false};
    std::unique_ptr<CostSplit::Recorder> costsplit;
    std::unique_ptr<GpuProf::Profiler> gpu_profiler;
    bool astc_gpu_enabled{false};
    std::unique_ptr<AstcGpuDecoder> astc_decoder;
    std::future<std::unique_ptr<AstcGpuDecoder>> astc_decoder_future;
    bool astc_decoder_failed{false};
    [[nodiscard]] AstcGpuDecoder* AstcDecoder();
    AstcStandin astc_standin{AstcStandin::Rgba8};
    std::unique_ptr<BcGpuEncoder> bc_encoder;
    std::future<std::unique_ptr<BcGpuEncoder>> bc_encoder_future;
    bool bc_encoder_failed{false};
    [[nodiscard]] BcGpuEncoder* BcEncoder();
    std::unique_ptr<ScaledCopyGpu> scaled_copy;
    bool scaled_copy_attempted{false};
    [[nodiscard]] ScaledCopyGpu* ScaledCopy();
    std::unique_ptr<AstcBcTranscoder> astc_bc;
    std::future<std::unique_ptr<AstcBcTranscoder>> astc_bc_future;
    [[nodiscard]] AstcBcTranscoder* AstcBc();
    static constexpr size_t BC_SMALL_SCRATCH_COUNT = 4;
    static constexpr u64 BC_SMALL_SCRATCH_MAX_BYTES = u64{4} << 20;
    std::array<std::shared_ptr<BcScratch>, BC_SMALL_SCRATCH_COUNT> bc_scratch_ring;
    std::vector<std::shared_ptr<BcScratch>> bc_scratches;
    bool bc_scratch_failed_logged{false};
    [[nodiscard]] std::shared_ptr<BcScratch> AcquireBcScratchFrom(std::shared_ptr<BcScratch>& slot,
                                                                   u64 budget, u32 width,
                                                                   u32 height, u32 layers);
    [[nodiscard]] std::shared_ptr<BcScratch> AcquireBcScratch(u32 width, u32 height, u32 layers);
    [[nodiscard]] std::shared_ptr<BcScratch> AcquireBcScratchSlot(size_t slot, u32 width,
                                                                   u32 height, u32 layers);
    u64 bindless_storage_change_epoch{1};
    std::array<const Storage*, 4096> bindless_storage_changed{};
    void NoteBindlessStorageChanged(const Storage& s) noexcept {
        if (s.bindless_tracked_count == 0) {
            return;
        }
        bindless_storage_changed[(bindless_storage_change_epoch - 1) %
                                 bindless_storage_changed.size()] = &s;
        ++bindless_storage_change_epoch;
    }
    std::vector<std::shared_ptr<Storage>> bindless_layout_dirty;
    void NoteBindlessLayoutDirty(Storage& s) {
        if (s.bindless_active_count != 0 && !s.bindless_layout_queued && s.image &&
            s.current_layout != VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL &&
            s.current_layout != VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL) {
            s.bindless_layout_queued = true;
            bindless_layout_dirty.push_back(s.shared_from_this());
        }
    }
    u32 bc7_quality{BC7_QUALITY_DEFAULT};
    SmartBc smart_bc{};
    struct SmartBcCounts {
        std::array<std::atomic<u64>, 5> classes{};
        std::atomic<u64> scan_bytes{};
        std::atomic<u64> scan_ns{};
        std::atomic<u64> refits{};
        std::atomic<u64> pinned{};
    };
    SmartBcCounts smart_total;
    SmartBcCounts smart_window;
    Tegra::Texture::ASTC::Channels ClassifyStandin(const Storage& s, const u8* data, u64 size,
                                                   bool& empty);
    void ChooseSmartStandin(Storage& s);
    void SetStandin(Storage& s, AstcStandin standin);
    bool bc_timing{false};
    double bc_timestamp_period{1.0};
    u64 bc_timestamp_mask{~u64{0}};
    struct BcTimeWindow {
        std::atomic<u64> uploads{};
        std::atomic<u64> untimed{};
        std::atomic<u64> bytes{};
        std::atomic<u64> gpu_ns{};
        std::atomic<u64> max_ns{};
    } bc_window;
    u64 bc_window_first_present{};
    void CompleteBcTimes(const BcUploadTimes& times);
    void LogBcTimeWindow(u64 present);
    MovieNetwork movie_network;
    bool movie_network_time_logged{};
    void CompleteMovieNetworkTimes(const InFlight::MovieNetworkTimes& times);
    bool untile_gpu_enabled{false};
    std::unique_ptr<UntileGpu> untile_gpu;
    std::future<std::unique_ptr<UntileGpu>> untile_gpu_future;
    [[nodiscard]] UntileGpu* Untile();
    std::unique_ptr<AliasTransferGpu> alias_gpu;
    std::future<std::unique_ptr<AliasTransferGpu>> alias_gpu_future;
    [[nodiscard]] AliasTransferGpu* AliasGpu();
    [[nodiscard]] CounterEngine* Counters();
    bool WaitCompleted(u64 seq, std::chrono::milliseconds timeout);
    void WaitFlight(u64 seq);
    void WaitPreviousFlights(u64 seq);
    void WaitTimelines(std::span<const VkSemaphore> semaphores, std::span<const u64> values);
    VkResult WaitSubmittedTimeline(InFlight& flight, VkSemaphore semaphore, u64 value,
                                   bool poll_once = false);
    [[nodiscard]] VkResult WaitSubmittedFence(const vk::Fence& fence);

    void Enqueue(Command&& command, std::shared_ptr<InFlight> flight);
    void ReplayMain();
    void PlaceReplayThreads(bool reserve);
    void CompleteMain();
    void Dispatch(Command& command);
    void RetireCompleted();
    void FailFlight(InFlight& flight);
    void MarkSubmitted(InFlight& flight, VkSemaphore semaphore, u64 value);
    struct SubmitBatch {
        struct Entry {
            VkTimelineSemaphoreSubmitInfo timeline{};
            std::array<VkSemaphore, 16> signals{};
            std::array<u64, 16> signal_values{};
            std::vector<VkSemaphore> wait_semaphores;
            std::vector<u64> wait_values;
            std::vector<VkPipelineStageFlags> wait_stages;
            VkCommandBuffer cmd{VK_NULL_HANDLE};
            u32 signal_count{0};
            u64 flight_seq{0};
            InFlight* flight{nullptr};
            VkSemaphore queue_timeline{VK_NULL_HANDLE};
            u64 queue_signal_value{0};
            bool has_gpu_work{false};
        };
        struct Mark {
            InFlight* flight{};
            VkSemaphore semaphore{VK_NULL_HANDLE};
            u64 value{0};
        };
        std::vector<Entry> entries;
        std::vector<Mark> marks;
        std::chrono::steady_clock::time_point ready_since{};
        bool batching{false};
    } submit_batch;
    struct SubmitJob {
        std::vector<SubmitBatch::Entry> entries;
        std::vector<SubmitBatch::Mark> marks;
        std::vector<VkCommandBuffer> cmds;
        std::vector<VkSubmitInfo> submits;
        std::unique_ptr<SubmitJob> next;
        VkSemaphore prior_semaphore{VK_NULL_HANDLE};
        u64 prior_value{};
    };
    /// Test build only: what the submits cost, for each mode of StepDrawsAb.
    struct SubmitCosts {
        std::atomic<u64> calls{};
        std::atomic<u64> infos{};
        std::atomic<u64> waiting_infos{};
        std::atomic<u64> cmds{};
        std::atomic<u64> replay_ns{};
        std::atomic<u64> encode_ns{};
        std::atomic<u64> landing_ns{};
        std::atomic<u64> fences{};
        std::atomic<u64> idle_fences{};
        std::atomic<u64> fence_ns{};
        std::atomic<u64> fence_seq{};
        std::atomic<s64> fence_ready{};

        void Reset() {
            for (std::atomic<u64>* const value :
                 {&calls, &infos, &waiting_infos, &cmds, &replay_ns, &encode_ns, &landing_ns,
                  &fences, &idle_fences, &fence_ns}) {
                value->store(0, std::memory_order_relaxed);
            }
        }
    } submit_costs;
    /// A fence of the guest is recorded, with work of earlier submissions still in the batch.
    void NoteGuestFence(u64 seq);
    void NoteSubmitCosts(const SubmitJob& job, std::atomic<u64>& ns,
                         std::chrono::steady_clock::time_point begin);
    void LogSubmitCosts(u32 mode, u64 frames);
    std::atomic<VkResult> encode_error{VK_SUCCESS};
    std::unique_ptr<SubmitJob> failed_submits;
    bool async_submits_pending{};
    void FlushSubmitBatch();
    void FlushSubmitBatchAsync();
    void DeferEndCommandBuffer(VkCommandBuffer cmd);
    void NoteEncodeError(VkResult result) noexcept;
    [[nodiscard]] std::unique_ptr<SubmitJob> TakeSubmitBatch();
    void PrepareSubmitJob(SubmitJob& job);
    void RunSubmitJob(SubmitJob& job);
    void RunDeferredSubmit(std::unique_ptr<SubmitJob> job) noexcept;
    void FailSubmitJob(SubmitJob& job);
    void RestoreLastSubmit(const SubmitJob& job);
    [[nodiscard]] VkResult SettleDeferredSubmits();
    void NoteDeviceLost(const char* where);
    void NoteIfDeviceLost(const char* where);
    void DescribeDeviceFault();
    struct RetiredAddress {
        u64 serial;
        u64 guest;
        u64 device;
        u64 size;
        u64 last_use_seq;
        u64 destroyed_in_seq;
    };
    std::array<RetiredAddress, 64> retired_addresses{};
    u64 retired_address_count{0};

    QueueState& GetQueue(u32 index);
    DrawContext& GetDrawContext(u32 index);
    VkCommandBuffer AcquireCommandBuffer();

    void CreatePoolNow(const VC::PoolDesc& desc);
    void EnsureBacking(Pool& pool);
    [[nodiscard]] bool PrepareGuestVisibleBacking(Pool& pool);
    void UploadWholePools(std::span<Pool* const> targets);
    struct ChunkWindow {
        u8* host;
        u64 guest_low;
        u64 size;
    };
    [[nodiscard]] std::optional<ChunkWindow> ImportWindow(u64 address, u64 size, u8* host) const;
    struct PoolUpload {
        Pool* pool;
        u64 offset;
        u64 size;
    };
    bool UploadPoolRanges(std::span<const PoolUpload> ranges, bool in_use);
    VkResult ImportPoolBuffer(Pool& pool, u8* host, std::string& error);
    void PinImportedHost(Common::HostMemory*& memory, const void*& host, u64& size,
                         const void* range_host, u64 range_size);
    void UnpinImportedHost(Common::HostMemory*& memory, const void*& host, u64& size);
    void CreateTextureNow(const VC::TextureDesc& desc);
    [[nodiscard]] std::shared_ptr<Texture> BuildTexture(const VC::TextureDesc& desc);
    [[nodiscard]] std::shared_ptr<Texture> TargetAlias(const Texture& texture,
                                                       VC::RenderTargetRef& ref);
    std::map<std::tuple<u64, u32, u32, s32>, std::shared_ptr<Texture>> target_aliases;
    u64 next_alias_serial{~u64{0}};
    void DestroyNow(u64 serial);
    bool ResolveBuffer(u64 address, u64 size, Pool*& pool, u64& offset) const;
    [[nodiscard]] vk::Buffer CreateHostBuffer(VkDeviceSize size, VkBufferUsageFlags usage,
                                              MemoryUsage usage_hint,
                                              AllocationKind kind = AllocationKind::Other) const;
    void ImmediateSubmit(const std::function<void(vk::CommandBuffer)>& record);
    [[nodiscard]] const u8* GuestPointer(u64 address, u64 size) const;
    void CountHostRuns(u64 address, u64 size, u64& runs, u64& first_break) const;
    bool ImportSplitRuns(Pool& pool, std::string& error);

    void ProcessSubmit(CmdSubmit&& submit);
    void ProcessPresent(CmdPresent&& present);
    void PumpStreams(bool release_old);
    void NotifyEventCpuNow(const CmdEventCpu& command);
    void ExecutePresent(const VC::PresentRequest& request, InFlight& flight);
    [[nodiscard]] bool DependenciesKnown(const VC::Submission& submission,
                                         u64* missing = nullptr) const;
    void NoteUse(u64 serial, u64 seq);
    static void NoteUse(Pool& pool, u64 seq) noexcept {
        if (seq > pool.last_use_seq) {
            pool.last_use_seq = seq;
        }
    }
    static void NoteUse(Texture& texture, u64 seq) noexcept {
        if (seq > texture.last_use_seq) {
            texture.last_use_seq = seq;
        }
    }

    bool ResolveVirtualRange(const Pool& virtual_pool, u64 offset, u64 size, Pool*& physical,
                             u64& physical_offset) const;

    [[nodiscard]] bool StorageCurrent(const Storage& s, u64 seq, bool scaled_ok = false) const {
        return !s.sparse && s.contents_valid && !s.force_upload &&
               s.checked_seq == seq && s.scale_owner == nullptr &&
               (Rescale::NativeIsStale(s.scale_state) ? scaled_ok && s.HasNewerTwin() : bool(s.image)) &&
               s.linear_writeback_seq == 0 &&
               s.pool_index != nullptr && s.pool_index_epoch == storage_index_epoch &&
               static_cast<const PoolIndex*>(s.pool_index)->write_gen == s.pool_gen_seen;
    }

    [[nodiscard]] vk::Image TakeRecycledImage(const VkImageCreateInfo& info);
    [[nodiscard]] vk::Image TakeSupersededImage(const Storage& s);
    [[nodiscard]] ImageRecycleKey RecycleKeyOf(const Storage& s) const;
    void RemoveStorageSpan(const Storage& s);
    void NoteNewTarget(const Storage& s);
    void RecycleImage(Storage& s, u64 capacity);
    void TrimRecycledImages(u64 capacity, u64 presents);
    void ClearRecycledImages();
    bool EnsureImage(Storage& s);
    [[nodiscard]] const u8* GuestBytes(const Pool& pool, u64 offset, u64 size,
                                       Common::ScratchBuffer<u8>& scratch) const;
    void GatherVirtual(const Pool& pool, u64 offset, u64 size, u8* out) const;
    void MapVirtualNow(u64 pool_serial, const std::vector<VC::VirtualMapping>& mappings);
    [[nodiscard]] static bool VirtualRangeMapped(const Pool& virtual_pool, u64 offset, u64 size);
    void VerifySparse(Storage& s);
    bool VerifySparseTile(Storage& s, const Pool& virtual_pool, u32 id);
    void NotifyCpuWriteNow(u64 address, u64 size, bool host_write = false);
    void FlushedRuns(Pool& pool, u64 begin, u64 size, std::vector<std::pair<u64, u64>>& runs);
    void NotifyHostWriteNow(u64 address, u64 size);
    void NotifyTextureWrittenNow(u64 texture_serial);
    bool SettleLinearWriteback(Storage& s);
    void DetectGuestChange(Storage& s, u64 seq);
    bool TakePoolCpuWrites(Pool& pool);
    void ArmPoolMirrorPages(Pool& pool, u64 first_page, u64 last_page);
    /// Arms a range that is about to be uploaded, except for its hot pages.
    void ArmMirrorPagesForUpload(Pool& pool, u64 first_page, u64 last_page, u32 stamp);
    /// Whether the page stays writable. It is then only up to date until the next wait.
    [[nodiscard]] static bool MirrorPageStaysUnarmed(Pool& pool, u64 index, u32 stamp);
    /// Whether the page was already checked in this submission. A hot page has to be checked again
    /// after a wait, as the guest may have written to it before it let the wait pass.
    [[nodiscard]] bool MirrorPageChecked(const Pool::MirrorPage& page, u32 stamp) const noexcept {
        return page.valid && page.checked == stamp &&
               (!page.heat.Hot() || page.waits == waits_passed);
    }
    /// Counts waits for events and syncs.
    u32 waits_passed{};
    [[nodiscard]] static bool PoolWrittenSince(const Pool& pool, u64 offset, u64 size, u32 gen);
    [[nodiscard]] bool StorageNeedsCommands(Storage& s, bool will_overwrite, u64 seq,
                                            bool scaled_ok = false);

    [[nodiscard]] Rescale::Factor RescaleFactor() const noexcept {
        return Rescale::CurrentFactor();
    }
    [[nodiscard]] Rescale::Shape RescaleShapeOf(const Storage& s, bool alias) const;
    [[nodiscard]] Storage* ScaledTwinOf(Storage& s);
    [[nodiscard]] std::shared_ptr<Texture> ScaledTextureOf(Texture& texture);
    Rescale::SceneSizes rescale_scene_sizes;
    bool DownscaleNow(Storage& s);
    void RecordScaleBlit(vk::CommandBuffer cmd, Storage& native, bool to_scaled) const;
    void FlushTextureNow(CmdFlushTexture& command);
    void ArmGpuTakeover(Storage& s);
    [[nodiscard]] bool GuestRewroteGpuImage(Storage& s, u64 begin, u64 end, const char*& how);
    void HintColdGuestSpan(const Pool& pool, u64 offset, u64 size) const;

    void CacheStorage(const StorageKey& key, const std::shared_ptr<Storage>& storage);
    void SwapStorageSlots(size_t a, size_t b);
    void AccountImage(Storage& storage);
    void UnaccountImage(Storage& storage);
    void DropResident(Storage& storage);
    void UncacheStorage(Storage& storage);
    void TrimStorageCache(bool at_present = false, u64 retire_seq = 0);
    bool TrimResidentImages(const StorageTrimPlan& plan, bool at_present, u64 retire_seq);
    void ReclaimForImage(const Storage& s);
    u64 ReclaimSuperseded(u64 needed);
    [[nodiscard]] bool StorageSuperseded(const Storage& s) const;
    [[nodiscard]] static bool CanRestoreFrom(const Storage& source, const Storage& target);
    [[nodiscard]] static bool SharesTexels(const Storage& source, const Storage& target);
    [[nodiscard]] bool PinnedTargetReleasable(const Storage& s) const;
    [[nodiscard]] bool PinnedTargetSuperseded(const Storage& s) const;
    [[nodiscard]] bool PinnedReadsDone(Storage& s, u64 received_seq) const;
    [[nodiscard]] bool ShouldReturnToDevice(const Storage& s) const;
    void NoteReturnedToDevice(const Storage& s);
    void NoteStorageUse();
    void LogStorageCensus();
    void EvictPoolStorages(u64 pool_serial);
    [[nodiscard]] std::string DescribeUnresolved(u64 address, u64 size) const;
};

}
