// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <ranges>
#include "common/algorithm.h"
#include "common/alignment.h"
#include "common/assert.h"
#include "common/logging.h"
#include "core/core.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/engines/maxwell_dma.h"
#include "video_core/engines/maxwell_dma_const_a.h"
#include "video_core/gpu_split.h"
#include "video_core/guest_memory.h"
#include "video_core/memory_manager.h"
#include "video_core/renderer_base.h"
#include "video_core/textures/decoders.h"

namespace Tegra::Engines {

using namespace Texture;

namespace {

/// The slice of a volume a copy starts in. A layer the surface doesn't have is ignored.
[[nodiscard]] u32 OriginZ(const DMA::Parameters& params) {
    return params.layer < params.depth ? params.layer : 0;
}

/// The lowest address of `lines` lines, the first one at `address`: with a negative pitch each line
/// is below the one before.
[[nodiscard]] GPUVAddr LowestLine(GPUVAddr address, s32 pitch, u32 lines) {
    return pitch < 0 && lines != 0 ? address - u64{lines - 1} * static_cast<u64>(-s64{pitch})
                                   : address;
}

/// How many of `lines` lines, the first one at `origin_y` of the slice OriginZ gives, the surface
/// has. Those past the bottom of a slice go on in the next one.
[[nodiscard]] u32 LinesInSurface(const DMA::Parameters& params, u32 origin_y, u32 lines) {
    const u64 available = u64{params.height - origin_y} * (params.depth - OriginZ(params));
    return static_cast<u32>((std::min)(u64{lines}, available));
}

/// The pitch side of a copy. A row can be wider than the pitch: the last one then ends past
/// pitch * lines, and each overlaps the one after it in memory.
struct PitchLines {
    size_t pitch;     ///< Bytes from a line to the next, up or down
    size_t row_bytes; ///< Bytes of a line, and at least the pitch
    u32 lines;        ///< Not zero
    bool down;        ///< The pitch is negative: the first line is the highest

    PitchLines(s32 signed_pitch, size_t copied_bytes, u32 lines_)
        : pitch{static_cast<size_t>(std::abs(s64{signed_pitch}))},
          row_bytes{(std::max)(pitch, copied_bytes)}, lines{lines_}, down{signed_pitch < 0} {}

    /// Bytes from the lowest line to the end of the highest.
    [[nodiscard]] size_t GuestSize() const {
        return pitch * (lines - 1) + row_bytes;
    }
    /// Bytes of the lines set aside, whole and without overlap.
    [[nodiscard]] size_t StagingSize() const {
        return row_bytes * lines;
    }
    /// Where a line starts, from the lowest one.
    [[nodiscard]] size_t LineOffset(size_t line) const {
        return (down ? lines - 1 - line : line) * pitch;
    }
    void Gather(std::span<u8> staging, std::span<const u8> guest) const {
        for (size_t line = 0; line < lines; ++line) {
            std::memcpy(staging.data() + line * row_bytes, guest.data() + LineOffset(line),
                        row_bytes);
        }
    }
    /// Writes `bytes` of each line in the order the copy goes: of overlapping rows, the later one
    /// stays.
    void Scatter(std::span<u8> guest, std::span<const u8> staging, size_t bytes) const {
        for (size_t line = 0; line < lines; ++line) {
            std::memcpy(guest.data() + LineOffset(line), staging.data() + line * row_bytes, bytes);
        }
    }
};

} // Anonymous namespace

MaxwellDMA::MaxwellDMA(MemoryManager& memory_manager_)
    : memory_manager{memory_manager_}
{
    execution_mask.reset();
    execution_mask[offsetof(Regs, launch_dma) / sizeof(u32)] = true;
}

MaxwellDMA::~MaxwellDMA() = default;

void MaxwellDMA::BindRasterizer(VideoCore::RasterizerInterface* rasterizer_) {
    rasterizer = rasterizer_;
}

void MaxwellDMA::WriteRegister(std::span<u32, RegisterCount> registers, u32 method,
                               u32 value) noexcept {
    if (method >= RegisterCount) {
        return;
    }
    registers[method] = value;
    constexpr u32 dst_origin_packed =
        (offsetof(Regs, dst_params) + offsetof(DMA::Parameters, origin)) / sizeof(u32);
    constexpr u32 src_origin_packed =
        (offsetof(Regs, src_params) + offsetof(DMA::Parameters, origin)) / sizeof(u32);
    constexpr u32 src_x_method = offsetof(Regs, src_origin_x) / sizeof(u32);
    constexpr u32 src_y_method = offsetof(Regs, src_origin_y) / sizeof(u32);
    constexpr u32 dst_x_method = offsetof(Regs, dst_origin_x) / sizeof(u32);
    constexpr u32 dst_y_method = offsetof(Regs, dst_origin_y) / sizeof(u32);
    switch (method) {
    case dst_origin_packed:
        registers[dst_x_method] = value & 0xFFFFU;
        registers[dst_y_method] = value >> 16;
        break;
    case src_origin_packed:
        registers[src_x_method] = value & 0xFFFFU;
        registers[src_y_method] = value >> 16;
        break;
    case src_x_method:
        registers[src_origin_packed] =
            (registers[src_origin_packed] & 0xFFFF0000U) | (value & 0xFFFFU);
        break;
    case src_y_method:
        registers[src_origin_packed] = (registers[src_origin_packed] & 0x0000FFFFU) | (value << 16);
        break;
    case dst_x_method:
        registers[dst_origin_packed] =
            (registers[dst_origin_packed] & 0xFFFF0000U) | (value & 0xFFFFU);
        break;
    case dst_y_method:
        registers[dst_origin_packed] = (registers[dst_origin_packed] & 0x0000FFFFU) | (value << 16);
        break;
    default:
        break;
    }
}

void MaxwellDMA::SyncLegacyOrigins(std::span<u32, RegisterCount> registers) noexcept {
    constexpr u32 dst_origin_packed =
        (offsetof(Regs, dst_params) + offsetof(DMA::Parameters, origin)) / sizeof(u32);
    constexpr u32 src_origin_packed =
        (offsetof(Regs, src_params) + offsetof(DMA::Parameters, origin)) / sizeof(u32);
    constexpr u32 src_x_method = offsetof(Regs, src_origin_x) / sizeof(u32);
    constexpr u32 src_y_method = offsetof(Regs, src_origin_y) / sizeof(u32);
    constexpr u32 dst_x_method = offsetof(Regs, dst_origin_x) / sizeof(u32);
    constexpr u32 dst_y_method = offsetof(Regs, dst_origin_y) / sizeof(u32);
    if (registers[dst_x_method] == 0 && registers[dst_y_method] == 0 &&
        registers[dst_origin_packed] != 0) {
        registers[dst_x_method] = registers[dst_origin_packed] & 0xFFFFU;
        registers[dst_y_method] = registers[dst_origin_packed] >> 16;
    }
    if (registers[src_x_method] == 0 && registers[src_y_method] == 0 &&
        registers[src_origin_packed] != 0) {
        registers[src_x_method] = registers[src_origin_packed] & 0xFFFFU;
        registers[src_y_method] = registers[src_origin_packed] >> 16;
    }
}

MaxwellDMA::LaunchWrites MaxwellDMA::WritesOfLaunch(std::span<const u32, RegisterCount> registers) {
    const auto word = [registers](size_t offset) { return registers[offset / sizeof(u32)]; };
    const auto address = [&word](size_t offset) {
        return static_cast<GPUVAddr>(PackedGPUVAddr{word(offset), word(offset + sizeof(u32))});
    };
    // The power of two bytes a swizzling copy moves per element (as the copies compute it).
    const auto bpp_shift = [](auto... values) {
        return Common::FoldRight(
            4U, [](u32 x, u32 y) { return (std::min)(x, static_cast<u32>(std::countr_zero(y))); },
            static_cast<u32>(values)...);
    };
    LaunchWrites writes{};
    const auto launch = std::bit_cast<LaunchDMA>(word(offsetof(Regs, launch_dma)));
    if (launch.semaphore_type == LaunchDMA::SemaphoreType::RELEASE_ONE_WORD_SEMAPHORE) {
        writes.semaphore = {address(offsetof(Regs, semaphore)), sizeof(u32)};
    } else if (launch.semaphore_type == LaunchDMA::SemaphoreType::RELEASE_FOUR_WORD_SEMAPHORE) {
        writes.semaphore = {address(offsetof(Regs, semaphore)), 4 * sizeof(u32)};
    }
    const GPUVAddr in = address(offsetof(Regs, offset_in));
    const GPUVAddr out = address(offsetof(Regs, offset_out));
    const s32 pitch_out = static_cast<s32>(word(offsetof(Regs, pitch_out)));
    const u32 length = word(offsetof(Regs, line_length_in));
    const u32 lines = word(offsetof(Regs, line_count));
    RemapConst remap;
    std::memcpy(&remap, &registers[offsetof(Regs, remap_const) / sizeof(u32)], sizeof(remap));
    DMA::Parameters dst;
    std::memcpy(&dst, &registers[offsetof(Regs, dst_params) / sizeof(u32)], sizeof(dst));
    DMA::Parameters src;
    std::memcpy(&src, &registers[offsetof(Regs, src_params) / sizeof(u32)], sizeof(src));
    const u32 src_origin_x = word(offsetof(Regs, src_origin_x));
    const u32 dst_origin_x = word(offsetof(Regs, dst_origin_x));
    const u32 effective_src_x = src_origin_x != 0 ? src_origin_x : src.origin.x.Value();
    const u32 effective_dst_x = dst_origin_x != 0 ? dst_origin_x : dst.origin.x.Value();
    const bool remapping = launch.remap_enable != 0;
    const u32 base_bpp = !remapping ? 1U
                                    : (remap.num_dst_components_minus_one + 1) *
                                          (remap.component_size_minus_one + 1);
    if (launch.multi_line_enable) {
        const bool src_pitch = launch.src_memory_layout == LaunchDMA::MemoryLayout::PITCH;
        const bool dst_pitch = launch.dst_memory_layout == LaunchDMA::MemoryLayout::PITCH;
        if (!dst_pitch) {
            // Swizzled into the destination surface (CopyBlockLinearToBlockLinear,
            // CopyPitchToBlockLinear, or the texture cache's BufferToImage).
            u32 shift = 0;
            if (!remapping) {
                shift = src_pitch ? bpp_shift(dst.width, length, effective_dst_x, out)
                                  : bpp_shift(src.width, dst.width, length, effective_src_x,
                                              effective_dst_x, in, out);
            }
            writes.destination = {out, CalculateSize(true, base_bpp << shift, dst.width >> shift,
                                                     dst.height, dst.depth, dst.block_size.height,
                                                     dst.block_size.depth)};
        } else if (!src_pitch) {
            // Lines the pitch apart (CopyBlockLinearToPitch, or the cache's ImageToBuffer).
            const u64 pitch = static_cast<u64>(std::abs(s64{pitch_out}));
            writes.destination = {LowestLine(out, pitch_out, lines),
                                  (std::max)(pitch, u64{length} * base_bpp) * lines};
        } else if (lines != 0 && length != 0) {
            // Lines from the first to the last, whichever way the pitch goes.
            const s64 last = s64{lines - 1} * pitch_out;
            const u64 span = static_cast<u64>(last < 0 ? -last : last);
            writes.destination = {last < 0 ? out - span : out, span + length};
        }
    } else if (length != 0) {
        if (remapping && remap.dst_x == RemapConst::Swizzle::CONST_A) {
            // A fill: BufferClear counts words, the guest memory write takes length components.
            writes.destination = {out, u64{length} * sizeof(u32)};
        } else {
            // A copy; with a block linear page kind on either side, in 16-byte pieces swizzled
            // within their 512-byte blocks.
            const GPUVAddr begin = out & ~GPUVAddr{0x1ff};
            const GPUVAddr end = Common::AlignUp(out + length, GPUVAddr{0x200});
            writes.destination = {begin, end - begin};
        }
    }
    return writes;
}

MaxwellDMA::WriteRange MaxwellDMA::SourceOfLaunch() const {
    const LaunchDMA& launch = regs.launch_dma;
    const GPUVAddr in = regs.offset_in;
    const u64 length = regs.line_length_in;
    const u64 lines = regs.line_count;
    const auto& remap = regs.remap_const;
    const bool remapping = launch.remap_enable != 0;
    if (!launch.multi_line_enable) {
        if (length == 0 || (remapping && remap.dst_x == RemapConst::Swizzle::CONST_A)) {
            return {};
        }
        // As the destination: in 16-byte pieces swizzled within their 512-byte blocks.
        const GPUVAddr begin = in & ~GPUVAddr{0x1ff};
        return {begin, Common::AlignUp(in + length, GPUVAddr{0x200}) - begin};
    }
    const u32 bpp = !remapping ? 1U
                               : (remap.num_dst_components_minus_one + 1) *
                                     (remap.component_size_minus_one + 1);
    if (launch.src_memory_layout == LaunchDMA::MemoryLayout::BLOCKLINEAR) {
        const DMA::Parameters& src = regs.src_params;
        return {in, CalculateSize(true, bpp, src.width, src.height, src.depth,
                                  src.block_size.height, src.block_size.depth)};
    }
    if (length == 0 || lines == 0) {
        return {};
    }
    const s64 pitch = static_cast<s32>(regs.pitch_in);
    const s64 last = static_cast<s64>(lines - 1) * pitch;
    const u64 span = static_cast<u64>(std::abs(last));
    // CopyPitchToBlockLinear reads the last line's whole pitch.
    const u64 line = launch.dst_memory_layout == LaunchDMA::MemoryLayout::PITCH
                         ? length
                         : (std::max)(static_cast<u64>(std::abs(pitch)), length * bpp);
    return {last < 0 ? in - span : in, span + line};
}

void MaxwellDMA::ConsumeSinkImpl(Core::System& system) {
    for (auto [method, value] : method_sink) {
        WriteRegister(regs.reg_array, method, value);
    }
    method_sink.clear();
}

void MaxwellDMA::CallMethod(Core::System& system, u32 method, u32 method_argument, bool is_last_call) {
    if (method >= NUM_REGS) {
        // Ampere copy (Switch 2) can use methods past this register file; don't write past it.
        LOG_DEBUG(HW_GPU, "Ignoring MaxwellDMA method {:#x} past the register file", method);
        return;
    }

    WriteRegister(regs.reg_array, method, method_argument);

    if (method == offsetof(Regs, launch_dma) / sizeof(u32)) {
        Launch();
    }
}

void MaxwellDMA::CallMultiMethod(Core::System& system, u32 method, const u32* base_start, u32 amount, u32 methods_pending) {
    for (u32 i = 0; i < amount; ++i) {
        CallMethod(system, method, base_start[i], methods_pending - i <= 1);
    }
}

void MaxwellDMA::Launch() {
    LOG_TRACE(HW_GPU, "DMA copy {:#x} -> {:#x}", static_cast<GPUVAddr>(regs.offset_in), GPUVAddr(regs.offset_out));
    // EDEN_NX2_TRACE_DST=<hex>: also log copies writing within 32 MiB above that GPU address.
    static const u64 trace_destination = [] {
        const char* value = std::getenv("EDEN_NX2_TRACE_DST");
        return value != nullptr ? std::strtoull(value, nullptr, 16) : 0ULL;
    }();
    if (trace_destination != 0 && GPUVAddr(regs.offset_out) >= trace_destination &&
        GPUVAddr(regs.offset_out) < trace_destination + (32ULL << 20)) {
        static u32 traced_destination{};
        if (traced_destination++ < 40) {
            LOG_INFO(HW_GPU,
                     "nx2 DMA to traced dst: {:#x} -> {:#x} lines={} length={} pitch in={:#x} "
                     "out={:#x} launch={:#x} src_layout={} dst_layout={}",
                     static_cast<GPUVAddr>(regs.offset_in), GPUVAddr(regs.offset_out),
                     regs.line_count, regs.line_length_in, regs.pitch_in, regs.pitch_out,
                     regs.reg_array[0xc0], regs.launch_dma.src_memory_layout.Value() == LaunchDMA::MemoryLayout::PITCH ? "pitch" : "block",
                     regs.launch_dma.dst_memory_layout.Value() == LaunchDMA::MemoryLayout::PITCH ? "pitch" : "block");
        }
    }
    if (static const bool trace = std::getenv("EDEN_NX2_RT_TRACE") != nullptr; trace) {
        static u32 traced{};
        if (traced++ < 64) {
            LOG_INFO(HW_GPU, "nx2 DMA {:#x} -> {:#x} lines={} length={} launch={:#x}",
                     static_cast<GPUVAddr>(regs.offset_in), GPUVAddr(regs.offset_out),
                     regs.line_count, regs.line_length_in, regs.reg_array[0xc0]);
        }
    }

    // TODO(Subv): Perform more research and implement all features of this engine.
    const LaunchDMA& launch = regs.launch_dma;
    ASSERT(launch.interrupt_type == LaunchDMA::InterruptType::NONE);

    // Copies through guest memory, or through buffers filled from it.
    if (auto& split = VideoCommon::GpuSplit::Get(); !split.AcquiredReleasesLanded()) {
        const auto writes = WritesOfLaunch(regs.reg_array);
        const auto source = SourceOfLaunch();
        split.LandAcquiredReleases(*rasterizer, memory_manager, writes.destination.address,
                                   writes.destination.size);
        split.LandAcquiredReleases(*rasterizer, memory_manager, source.address, source.size);
    }

    if (launch.multi_line_enable) {
        const bool is_src_pitch = launch.src_memory_layout == LaunchDMA::MemoryLayout::PITCH;
        const bool is_dst_pitch = launch.dst_memory_layout == LaunchDMA::MemoryLayout::PITCH;
        memory_manager.FlushCaching();
        if (!is_src_pitch && !is_dst_pitch) {
            // If both the source and the destination are in block layout, assert.
            CopyBlockLinearToBlockLinear();
            ReleaseSemaphore();
            return;
        }

        if (is_src_pitch && is_dst_pitch) {
            for (u32 line = 0; line < regs.line_count; ++line) {
                const GPUVAddr source_line =
                    regs.offset_in + static_cast<size_t>(line) * regs.pitch_in;
                const GPUVAddr dest_line =
                    regs.offset_out + static_cast<size_t>(line) * regs.pitch_out;
                memory_manager.CopyBlock(dest_line, source_line, regs.line_length_in);
            }
        } else {
            if (!is_src_pitch && is_dst_pitch) {
                CopyBlockLinearToPitch();
            } else {
                CopyPitchToBlockLinear();
            }
        }
    } else {
        // TODO: allow multisized components.
        auto& accelerate = rasterizer->AccessAccelerateDMA();
        const bool is_const_a_dst = regs.remap_const.dst_x == RemapConst::Swizzle::CONST_A;
        if (regs.launch_dma.remap_enable != 0 && is_const_a_dst) {
            const u32 component_size = regs.remap_const.component_size_minus_one + 1;
            ASSERT(component_size == 1 || component_size == 2 || component_size == 4);
            const bool tells_buffers =
                component_size == 4 &&
                !accelerate.BufferClear(regs.offset_out, regs.line_length_in,
                                        regs.remap_const.remap_consta_value);
            read_buffer.resize_destructive(regs.line_length_in * sizeof(u32));
            std::ranges::fill(std::span<u32>(reinterpret_cast<u32*>(read_buffer.data()), regs.line_length_in),
                              ExpandConstA(regs.remap_const.remap_consta_value, component_size));
            memory_manager.WriteBlockUnsafe(regs.offset_out, reinterpret_cast<u8*>(read_buffer.data()), static_cast<size_t>(regs.line_length_in) * component_size);
            if (tells_buffers) {
                // The host couldn't fill them, which is rare: they take the words from guest
                // memory. The same bytes go there twice, so that the usual path stays one write.
                memory_manager.WriteBlock(regs.offset_out, read_buffer.data(),
                                          regs.line_length_in * sizeof(u32),
                                          VideoCommon::CacheType::BufferCache);
            }
        } else {
            memory_manager.FlushCaching();
            const auto convert_linear_2_blocklinear_addr = [](u64 address) {
                return (address & ~0x1f0ULL) | ((address & 0x40) >> 2) | ((address & 0x10) << 1) |
                       ((address & 0x180) >> 1) | ((address & 0x20) << 3);
            };
            const auto src_kind = memory_manager.GetPageKind(regs.offset_in);
            const auto dst_kind = memory_manager.GetPageKind(regs.offset_out);
            const bool is_src_pitch = IsPitchKind(src_kind);
            const bool is_dst_pitch = IsPitchKind(dst_kind);
            if (!is_src_pitch && is_dst_pitch) {
                UNIMPLEMENTED_IF(regs.offset_in % 16 != 0);
                UNIMPLEMENTED_IF(regs.offset_out % 16 != 0);
                read_buffer.resize_destructive(16);
                for (u32 offset = 0; offset < regs.line_length_in; offset += 16) {
                    // The last step copies only what is left of the line: a block linear 16-byte
                    // unit stays contiguous, so a partial one is its first bytes.
                    const u32 size = std::min(16U, regs.line_length_in - offset);
                    Tegra::Memory::GpuGuestMemoryScoped<
                        u8, Tegra::Memory::GuestMemoryFlags::SafeReadCachedWrite>
                        tmp_write_buffer(memory_manager,
                                         convert_linear_2_blocklinear_addr(regs.offset_in + offset),
                                         size, &read_buffer);
                    tmp_write_buffer.SetAddressAndSize(regs.offset_out + offset, size);
                }
            } else if (is_src_pitch && !is_dst_pitch) {
                UNIMPLEMENTED_IF(regs.offset_in % 16 != 0);
                UNIMPLEMENTED_IF(regs.offset_out % 16 != 0);
                read_buffer.resize_destructive(16);
                for (u32 offset = 0; offset < regs.line_length_in; offset += 16) {
                    const u32 size = std::min(16U, regs.line_length_in - offset);
                    Tegra::Memory::GpuGuestMemoryScoped<
                        u8, Tegra::Memory::GuestMemoryFlags::SafeReadCachedWrite>
                        tmp_write_buffer(memory_manager, regs.offset_in + offset, size,
                                         &read_buffer);
                    tmp_write_buffer.SetAddressAndSize(
                        convert_linear_2_blocklinear_addr(regs.offset_out + offset), size);
                }
            } else {
                const u32 size = regs.line_length_in;
                if (memory_manager.MaxContinuousRange(regs.offset_in, size) != size ||
                    memory_manager.MaxContinuousRange(regs.offset_out, size) != size) {
                    // Buffers may hold it, but not as one span of device memory. The write tells
                    // them itself: skip_cpu_inner_invalidation would drop a cached one.
                    if (static u32 logged{}; logged < 8) {
                        ++logged;
                        LOG_INFO(HW_GPU,
                                 "DMA copy {:#x} -> {:#x}, {:#x} bytes: not one range of device "
                                 "memory on each side, copied through guest memory",
                                 GPUVAddr(regs.offset_in), GPUVAddr(regs.offset_out), size);
                    }
                    read_buffer.resize_destructive(size);
                    memory_manager.ReadBlock(regs.offset_in, read_buffer.data(), size);
                    // Images and owed list words that the copy covers only in part: guest memory
                    // gets the rest of them, which only the GPU has, before the write.
                    memory_manager.FlushRegion(regs.offset_out, size);
                    memory_manager.WriteBlock(regs.offset_out, read_buffer.data(), size);
                } else if (!accelerate.BufferCopy(regs.offset_in, regs.offset_out, size)) {
                    Tegra::Memory::GpuGuestMemoryScoped<
                        u8, Tegra::Memory::GuestMemoryFlags::SafeReadCachedWrite>
                        tmp_write_buffer(memory_manager, regs.offset_in, regs.line_length_in,
                                         &read_buffer);
                    tmp_write_buffer.SetAddressAndSize(regs.offset_out, regs.line_length_in);
                }
            }
        }
    }

    ReleaseSemaphore();
}

void MaxwellDMA::ApplyAcceleratedRemapRows(std::span<u8> dst, u32 width_pixels, u32 height,
                                           u32 pitch, DMA::RemapKind kind) noexcept {
    if (kind == DMA::RemapKind::Identity || width_pixels == 0 || height == 0) {
        return;
    }
    const u64 row_bytes = u64{width_pixels} * sizeof(u32);
    if (pitch < row_bytes) {
        return;
    }
    const bool rotate_right = kind == DMA::RemapKind::RotateRight1;
    for (u32 y = 0; y < height; ++y) {
        const u64 row_offset = u64{y} * pitch;
        if (row_offset + row_bytes > dst.size()) {
            break;
        }
        u8* row = dst.data() + row_offset;
        for (u32 x = 0; x < width_pixels; ++x) {
            u32 word{};
            std::memcpy(&word, row + u64{x} * sizeof(u32), sizeof(u32));
            word = rotate_right ? std::rotl(word, 8) : std::rotr(word, 8);
            std::memcpy(row + u64{x} * sizeof(u32), &word, sizeof(u32));
        }
    }
}

void MaxwellDMA::CopyBlockLinearToPitch() {
    const bool is_remapping = regs.launch_dma.remap_enable != 0;
    const std::optional<AcceleratedRemap> remap_info =
        !is_remapping ? std::optional<AcceleratedRemap>{AcceleratedRemap{1U, DMA::RemapKind::Identity}}
                      : ClassifyAcceleratedRemap(regs.remap_const);

    u32 bytes_per_pixel = remap_info ? remap_info->bytes_per_pixel : 1U;
    DMA::ImageOperand src_operand;
    src_operand.bytes_per_pixel = bytes_per_pixel;
    src_operand.params = regs.src_params;
    src_operand.address = regs.offset_in;
    src_operand.remap = remap_info ? remap_info->kind : DMA::RemapKind::Identity;
    src_operand.origin_x = regs.src_origin_x;
    src_operand.origin_y = regs.src_origin_y;

    DMA::BufferOperand dst_operand;
    dst_operand.pitch = static_cast<u32>(std::abs(s64{regs.pitch_out}));
    dst_operand.width = regs.line_length_in;
    dst_operand.height = regs.line_count;
    dst_operand.address = regs.offset_out;
    // The texture cache copies from the first slice only.
    const u32 z_offset = OriginZ(regs.src_params);
    if (remap_info && regs.pitch_out > 0 && z_offset == 0) {
        DMA::ImageCopy copy_info{};
        copy_info.length_x = regs.line_length_in;
        copy_info.length_y = regs.line_count;
        auto& accelerate = rasterizer->AccessAccelerateDMA();
        if (accelerate.ImageToBuffer(copy_info, src_operand, dst_operand)) {
            return;
        }
    }

    UNIMPLEMENTED_IF(regs.src_params.block_size.width != 0);

    // Deswizzle the input and copy it over.
    const DMA::Parameters& src_params = regs.src_params;

    const u32 num_remap_components = regs.remap_const.num_dst_components_minus_one + 1;
    const u32 remap_components_size = regs.remap_const.component_size_minus_one + 1;

    const u32 base_bpp = !is_remapping ? 1U : num_remap_components * remap_components_size;

    u32 width = src_params.width;
    u32 x_elements = regs.line_length_in;
    u32 x_offset = regs.src_origin_x;
    const u32 y_offset = regs.src_origin_y;
    u32 bpp_shift = 0U;
    if (!is_remapping) {
        bpp_shift = Common::FoldRight(
            4U, [](u32 x, u32 y) { return (std::min)(x, static_cast<u32>(std::countr_zero(y))); },
            width, x_elements, x_offset, static_cast<u32>(regs.offset_in));
        width >>= bpp_shift;
        x_elements >>= bpp_shift;
        x_offset >>= bpp_shift;
    }

    bytes_per_pixel = base_bpp << bpp_shift;
    const u32 height = src_params.height;
    if (x_offset >= width || y_offset >= height) {
        LOG_WARNING(HW_GPU, "Skipping DMA copy with origin outside the source surface");
        return;
    }
    x_elements = (std::min)(x_elements, width - x_offset);
    const u32 depth = src_params.depth;
    const u32 block_height = src_params.block_size.height;
    const u32 block_depth = src_params.block_size.depth;
    const size_t src_size =
        CalculateSize(true, bytes_per_pixel, width, height, depth, block_height, block_depth);

    // Only the lines the surface has are written.
    const u32 lines = LinesInSurface(src_params, y_offset, regs.line_count);
    if (lines == 0) {
        return;
    }
    const size_t copied_bytes = size_t{x_elements} * bytes_per_pixel;
    const PitchLines dst_lines{regs.pitch_out, copied_bytes, lines};
    const size_t dst_size = dst_lines.GuestSize();
    const bool staged = dst_lines.down || copied_bytes > dst_lines.pitch;

    // Before the read below, which can flush a GPU-written image and clear what this checks.
    const bool src_native = NativeTilingAt(src_operand.address, src_size);
    Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::SafeRead> tmp_read_buffer(
        memory_manager, src_operand.address, src_size, &read_buffer);
    Tegra::Memory::GpuGuestMemoryScoped<u8, Tegra::Memory::GuestMemoryFlags::UnsafeReadCachedWrite>
        tmp_write_buffer(memory_manager, LowestLine(regs.offset_out, regs.pitch_out, lines),
                         dst_size, &write_buffer);
    // Lines that go down or overlap are put in order aside.
    std::span<u8> output{tmp_write_buffer.data(), dst_size};
    u32 output_pitch = dst_operand.pitch;
    if (staged) {
        intermediate_buffer.resize_destructive(dst_lines.StagingSize());
        output = {intermediate_buffer.data(), dst_lines.StagingSize()};
        output_pitch = static_cast<u32>(dst_lines.row_bytes);
    }

    UnswizzleSubrect(output, tmp_read_buffer, bytes_per_pixel, width, height, depth, x_offset,
                     y_offset, x_elements, lines, block_height, block_depth, output_pitch,
                     src_native, z_offset);
    if (remap_info && remap_info->kind != DMA::RemapKind::Identity) {
        ApplyAcceleratedRemapRows(output, x_elements, lines, output_pitch, remap_info->kind);
    }
    if (staged) {
        dst_lines.Scatter({tmp_write_buffer.data(), dst_size}, output, copied_bytes);
    }
}

bool MaxwellDMA::NativeTilingAt(GPUVAddr address, size_t size) {
    // An image the texture cache reads in the Maxwell GOB order (TotK's movie textures, which
    // the game fills with pitch-to-block copies each frame) is written in that order too, and so
    // is memory no image covers yet in a title whose hinted textures all take that order.
    return memory_manager.UsesNativeGobOrder() &&
           !rasterizer->AccessAccelerateDMA().UsesMaxwellGobLayout(address, size);
}

void MaxwellDMA::CopyPitchToBlockLinear() {
    UNIMPLEMENTED_IF_MSG(regs.dst_params.block_size.width != 0, "Block width is not one");

    const bool is_remapping = regs.launch_dma.remap_enable != 0;
    const u32 num_remap_components = regs.remap_const.num_dst_components_minus_one + 1;
    const u32 remap_components_size = regs.remap_const.component_size_minus_one + 1;
    const std::optional<AcceleratedRemap> accelerated =
        !is_remapping ? std::optional<AcceleratedRemap>{AcceleratedRemap{1U, DMA::RemapKind::Identity}}
                      : ClassifyAcceleratedRemap(regs.remap_const);

    u32 bytes_per_pixel = accelerated ? accelerated->bytes_per_pixel : 1U;
    // The texture cache copies to the first slice only.
    const u32 z_offset = OriginZ(regs.dst_params);
    if (accelerated && accelerated->kind == DMA::RemapKind::Identity && regs.pitch_in > 0 &&
        z_offset == 0) {
        DMA::ImageOperand dst_operand;
        dst_operand.bytes_per_pixel = bytes_per_pixel;
        dst_operand.params = regs.dst_params;
        dst_operand.address = regs.offset_out;
        dst_operand.origin_x = regs.dst_origin_x;
        dst_operand.origin_y = regs.dst_origin_y;
        DMA::BufferOperand src_operand;
        src_operand.pitch = regs.pitch_in;
        src_operand.width = regs.line_length_in;
        src_operand.height = regs.line_count;
        src_operand.address = regs.offset_in;
        DMA::ImageCopy copy_info{};
        copy_info.length_x = regs.line_length_in;
        copy_info.length_y = regs.line_count;
        auto& accelerate = rasterizer->AccessAccelerateDMA();
        if (accelerate.BufferToImage(copy_info, src_operand, dst_operand)) {
            return;
        }
    }

    const auto& dst_params = regs.dst_params;

    const u32 base_bpp = !is_remapping ? 1U : num_remap_components * remap_components_size;

    u32 width = dst_params.width;
    u32 x_elements = regs.line_length_in;
    u32 x_offset = regs.dst_origin_x;
    const u32 y_offset = regs.dst_origin_y;
    u32 bpp_shift = 0U;
    if (!is_remapping) {
        bpp_shift = Common::FoldRight(
            4U, [](u32 x, u32 y) { return (std::min)(x, static_cast<u32>(std::countr_zero(y))); },
            width, x_elements, x_offset, static_cast<u32>(regs.offset_out));
        width >>= bpp_shift;
        x_elements >>= bpp_shift;
        x_offset >>= bpp_shift;
    }

    bytes_per_pixel = base_bpp << bpp_shift;
    const u32 height = dst_params.height;
    if (x_offset >= width || y_offset >= height) {
        LOG_WARNING(HW_GPU, "Skipping DMA copy with origin outside the destination surface");
        return;
    }
    x_elements = (std::min)(x_elements, width - x_offset);
    const u32 depth = dst_params.depth;
    const u32 block_height = dst_params.block_size.height;
    const u32 block_depth = dst_params.block_size.depth;
    const size_t dst_size =
        CalculateSize(true, bytes_per_pixel, width, height, depth, block_height, block_depth);
    const u32 lines = LinesInSurface(dst_params, y_offset, regs.line_count);
    if (lines == 0) {
        return;
    }
    const PitchLines src_lines{regs.pitch_in, size_t{x_elements} * bytes_per_pixel, lines};
    const size_t src_size = src_lines.GuestSize();
    u32 src_pitch = static_cast<u32>(src_lines.pitch);

    const GPUVAddr src_addr = LowestLine(regs.offset_in, regs.pitch_in, lines);
    GPUVAddr dst_addr = regs.offset_out;
    const bool dst_native = NativeTilingAt(dst_addr, dst_size);
    const bool covers_full_surface = x_offset == 0 && y_offset == 0 &&
                                     x_elements >= width && regs.line_count >= height && depth <= 1;
    {
        Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::SafeRead>
            tmp_read_buffer(memory_manager, src_addr, src_size, &read_buffer);
        std::span<const u8> input{tmp_read_buffer.data(), src_size};
        if (src_lines.down) {
            intermediate_buffer.resize_destructive(src_lines.StagingSize());
            src_lines.Gather(intermediate_buffer, input);
            input = {intermediate_buffer.data(), src_lines.StagingSize()};
            src_pitch = static_cast<u32>(src_lines.row_bytes);
        }
        if (covers_full_surface) {
            Tegra::Memory::GpuGuestMemoryScoped<
                u8, Tegra::Memory::GuestMemoryFlags::UnsafeReadCachedWrite>
                tmp_write_buffer(memory_manager, dst_addr, dst_size, &write_buffer);
            SwizzleSubrect(tmp_write_buffer, input, bytes_per_pixel, width, height, depth, x_offset,
                           y_offset, x_elements, lines, block_height, block_depth, src_pitch,
                           dst_native, z_offset);
        } else {
            Tegra::Memory::GpuGuestMemoryScoped<
                u8, Tegra::Memory::GuestMemoryFlags::SafeReadCachedWrite>
                tmp_write_buffer(memory_manager, dst_addr, dst_size, &write_buffer);
            SwizzleSubrect(tmp_write_buffer, input, bytes_per_pixel, width, height, depth, x_offset,
                           y_offset, x_elements, lines, block_height, block_depth, src_pitch,
                           dst_native, z_offset);
        }
    }
    if (dst_native) {
        memory_manager.FlushCaching();
        rasterizer->AccessAccelerateDMA().MarkNativeLayout(dst_addr, dst_size);
    }
}

void MaxwellDMA::CopyBlockLinearToBlockLinear() {
    UNIMPLEMENTED_IF(regs.src_params.block_size.width != 0);

    const bool is_remapping = regs.launch_dma.remap_enable != 0;

    // Deswizzle the input and copy it over.
    const DMA::Parameters& src = regs.src_params;
    const DMA::Parameters& dst = regs.dst_params;

    const u32 num_remap_components = regs.remap_const.num_dst_components_minus_one + 1;
    const u32 remap_components_size = regs.remap_const.component_size_minus_one + 1;

    const u32 base_bpp = !is_remapping ? 1U : num_remap_components * remap_components_size;

    u32 src_width = src.width;
    u32 dst_width = dst.width;
    u32 x_elements = regs.line_length_in;
    u32 src_x_offset = regs.src_origin_x;
    u32 dst_x_offset = regs.dst_origin_x;
    const u32 src_y_offset = regs.src_origin_y;
    const u32 dst_y_offset = regs.dst_origin_y;
    u32 bpp_shift = 0U;
    if (!is_remapping) {
        bpp_shift = Common::FoldRight(
            4U, [](u32 x, u32 y) { return (std::min)(x, static_cast<u32>(std::countr_zero(y))); },
            src_width, dst_width, x_elements, src_x_offset, dst_x_offset,
            static_cast<u32>(regs.offset_in), static_cast<u32>(regs.offset_out));
        src_width >>= bpp_shift;
        dst_width >>= bpp_shift;
        x_elements >>= bpp_shift;
        src_x_offset >>= bpp_shift;
        dst_x_offset >>= bpp_shift;
    }

    const u32 bytes_per_pixel = base_bpp << bpp_shift;
    if (src_x_offset >= src_width || src_y_offset >= src.height || dst_x_offset >= dst_width ||
        dst_y_offset >= dst.height) {
        LOG_WARNING(HW_GPU, "Skipping DMA copy with origin outside the block-linear surface");
        return;
    }
    x_elements = (std::min)({x_elements, src_width - src_x_offset, dst_width - dst_x_offset});
    const size_t src_size = CalculateSize(true, bytes_per_pixel, src_width, src.height, src.depth,
                                          src.block_size.height, src.block_size.depth);
    const size_t dst_size = CalculateSize(true, bytes_per_pixel, dst_width, dst.height, dst.depth,
                                          dst.block_size.height, dst.block_size.depth);

    // Only the lines both surfaces have: the rest of the buffer would be old bytes.
    const u32 lines = (std::min)(LinesInSurface(src, src_y_offset, regs.line_count),
                                 LinesInSurface(dst, dst_y_offset, regs.line_count));
    if (lines == 0) {
        return;
    }

    const u32 pitch = x_elements * bytes_per_pixel;
    const size_t mid_buffer_size = size_t{pitch} * lines;

    intermediate_buffer.resize_destructive(mid_buffer_size);

    // Before the views below, which can flush GPU-written images and clear what this checks.
    const bool src_native = NativeTilingAt(regs.offset_in, src_size);
    const bool dst_native = NativeTilingAt(regs.offset_out, dst_size);
    {
        Tegra::Memory::GpuGuestMemory<u8, Tegra::Memory::GuestMemoryFlags::SafeRead>
            tmp_read_buffer(memory_manager, regs.offset_in, src_size, &read_buffer);
        Tegra::Memory::GpuGuestMemoryScoped<u8,
                                            Tegra::Memory::GuestMemoryFlags::SafeReadCachedWrite>
            tmp_write_buffer(memory_manager, regs.offset_out, dst_size, &write_buffer);

        UnswizzleSubrect(intermediate_buffer, tmp_read_buffer, bytes_per_pixel, src_width,
                         src.height, src.depth, src_x_offset, src_y_offset, x_elements, lines,
                         src.block_size.height, src.block_size.depth, pitch, src_native,
                         OriginZ(src));

        SwizzleSubrect(tmp_write_buffer, intermediate_buffer, bytes_per_pixel, dst_width,
                       dst.height, dst.depth, dst_x_offset, dst_y_offset, x_elements, lines,
                       dst.block_size.height, dst.block_size.depth, pitch, dst_native,
                       OriginZ(dst));
    }
    if (dst_native) {
        memory_manager.FlushCaching();
        rasterizer->AccessAccelerateDMA().MarkNativeLayout(regs.offset_out, dst_size);
    }
}

void MaxwellDMA::ReleaseSemaphore() {
    const auto type = regs.launch_dma.semaphore_type;
    const GPUVAddr address = regs.semaphore.address;
    const u32 payload = regs.semaphore.payload;
    VideoCommon::QueryPropertiesFlags flags{VideoCommon::QueryPropertiesFlags::IsAFence};
    switch (type) {
    case LaunchDMA::SemaphoreType::NONE:
        break;
    case LaunchDMA::SemaphoreType::RELEASE_ONE_WORD_SEMAPHORE: {
        rasterizer->Query(address, VideoCommon::QueryType::Payload, flags, payload, 0);
        break;
    }
    case LaunchDMA::SemaphoreType::RELEASE_FOUR_WORD_SEMAPHORE: {
        rasterizer->Query(address, VideoCommon::QueryType::Payload,
                          flags | VideoCommon::QueryPropertiesFlags::HasTimeout, payload, 0);
        break;
    }
    default:
        ASSERT_MSG(false, "Unknown semaphore type: {}", static_cast<u32>(type.Value()));
        break;
    }
}

} // namespace Tegra::Engines
