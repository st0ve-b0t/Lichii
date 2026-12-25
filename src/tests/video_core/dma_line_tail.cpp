// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "common/page_table.h"
#include "core/core.h"
#include "core/device_memory.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/kernel.h"
#include "core/memory.h"
#include "tests/core/system_test_context.h"
#include "video_core/engines/engine_upload.h"
#include "video_core/engines/maxwell_dma.h"
#include "video_core/gpu.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/memory_manager.h"
#include "video_core/pte_kind.h"
#include "video_core/renderer_null/null_rasterizer.h"
#include "video_core/textures/decoders.h"

namespace {
using Tegra::Engines::MaxwellDMA;

/// Guest memory at device 0x10000 (0x40000 bytes), mapped for the GPU twice: pitch at 0x100000
/// and block linear at 0x200000.
struct DmaFixture {
    static constexpr GPUVAddr Pitch = 0x100000;
    static constexpr GPUVAddr BlockLinear = 0x200000;
    /// Two pages of pitch memory apart from each other, so that a copy across them goes through a
    /// buffer of the size the copy gives.
    static constexpr GPUVAddr Split = 0x300000;
    static constexpr u32 PageSize = 0x1000;

    ScopedSystemTestContext context;
    Core::System system;
    Core::DeviceMemory physical;
    Tegra::MaxwellDeviceMemoryManager device{physical};
    Tegra::GPU gpu{system, false, false};
    Null::RasterizerNull rasterizer{gpu};
    std::optional<Tegra::MemoryManager> memory;
    std::unique_ptr<Kernel::KProcess> process;
    Core::Asid asid{};
    u8* bytes{};

    DmaFixture() {
        system.Initialize();
        process = std::make_unique<Kernel::KProcess>(system.Kernel());
        auto& table = process->GetPageTable().GetImpl();
        table.Resize(24, 12);
        bytes = physical.GetPointerFromRaw<u8>(0x10000);
        std::memset(bytes, 0, 0x40000);
        for (u64 page = 0; page < 64; ++page) {
            table.entries.GetAndFault(0x10 + page)
                .Store(false, Common::PageType::Memory, 1,
                       reinterpret_cast<uintptr_t>(bytes) - 0x10000);
        }
        process->GetMemory().SetCurrentPageTable(*process);
        asid = device.RegisterProcess(&process->GetMemory());
        device.BindInterface(&rasterizer);
        device.Map(0x10000, 0x10000, 0x40000, asid);
        memory.emplace(system, device, 32, 1ULL << 31, 16);
        memory->BindRasterizer(&rasterizer);
        memory->Map(Pitch, 0x10000, 0x10000, Tegra::PTEKind::PITCH, true);
        memory->Map(BlockLinear, 0x20000, 0x10000, Tegra::PTEKind::GENERIC_16BX2, true);
        memory->Map(Split, 0x33000, PageSize, Tegra::PTEKind::PITCH, false);
        memory->Map(Split + PageSize, 0x31000, PageSize, Tegra::PTEKind::PITCH, false);
    }
    ~DmaFixture() {
        memory.reset();
        device.Unmap(0x10000, 0x40000);
        device.UnregisterProcess(asid);
        system.Kernel().UnregisterKernelObject(process.get());
    }

    /// Host bytes behind a GPU address of either mapping.
    u8* Bytes(GPUVAddr address) {
        return address >= BlockLinear ? bytes + 0x10000 + (address - BlockLinear)
                                      : bytes + (address - Pitch);
    }

    /// A one-line, non-remapped copy, as a 1D DMA launch with no semaphore.
    void Copy(GPUVAddr source, GPUVAddr destination, u32 length) {
        MaxwellDMA dma{*memory};
        dma.BindRasterizer(&rasterizer);
        // The registers, by method: offset_in and offset_out (upper, lower), line_length_in and
        // line_count, at bytes 0x400 to 0x41c.
        const auto set = [&](u32 byte_offset, u32 value) {
            dma.CallMethod(system, byte_offset / 4, value, true);
        };
        set(0x400, static_cast<u32>(source >> 32));
        set(0x404, static_cast<u32>(source));
        set(0x408, static_cast<u32>(destination >> 32));
        set(0x40c, static_cast<u32>(destination));
        set(0x418, length);
        set(0x41c, 1);
        // Non-pipelined, one line, no remap, semaphore or interrupt. The 1D path takes the layouts
        // from the page kinds, not from the launch.
        constexpr u32 launch =
            static_cast<u32>(MaxwellDMA::LaunchDMA::DataTransferType::NON_PIPELINED);
        dma.CallMethod(system, MaxwellDMA::LaunchDmaMethod, launch, true);
    }

    /// One side of a copy of lines: pitch linear, or in the block linear Volume.
    struct Side {
        GPUVAddr address;
        s32 pitch; ///< 0: block linear
        u32 layer;
    };

    /// A copy of lines of LineBytes, at (OriginX, OriginY) of the block linear sides. A remap
    /// makes the units of 4 bytes.
    void CopyLines(const Side& source, const Side& destination, u32 lines = Lines, u32 remap = 0,
                   u32 origin_y = OriginY) {
        MaxwellDMA dma{*memory};
        dma.BindRasterizer(&rasterizer);
        const auto set = [&](u32 byte_offset, u32 value) {
            dma.CallMethod(system, byte_offset / 4, value, true);
        };
        const auto surface = [&](u32 byte_offset, u32 layer) {
            set(byte_offset, (BlockHeight << 4) | (BlockDepth << 8));
            set(byte_offset + 0x4, Width);
            set(byte_offset + 0x8, Height);
            set(byte_offset + 0xc, Depth);
            set(byte_offset + 0x10, layer);
            set(byte_offset + 0x14, OriginX | (origin_y << 16));
        };
        set(0x400, static_cast<u32>(source.address >> 32));
        set(0x404, static_cast<u32>(source.address));
        set(0x408, static_cast<u32>(destination.address >> 32));
        set(0x40c, static_cast<u32>(destination.address));
        set(0x410, static_cast<u32>(source.pitch));
        set(0x414, static_cast<u32>(destination.pitch));
        set(0x418, LineBytes);
        set(0x41c, lines);
        set(0x708, remap);
        surface(0x70c, destination.layer);
        surface(0x728, source.layer);
        // Non-pipelined, many lines, each side's layout
        const u32 launch =
            static_cast<u32>(MaxwellDMA::LaunchDMA::DataTransferType::NON_PIPELINED) |
            (source.pitch != 0 ? 1U << 7 : 0U) | (destination.pitch != 0 ? 1U << 8 : 0U) |
            (1U << 9) | (remap != 0 ? 1U << 10 : 0U);
        dma.CallMethod(system, MaxwellDMA::LaunchDmaMethod, launch, true);
    }

    // A volume of 5 slices of 80x20 bytes, in blocks of two GOBs by two slices
    static constexpr u32 Width = 80;
    static constexpr u32 Height = 20;
    static constexpr u32 Depth = 5;
    static constexpr u32 BlockHeight = 1;
    static constexpr u32 BlockDepth = 1;
    static constexpr u32 OriginX = 16;
    static constexpr u32 OriginY = 3;
    static constexpr u32 LineBytes = 48;
    static constexpr u32 Lines = 9;

    /// The volume at a block linear address, slice after slice of Width by Height bytes.
    std::vector<u8> ReadVolume(GPUVAddr address) {
        std::vector<u8> linear(Width * Height * Depth);
        Tegra::Texture::UnswizzleTexture(linear, {Bytes(address), VolumeBytes()}, 1, Width, Height,
                                         Depth, BlockHeight, BlockDepth, 1, native_gob_order);
        return linear;
    }
    void WriteVolume(GPUVAddr address, std::span<const u8> linear) {
        Tegra::Texture::SwizzleTexture({Bytes(address), VolumeBytes()}, linear, 1, Width, Height,
                                       Depth, BlockHeight, BlockDepth, 1, native_gob_order);
    }
    /// The GOB order that the volumes above are in
    bool native_gob_order{};

    /// An inline upload of lines of LineBytes to (OriginX, OriginY) of the Volume at BlockLinear.
    void UploadLines(std::span<const u8> source, u32 layer) {
        Tegra::Engines::Upload::Registers regs{};
        regs.line_length_in = LineBytes;
        regs.line_count = Lines;
        regs.dest.address_low = static_cast<u32>(BlockLinear);
        regs.dest.block_height.Assign(BlockHeight);
        regs.dest.block_depth.Assign(BlockDepth);
        regs.dest.width = Width;
        regs.dest.height = Height;
        regs.dest.depth = Depth;
        regs.dest.layer = layer;
        regs.dest.x = OriginX;
        regs.dest.y = OriginY;
        Tegra::Engines::Upload::State upload{*memory, regs};
        upload.BindRasterizer(&rasterizer);
        upload.ProcessExec(false);
        std::vector<u32> words(source.size() / sizeof(u32));
        std::memcpy(words.data(), source.data(), source.size());
        upload.ProcessData(words.data(), words.size());
    }

    static size_t VolumeBytes() {
        return Tegra::Texture::CalculateSize(true, 1, Width, Height, Depth, BlockHeight,
                                             BlockDepth);
    }
    /// Where a line's first byte is in a volume as ReadVolume returns it. The lines past the bottom
    /// of a slice go on at OriginY of the next one.
    static size_t LineOffset(u32 layer, u32 line) {
        layer += line / SliceLines;
        return (size_t{layer} * Height + OriginY + line % SliceLines) * Width + OriginX;
    }
    static constexpr u32 SliceLines = Height - OriginY;
};

/// Bytes that differ between neighbouring lines and slices.
std::vector<u8> Pattern(size_t size) {
    std::vector<u8> bytes(size);
    for (size_t i = 0; i < size; ++i) {
        bytes[i] = static_cast<u8>((i * 31 + i / 80 * 7 + i / 1600 * 101) % 251);
    }
    return bytes;
}
} // Anonymous namespace

TEST_CASE("A 1D DMA copy between pitch and block linear writes only its length",
          "[video_core][dma]") {
    // The 1D copy between a pitch and a block linear page moves 16 bytes at a time. A length
    // that isn't a multiple of 16 must not write the rest of the last 16 bytes.
    DmaFixture f;
    const bool to_block_linear = GENERATE(true, false);
    const u32 length = GENERATE(16U, 20U, 31U, 33U);
    CAPTURE(to_block_linear, length);
    const GPUVAddr source = to_block_linear ? DmaFixture::Pitch : DmaFixture::BlockLinear;
    const GPUVAddr destination = to_block_linear ? DmaFixture::BlockLinear : DmaFixture::Pitch;
    std::memset(f.Bytes(source), 0xab, 0x200);
    std::memset(f.Bytes(destination), 0xee, 0x200);
    f.Copy(source, destination, length);
    const auto copied = std::ranges::count(f.Bytes(destination), f.Bytes(destination) + 0x200,
                                           u8{0xab});
    CHECK(copied == length);
}

TEST_CASE("A DMA copy of lines starts in the slice its layer names",
          "[video_core][dma][dma_slices]") {
    DmaFixture f;
    using F = DmaFixture;
    const u32 layer = GENERATE(0U, 1U, 2U, 4U);
    CAPTURE(layer);
    constexpr u32 pitch = 64;
    SECTION("pitch to block linear") {
        const std::vector<u8> source = Pattern(pitch * F::Lines);
        std::ranges::copy(source, f.Bytes(F::Pitch));
        std::vector<u8> expected(F::Width * F::Height * F::Depth);
        for (u32 line = 0; line < F::Lines; ++line) {
            std::memcpy(&expected[F::LineOffset(layer, line)], &source[line * pitch], F::LineBytes);
        }
        f.CopyLines({F::Pitch, pitch, 0}, {F::BlockLinear, 0, layer});
        CHECK(f.ReadVolume(F::BlockLinear) == expected);
    }
    SECTION("block linear to pitch") {
        const std::vector<u8> volume = Pattern(F::Width * F::Height * F::Depth);
        f.WriteVolume(F::BlockLinear, volume);
        std::vector<u8> expected(pitch * F::Lines);
        for (u32 line = 0; line < F::Lines; ++line) {
            std::memcpy(&expected[line * pitch], &volume[F::LineOffset(layer, line)], F::LineBytes);
        }
        f.CopyLines({F::BlockLinear, 0, layer}, {F::Pitch, pitch, 0});
        CHECK(std::ranges::equal(std::span{f.Bytes(F::Pitch), expected.size()}, expected));
    }
    SECTION("block linear to block linear, from one slice to another") {
        constexpr GPUVAddr destination = F::BlockLinear + 0x8000;
        const u32 source_layer = F::Depth - 1 - layer;
        const std::vector<u8> volume = Pattern(F::Width * F::Height * F::Depth);
        f.WriteVolume(F::BlockLinear, volume);
        std::vector<u8> expected(volume.size());
        for (u32 line = 0; line < F::Lines; ++line) {
            std::memcpy(&expected[F::LineOffset(layer, line)],
                        &volume[F::LineOffset(source_layer, line)], F::LineBytes);
        }
        f.CopyLines({F::BlockLinear, 0, source_layer}, {destination, 0, layer});
        CHECK(f.ReadVolume(destination) == expected);
    }
    SECTION("inline upload") {
        const std::vector<u8> source = Pattern(F::LineBytes * F::Lines);
        std::vector<u8> expected(F::Width * F::Height * F::Depth);
        for (u32 line = 0; line < F::Lines; ++line) {
            std::memcpy(&expected[F::LineOffset(layer, line)], &source[line * F::LineBytes],
                        F::LineBytes);
        }
        f.UploadLines(source, layer);
        CHECK(f.ReadVolume(F::BlockLinear) == expected);
    }
}

TEST_CASE("Copies of a volume's slices use the GOB order the device asked for",
          "[video_core][dma][dma_slices]") {
    DmaFixture f;
    using F = DmaFixture;
    enum class Order { Switch1, Switch2, Switch2WithMaxwellGobs };
    const auto order = GENERATE(Order::Switch1, Order::Switch2, Order::Switch2WithMaxwellGobs);
    const u32 layer = GENERATE(0U, 3U);
    CAPTURE(static_cast<int>(order), layer);
    if (order != Order::Switch1) {
        f.memory->EnableNativeTiling();
    }
    if (order == Order::Switch2WithMaxwellGobs) {
        f.memory->UseMaxwellGobOrder();
    }
    f.native_gob_order = order == Order::Switch2;
    constexpr u32 pitch = F::LineBytes;
    const std::vector<u8> lines = Pattern(pitch * F::Lines);
    const std::vector<u8> volume = Pattern(F::Width * F::Height * F::Depth);
    std::vector<u8> written(volume.size());
    std::vector<u8> read(lines.size());
    for (u32 line = 0; line < F::Lines; ++line) {
        const size_t offset = F::LineOffset(layer, line);
        std::memcpy(&written[offset], &lines[line * pitch], F::LineBytes);
        std::memcpy(&read[line * pitch], &volume[offset], F::LineBytes);
    }
    SECTION("inline upload") {
        f.UploadLines(lines, layer);
        CHECK(f.ReadVolume(F::BlockLinear) == written);
    }
    SECTION("pitch to block linear") {
        std::ranges::copy(lines, f.Bytes(F::Pitch));
        f.CopyLines({F::Pitch, pitch, 0}, {F::BlockLinear, 0, layer});
        CHECK(f.ReadVolume(F::BlockLinear) == written);
    }
    SECTION("block linear to pitch") {
        f.WriteVolume(F::BlockLinear, volume);
        f.CopyLines({F::BlockLinear, 0, layer}, {F::Pitch, pitch, 0});
        CHECK(std::ranges::equal(std::span{f.Bytes(F::Pitch), read.size()}, read));
    }
}

TEST_CASE("A DMA copy with a negative pitch takes its lines downwards",
          "[video_core][dma][dma_pitch]") {
    // The offset is the first line's, the highest in memory.
    DmaFixture f;
    using F = DmaFixture;
    constexpr s32 pitch = 64;
    constexpr u32 size = pitch * F::Lines;
    constexpr GPUVAddr lowest = F::Pitch + 0x1000;
    constexpr GPUVAddr first = lowest + size - pitch;
    SECTION("pitch to block linear") {
        const std::vector<u8> source = Pattern(size);
        std::ranges::copy(source, f.Bytes(lowest));
        std::vector<u8> expected(F::Width * F::Height * F::Depth);
        for (u32 line = 0; line < F::Lines; ++line) {
            std::memcpy(&expected[F::LineOffset(0, line)], &source[size - pitch * (line + 1)],
                        F::LineBytes);
        }
        f.CopyLines({first, -pitch, 0}, {F::BlockLinear, 0, 0});
        CHECK(f.ReadVolume(F::BlockLinear) == expected);
    }
    SECTION("block linear to pitch") {
        const std::vector<u8> volume = Pattern(F::Width * F::Height * F::Depth);
        f.WriteVolume(F::BlockLinear, volume);
        // What is around the lines and between them stays.
        std::memset(f.Bytes(F::Pitch), 0xee, 0x2000);
        std::vector<u8> expected(0x2000, 0xee);
        for (u32 line = 0; line < F::Lines; ++line) {
            std::memcpy(&expected[0x1000 + size - pitch * (line + 1)],
                        &volume[F::LineOffset(0, line)], F::LineBytes);
        }
        f.CopyLines({F::BlockLinear, 0, 0}, {first, -pitch, 0});
        CHECK(std::ranges::equal(std::span{f.Bytes(F::Pitch), expected.size()}, expected));
    }
    SECTION("the range a launch says it writes") {
        std::vector<u32> registers(MaxwellDMA::RegisterCount);
        const auto set = [&](u32 byte_offset, u32 value) { registers[byte_offset / 4] = value; };
        set(0x40c, static_cast<u32>(first));
        set(0x414, static_cast<u32>(-pitch));
        set(0x418, F::LineBytes);
        set(0x41c, F::Lines);
        set(0x300, (1U << 8) | (1U << 9));
        const auto writes =
            MaxwellDMA::WritesOfLaunch(std::span<const u32, MaxwellDMA::RegisterCount>{registers});
        CHECK(writes.destination.address == lowest);
        CHECK(writes.destination.size == size);
    }
}

TEST_CASE("A DMA copy of lines goes on into the next slice", "[video_core][dma][dma_limits]") {
    DmaFixture f;
    using F = DmaFixture;
    // The rest of the first slice and some of the next.
    constexpr u32 lines = F::SliceLines + 8;
    const s32 pitch = GENERATE(64, -64);
    CAPTURE(pitch);
    constexpr u32 size = 64 * lines;
    // The last line ends with the second page.
    constexpr GPUVAddr lowest = F::Split + 2 * F::PageSize - size;
    const GPUVAddr first = pitch < 0 ? lowest + size - 64 : lowest;
    const auto offset = [&](u32 line) { return 64 * (pitch < 0 ? lines - 1 - line : line); };
    SECTION("pitch to block linear") {
        const std::vector<u8> source = Pattern(size);
        f.memory->WriteBlockUnsafe(lowest, source.data(), size);
        std::vector<u8> expected(F::Width * F::Height * F::Depth);
        for (u32 line = 0; line < lines; ++line) {
            std::memcpy(&expected[F::LineOffset(1, line)], &source[offset(line)], F::LineBytes);
        }
        f.CopyLines({first, pitch, 0}, {F::BlockLinear, 0, 1}, lines);
        CHECK(f.ReadVolume(F::BlockLinear) == expected);
    }
    SECTION("block linear to pitch") {
        const std::vector<u8> volume = Pattern(F::Width * F::Height * F::Depth);
        f.WriteVolume(F::BlockLinear, volume);
        std::vector<u8> expected(size, 0xee);
        f.memory->WriteBlockUnsafe(lowest, expected.data(), size);
        for (u32 line = 0; line < lines; ++line) {
            std::memcpy(&expected[offset(line)], &volume[F::LineOffset(1, line)], F::LineBytes);
        }
        f.CopyLines({F::BlockLinear, 0, 1}, {first, pitch, 0}, lines);
        std::vector<u8> result(size);
        f.memory->ReadBlockUnsafe(lowest, result.data(), size);
        CHECK(result == expected);
    }
}

TEST_CASE("A DMA copy between volumes ends with the shorter side",
          "[video_core][dma][dma_limits]") {
    DmaFixture f;
    using F = DmaFixture;
    constexpr GPUVAddr destination = F::BlockLinear + 0x8000;
    constexpr u32 asked = F::SliceLines + 8;
    const auto [source_layer, destination_layer, copied] = GENERATE(
        std::array<u32, 3>{F::Depth - 1, 0, F::SliceLines},
        std::array<u32, 3>{0, F::Depth - 1, F::SliceLines}, std::array<u32, 3>{0, 2, asked});
    CAPTURE(source_layer, destination_layer, copied);
    const std::vector<u8> volume = Pattern(F::Width * F::Height * F::Depth);
    f.WriteVolume(F::BlockLinear, volume);
    std::vector<u8> expected(volume.size(), 0xee);
    f.WriteVolume(destination, expected);
    for (u32 line = 0; line < copied; ++line) {
        std::memcpy(&expected[F::LineOffset(destination_layer, line)],
                    &volume[F::LineOffset(source_layer, line)], F::LineBytes);
    }
    f.CopyLines({F::BlockLinear, 0, source_layer}, {destination, 0, destination_layer}, asked);
    CHECK(f.ReadVolume(destination) == expected);
}

TEST_CASE("A DMA copy of rows wider than the pitch copies them whole",
          "[video_core][dma][dma_limits]") {
    DmaFixture f;
    using F = DmaFixture;
    const s32 pitch = GENERATE(32, -32);
    const u32 lines = GENERATE(1U, F::Lines);
    CAPTURE(pitch, lines);
    // From the lowest line to the end of the highest, across the two pages.
    const u32 size = 32 * (lines - 1) + F::LineBytes;
    const GPUVAddr lowest = F::Split + F::PageSize - size + 8;
    const GPUVAddr first = pitch < 0 ? lowest + size - F::LineBytes : lowest;
    const auto offset = [&](u32 line) { return 32 * (pitch < 0 ? lines - 1 - line : line); };
    SECTION("pitch to block linear") {
        const std::vector<u8> source = Pattern(size);
        f.memory->WriteBlockUnsafe(lowest, source.data(), size);
        std::vector<u8> expected(F::Width * F::Height * F::Depth);
        for (u32 line = 0; line < lines; ++line) {
            std::memcpy(&expected[F::LineOffset(0, line)], &source[offset(line)], F::LineBytes);
        }
        f.CopyLines({first, pitch, 0}, {F::BlockLinear, 0, 0}, lines);
        CHECK(f.ReadVolume(F::BlockLinear) == expected);
    }
    SECTION("block linear to pitch, the later line over the one before") {
        const std::vector<u8> volume = Pattern(F::Width * F::Height * F::Depth);
        f.WriteVolume(F::BlockLinear, volume);
        // With 16 bytes on each side, which stay
        std::vector<u8> expected(size + 32, 0xee);
        f.memory->WriteBlockUnsafe(lowest - 16, expected.data(), expected.size());
        for (u32 line = 0; line < lines; ++line) {
            std::memcpy(&expected[16 + offset(line)], &volume[F::LineOffset(0, line)],
                        F::LineBytes);
        }
        f.CopyLines({F::BlockLinear, 0, 0}, {first, pitch, 0}, lines);
        std::vector<u8> result(expected.size());
        f.memory->ReadBlockUnsafe(lowest - 16, result.data(), result.size());
        CHECK(result == expected);
    }
}

TEST_CASE("A DMA copy that swaps components does so in every slice and row",
          "[video_core][dma][dma_limits]") {
    DmaFixture f;
    using F = DmaFixture;
    // Bytes W, X, Y, Z of four, the order between D24S8 and S8D24
    constexpr u32 remap = 0x2103 | (3U << 20) | (3U << 24);
    static_assert(F::Width % 4 == 0);
    constexpr u32 lines = F::SliceLines + 8;
    constexpr u32 row_bytes = F::LineBytes * 4;
    // Lines apart, and lines over the one before
    const s32 pitch = GENERATE(256, -256, 128);
    CAPTURE(pitch);
    const u32 step = static_cast<u32>(pitch < 0 ? -pitch : pitch);
    std::vector<u8> volume = Pattern(F::Width * F::Height * F::Depth * 4);
    const size_t volume_bytes = Tegra::Texture::CalculateSize(
        true, 4, F::Width, F::Height, F::Depth, F::BlockHeight, F::BlockDepth);
    Tegra::Texture::SwizzleTexture({f.Bytes(F::BlockLinear), volume_bytes}, volume, 4, F::Width,
                                   F::Height, F::Depth, F::BlockHeight, F::BlockDepth);
    const u32 size = step * (lines - 1) + row_bytes;
    std::vector<u8> expected(size, 0xee);
    std::ranges::copy(expected, f.Bytes(F::Pitch));
    for (u32 line = 0; line < lines; ++line) {
        const u8* const source = &volume[F::LineOffset(1, line) * 4];
        u8* const output = &expected[step * (pitch < 0 ? lines - 1 - line : line)];
        for (u32 x = 0; x < row_bytes; x += 4) {
            output[x] = source[x + 3];
            output[x + 1] = source[x];
            output[x + 2] = source[x + 1];
            output[x + 3] = source[x + 2];
        }
    }
    const GPUVAddr first = pitch < 0 ? F::Pitch + step * (lines - 1) : F::Pitch;
    f.CopyLines({F::BlockLinear, 0, 1}, {first, pitch, 0}, lines, remap);
    CHECK(std::ranges::equal(std::span{f.Bytes(F::Pitch), expected.size()}, expected));
}

TEST_CASE("Lines from below a surface write nothing", "[video_core][dma][dma_limits]") {
    DmaFixture f;
    using F = DmaFixture;
    // The first line past the surface, still in its last block, and one past the block
    const u32 origin_y = GENERATE(F::Height, F::Height + 20);
    CAPTURE(origin_y);
    constexpr size_t memory_size = 0x10000;
    std::memset(f.Bytes(F::Pitch), 0xab, 0x1000);
    std::memset(f.Bytes(F::BlockLinear), 0xee, memory_size);
    SECTION("pitch to block linear") {
        f.CopyLines({F::Pitch, 64, 0}, {F::BlockLinear, 0, 0}, F::Lines, 0, origin_y);
    }
    SECTION("inline upload") {
        Tegra::Engines::Upload::Registers regs{};
        regs.line_length_in = F::LineBytes;
        regs.line_count = F::Lines;
        regs.dest.address_low = static_cast<u32>(F::BlockLinear);
        regs.dest.block_height.Assign(F::BlockHeight);
        regs.dest.block_depth.Assign(F::BlockDepth);
        regs.dest.width = F::Width;
        regs.dest.height = F::Height;
        regs.dest.depth = F::Depth;
        regs.dest.x = F::OriginX;
        regs.dest.y = origin_y;
        Tegra::Engines::Upload::State upload{*f.memory, regs};
        upload.BindRasterizer(&f.rasterizer);
        upload.ProcessExec(false);
        const std::vector<u32> words(F::LineBytes * F::Lines / sizeof(u32), 0xabababab);
        upload.ProcessData(words.data(), words.size());
    }
    CHECK(std::ranges::count(std::span{f.Bytes(F::BlockLinear), memory_size}, u8{0xee}) ==
          static_cast<std::ptrdiff_t>(memory_size));
}

TEST_CASE("An inline upload wider than a volume stays inside its last slice",
          "[video_core][dma][dma_limits]") {
    // One line of 128 bytes to the second of two 64x8 slices, a GOB each.
    DmaFixture f;
    using F = DmaFixture;
    constexpr size_t volume_size = 1024;
    std::memset(f.Bytes(F::BlockLinear), 0xee, volume_size * 2);
    Tegra::Engines::Upload::Registers regs{};
    regs.line_length_in = 128;
    regs.line_count = 1;
    regs.dest.address_low = static_cast<u32>(F::BlockLinear);
    regs.dest.width = 64;
    regs.dest.height = 8;
    regs.dest.depth = 2;
    regs.dest.layer = 1;
    Tegra::Engines::Upload::State upload{*f.memory, regs};
    upload.BindRasterizer(&f.rasterizer);
    upload.ProcessExec(false);
    const std::vector<u32> words(128 / sizeof(u32), 0xabababab);
    upload.ProcessData(words.data(), words.size());

    const std::span memory{f.Bytes(F::BlockLinear), volume_size * 2};
    CHECK(std::ranges::count(memory.first(volume_size / 2), u8{0xab}) == 0);
    CHECK(std::ranges::count(memory.subspan(volume_size / 2, volume_size / 2), u8{0xab}) == 64);
    CHECK(std::ranges::count(memory.subspan(volume_size), u8{0xab}) == 0);
}
