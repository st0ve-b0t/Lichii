// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstring>
#include <memory>
#include <optional>
#include <limits>
#include <vector>
#include <catch2/catch_test_macros.hpp>

#include "core/core.h"
#include "core/device_memory.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/kernel.h"
#include "core/memory.h"
#include "tests/core/system_test_context.h"
#include "video_core/engines/fermi_2d.h"
#include "video_core/engines/sw_blitter/blitter.h"
#include "video_core/gpu.h"
#include "video_core/memory_manager.h"
#include "video_core/renderer_null/null_rasterizer.h"

namespace {

struct BlitFixture {
    ScopedSystemTestContext context;
    Core::System system;
    Core::DeviceMemory physical;
    Tegra::MaxwellDeviceMemoryManager device{physical};
    Tegra::GPU gpu{system, false, false};
    Null::RasterizerNull rasterizer{gpu};
    std::optional<Tegra::MemoryManager> memory;
    std::unique_ptr<Kernel::KProcess> process;
    Core::Asid asid{};

    static constexpr GPUVAddr SrcBase = 0x100000;
    static constexpr GPUVAddr DstBase = 0x140000;
    static constexpr u64 MapSize = 0x80000;
    static constexpr u32 Side = 64;
    static constexpr u32 Pitch = Side * 4;

    BlitFixture() {
        system.Initialize();
        process = std::make_unique<Kernel::KProcess>(system.Kernel());
        auto& table = process->GetPageTable().GetImpl();
        table.Resize(24, 12);
        u8* bytes = physical.GetPointerFromRaw<u8>(0x10000);
        std::memset(bytes, 0, MapSize);
        for (u64 page = 0; page < MapSize / 0x1000; ++page) {
            table.entries.GetAndFault(0x10 + page)
                .Store(false, Common::PageType::Memory, 1,
                       reinterpret_cast<uintptr_t>(bytes) - 0x10000);
        }
        process->GetMemory().SetCurrentPageTable(*process);
        asid = device.RegisterProcess(&process->GetMemory());
        device.BindInterface(&rasterizer);
        device.Map(0x10000, 0x10000, MapSize, asid);
        memory.emplace(system, device, 32, 1ULL << 31, 16);
        memory->BindRasterizer(&rasterizer);
        memory->Map(SrcBase, 0x10000, MapSize, Tegra::PTEKind::PITCH, true);
    }
    ~BlitFixture() {
        memory.reset();
        device.Unmap(0x10000, MapSize);
        device.UnregisterProcess(asid);
        system.Kernel().UnregisterKernelObject(process.get());
    }

    static Tegra::Engines::Fermi2D::Surface MakeSurface(GPUVAddr address) {
        Tegra::Engines::Fermi2D::Surface surface{};
        surface.format = Tegra::RenderTargetFormat::A8B8G8R8_UNORM;
        surface.linear = Tegra::Engines::Fermi2D::MemoryLayout::Pitch;
        surface.depth = 1;
        surface.pitch = Pitch;
        surface.width = Side;
        surface.height = Side;
        surface.addr_upper = static_cast<u32>(address >> 32);
        surface.addr_lower = static_cast<u32>(address);
        return surface;
    }

    static Tegra::Engines::Fermi2D::Config MakeConfig() {
        Tegra::Engines::Fermi2D::Config config{};
        config.operation = Tegra::Engines::Fermi2D::Operation::SrcCopy;
        config.filter = Tegra::Engines::Fermi2D::Filter::Point;
        config.src_x0 = 0;
        config.src_y0 = 0;
        config.src_x1 = Side;
        config.src_y1 = Side;
        config.dst_x0 = 0;
        config.dst_y0 = 0;
        config.dst_x1 = Side;
        config.dst_y1 = Side;
        return config;
    }

    std::vector<u8> ReadGpu(GPUVAddr addr, std::size_t size) {
        std::vector<u8> out(size);
        memory->ReadBlock(addr, out.data(), size);
        return out;
    }
};

} // namespace

TEST_CASE("SoftwareBlit refuses a blit whose wrapped extent exceeds the surface",
          "[video_core][sw_blitter]") {
    BlitFixture f;
    auto src = BlitFixture::MakeSurface(BlitFixture::SrcBase);
    auto dst = BlitFixture::MakeSurface(BlitFixture::DstBase);
    auto config = BlitFixture::MakeConfig();

    std::vector<u8> sentinel(0x100, 0xCD);
    f.memory->WriteBlock(BlitFixture::DstBase, sentinel.data(), sentinel.size());

    // x1 < x0 wraps the u32 extent to ~4 billion pixels.
    config.src_x0 = 16;
    config.src_x1 = 8;
    Tegra::Engines::Blitter::SoftwareBlitEngine blit{*f.memory};
    CHECK(!blit.Blit(src, dst, config));
    CHECK(f.ReadGpu(BlitFixture::DstBase, sentinel.size()) == sentinel);
}

TEST_CASE("SoftwareBlit treats a zero extent as a no-op", "[video_core][sw_blitter]") {
    BlitFixture f;
    auto src = BlitFixture::MakeSurface(BlitFixture::SrcBase);
    auto dst = BlitFixture::MakeSurface(BlitFixture::DstBase);
    auto config = BlitFixture::MakeConfig();

    std::vector<u8> sentinel(0x100, 0xCD);
    f.memory->WriteBlock(BlitFixture::DstBase, sentinel.data(), sentinel.size());

    config.dst_x1 = config.dst_x0;
    Tegra::Engines::Blitter::SoftwareBlitEngine blit{*f.memory};
    CHECK(blit.Blit(src, dst, config));
    CHECK(f.ReadGpu(BlitFixture::DstBase, sentinel.size()) == sentinel);
}

TEST_CASE("SoftwareBlit still copies an in-range pitch blit", "[video_core][sw_blitter]") {
    BlitFixture f;
    auto src = BlitFixture::MakeSurface(BlitFixture::SrcBase);
    auto dst = BlitFixture::MakeSurface(BlitFixture::DstBase);
    auto config = BlitFixture::MakeConfig();

    std::vector<u8> pattern(BlitFixture::Pitch * BlitFixture::Side);
    for (std::size_t i = 0; i < pattern.size(); ++i) {
        pattern[i] = static_cast<u8>(i * 7 + 3);
    }
    f.memory->WriteBlock(BlitFixture::SrcBase, pattern.data(), pattern.size());

    Tegra::Engines::Blitter::SoftwareBlitEngine blit{*f.memory};
    CHECK(blit.Blit(src, dst, config));
    CHECK(f.ReadGpu(BlitFixture::DstBase, pattern.size()) == pattern);
}

TEST_CASE("SoftwareBlit copies between pitch surfaces whose width register is 0",
          "[video_core][sw_blitter]") {
    BlitFixture f;
    auto src = BlitFixture::MakeSurface(BlitFixture::SrcBase);
    auto dst = BlitFixture::MakeSurface(BlitFixture::DstBase);
    src.width = 0;
    dst.width = 0;
    auto config = BlitFixture::MakeConfig();

    const std::vector<u8> pattern(BlitFixture::Pitch * BlitFixture::Side, 0xAB);
    f.memory->WriteBlock(BlitFixture::SrcBase, pattern.data(), pattern.size());

    Tegra::Engines::Blitter::SoftwareBlitEngine blit{*f.memory};
    CHECK(blit.Blit(src, dst, config));
    CHECK(f.ReadGpu(BlitFixture::DstBase, pattern.size()) == pattern);
}

TEST_CASE("SoftwareBlit still copies the lines a block linear surface has of a taller blit",
          "[video_core][sw_blitter]") {
    BlitFixture f;
    auto src = BlitFixture::MakeSurface(BlitFixture::SrcBase);
    auto dst = BlitFixture::MakeSurface(BlitFixture::DstBase);
    src.linear = Tegra::Engines::Fermi2D::MemoryLayout::BlockLinear;
    dst.linear = Tegra::Engines::Fermi2D::MemoryLayout::BlockLinear;
    auto config = BlitFixture::MakeConfig();
    config.src_y1 = BlitFixture::Side + 8;
    config.dst_y1 = BlitFixture::Side + 8;

    const std::vector<u8> pattern(BlitFixture::Pitch * BlitFixture::Side, 0xAB);
    f.memory->WriteBlock(BlitFixture::SrcBase, pattern.data(), pattern.size());

    Tegra::Engines::Blitter::SoftwareBlitEngine blit{*f.memory};
    CHECK(blit.Blit(src, dst, config));
    CHECK(f.ReadGpu(BlitFixture::DstBase, pattern.size()) == pattern);
}

TEST_CASE("SoftwareBlit refuses a copy of 4 GiB", "[video_core][sw_blitter]") {
    BlitFixture f;
    auto src = BlitFixture::MakeSurface(BlitFixture::SrcBase);
    auto dst = BlitFixture::MakeSurface(BlitFixture::DstBase);
    const std::vector<u8> sentinel(0x100, 0xCD);
    f.memory->WriteBlock(BlitFixture::DstBase, sentinel.data(), sentinel.size());
    Tegra::Engines::Blitter::SoftwareBlitEngine blit{*f.memory};

    // 65536 x 16384 pixels of 4 bytes, on either side.
    auto config = BlitFixture::MakeConfig();
    config.src_x1 = 0x10000;
    config.src_y1 = 0x4000;
    CHECK(!blit.Blit(src, dst, config));
    config = BlitFixture::MakeConfig();
    config.dst_x1 = 0x10000;
    config.dst_y1 = 0x4000;
    CHECK(!blit.Blit(src, dst, config));
    // A span that a signed difference can't hold.
    config = BlitFixture::MakeConfig();
    config.src_x0 = std::numeric_limits<s32>::min();
    config.src_x1 = std::numeric_limits<s32>::max();
    CHECK(!blit.Blit(src, dst, config));
    CHECK(f.ReadGpu(BlitFixture::DstBase, sentinel.size()) == sentinel);
}
