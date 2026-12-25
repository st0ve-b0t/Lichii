// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <bit>
#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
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
#include "video_core/engines/maxwell_dma.h"
#include "video_core/engines/maxwell_dma_const_a.h"
#include "video_core/gpu.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/memory_manager.h"
#include "video_core/pte_kind.h"
#include "video_core/renderer_null/null_rasterizer.h"

namespace {
using Tegra::Engines::MaxwellDMA;

/// Guest memory at device 0x10000 (0x10000 bytes), mapped for the GPU at Base.
struct FillFixture {
    static constexpr GPUVAddr Base = 0x100000;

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

    FillFixture() {
        system.Initialize();
        process = std::make_unique<Kernel::KProcess>(system.Kernel());
        auto& table = process->GetPageTable().GetImpl();
        table.Resize(24, 12);
        bytes = physical.GetPointerFromRaw<u8>(0x10000);
        for (u64 page = 0; page < 16; ++page) {
            table.entries.GetAndFault(0x10 + page)
                .Store(false, Common::PageType::Memory, 1,
                       reinterpret_cast<uintptr_t>(bytes) - 0x10000);
        }
        process->GetMemory().SetCurrentPageTable(*process);
        asid = device.RegisterProcess(&process->GetMemory());
        device.BindInterface(&rasterizer);
        device.Map(0x10000, 0x10000, 0x10000, asid);
        memory.emplace(system, device, 32, 1ULL << 31, 16);
        memory->BindRasterizer(&rasterizer);
        memory->Map(Base, 0x10000, 0x10000, Tegra::PTEKind::PITCH, true);
    }
    ~FillFixture() {
        memory.reset();
        device.Unmap(0x10000, 0x10000);
        device.UnregisterProcess(asid);
        system.Kernel().UnregisterKernelObject(process.get());
    }

    /// Launches a one-line fill of elements of one component with the constant A.
    void Fill(GPUVAddr destination, u32 value, u32 component_size, u32 elements) {
        MaxwellDMA dma{*memory};
        dma.BindRasterizer(&rasterizer);
        const auto set = [&](u32 byte_offset, u32 argument) {
            dma.CallMethod(system, byte_offset / 4, argument, true);
        };
        set(0x408, static_cast<u32>(destination >> 32));
        set(0x40c, static_cast<u32>(destination));
        set(0x418, elements);
        set(0x41c, 1);
        set(0x700, value);
        set(0x708, static_cast<u32>(MaxwellDMA::RemapConst::Swizzle::CONST_A) |
                       ((component_size - 1) << 16));
        constexpr u32 launch =
            static_cast<u32>(MaxwellDMA::LaunchDMA::DataTransferType::NON_PIPELINED) | (1U << 10);
        dma.CallMethod(system, MaxwellDMA::LaunchDmaMethod, launch, true);
    }
};
} // Anonymous namespace

TEST_CASE("A DMA fill writes the low bytes of the constant to each element",
          "[video_core][maxwell_dma]") {
    FillFixture f;
    const u32 component_size = GENERATE(1U, 2U, 4U);
    const u32 elements = GENERATE(1U, 3U, 7U, 32U);
    CAPTURE(component_size, elements);
    constexpr u32 value = 0x12345678;
    std::memset(f.bytes, 0xee, 0x200);
    f.Fill(FillFixture::Base + 0x40, value, component_size, elements);

    std::vector<u8> expected(0x200, 0xee);
    for (u32 byte = 0; byte < elements * component_size; ++byte) {
        expected[0x40 + byte] = static_cast<u8>(value >> (8 * (byte % component_size)));
    }
    CHECK(std::vector<u8>(f.bytes, f.bytes + 0x200) == expected);
}

TEST_CASE("CONST_A DMA remap repeats exactly one component per element",
          "[video_core][maxwell_dma]") {
    STATIC_REQUIRE(std::endian::native == std::endian::little);
    STATIC_REQUIRE(Tegra::Engines::ExpandConstA(0x12345678U, 1) == 0x78787878U);
    STATIC_REQUIRE(Tegra::Engines::ExpandConstA(0x12345678U, 2) == 0x56785678U);
    STATIC_REQUIRE(Tegra::Engines::ExpandConstA(0x12345678U, 4) == 0x12345678U);

    constexpr std::array<std::uint32_t, 8> values{
        0, 1, 0xff, 0x01020304, 0x12345678, 0xabcd0001, 0xff00ff00, 0xffffffff,
    };
    for (const auto width : {1U, 2U, 4U}) {
        for (const auto count : {0U, 1U, 2U, 3U, 7U, 31U, 1024U}) {
            for (const auto value : values) {
                INFO("width=" << width << " count=" << count << " value=" << value);
                const std::vector<std::uint32_t> words(
                    count, Tegra::Engines::ExpandConstA(value, width));
                std::vector<std::uint8_t> actual(count * width);
                if (!actual.empty()) {
                    std::memcpy(actual.data(), words.data(), actual.size());
                }
                std::vector<std::uint8_t> expected(count * width);
                for (std::size_t byte = 0; byte < expected.size(); ++byte) {
                    expected[byte] =
                        static_cast<std::uint8_t>(value >> (8 * (byte % width)));
                }
                CHECK(actual == expected);
            }
        }
    }
}
