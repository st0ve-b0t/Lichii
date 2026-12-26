// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cstring>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "common/page_table.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/device_memory.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/graphics_context.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/kernel.h"
#include "core/memory.h"
#include "tests/core/system_test_context.h"
#include "video_core/control/channel_state.h"
#include "video_core/engines/fermi_2d.h"
#include "video_core/engines/kepler_compute.h"
#include "video_core/engines/maxwell_dma.h"
#include "video_core/gpu.h"
#include "video_core/gpu_split.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2_fast_draw.h"
#include "video_core/nx2_list_indirect.h"
#include "video_core/pte_kind.h"

// Last: Vulkan's headers bring X11's macros, which break enumerators in the headers above
#include "tests/video_core/vulkan_test_device.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

namespace {

using Tegra::Engines::Fermi2D;
using Tegra::Engines::MaxwellDMA;

class HeadlessContext final : public Core::Frontend::GraphicsContext {};

class HeadlessWindow final : public Core::Frontend::EmuWindow {
public:
    std::unique_ptr<Core::Frontend::GraphicsContext> CreateSharedContext() const override {
        return std::make_unique<HeadlessContext>();
    }
    bool IsShown() const override {
        return false;
    }
};

constexpr u32 ImageWidth = 64;
constexpr u32 ImageHeight = 16;
constexpr u32 ImagePitch = ImageWidth * sizeof(u32);
constexpr u32 ImageWords = ImageWidth * ImageHeight;
constexpr u32 ImageBytes = ImageWords * sizeof(u32);

constexpr DAddr DeviceBase = 0x10000;
constexpr u32 MappedSize = 0x50000;
constexpr GPUVAddr GpuBase = 0x100000;
constexpr GPUVAddr Storage = GpuBase;
constexpr GPUVAddr Copies = GpuBase + 0x10000;
constexpr GPUVAddr First = GpuBase + 0x18000;  ///< The first page of a split range
constexpr GPUVAddr Between = First + 0x1000;   ///< Next to it in device memory only
constexpr GPUVAddr Second = First + 0x4000;    ///< The split range's second page
constexpr GPUVAddr Split = GpuBase + 0x100000; ///< Maps those two, one after the other
constexpr GPUVAddr Program = GpuBase + 0x20000;
constexpr GPUVAddr Constants = GpuBase + 0x30000;
constexpr GPUVAddr Far = GpuBase + 0x40000; ///< In no other page's 64 KiB block
constexpr u32 StoragePointer = 0x310;       ///< In constant buffer 0, where NVN keeps them

/// Adds one to the word its workgroup's X names in the storage buffer.
constexpr std::array<u64, 12> AddOne{
    0x001f8000fc0007e0ULL,                                       // sched
    0xf0c8000002570002ULL,                                       // S2R R2, SR_CTAID.X
    0x3848000000270202ULL,                                       // SHL R2, R2, 2
    0x4c10800000070200ULL | (u64{StoragePointer / 4} << 20),     // IADD R0.CC, R2, c[0][pointer]
    0x001f8000fc0007e0ULL,                                       // sched
    0x4c1008000007ff01ULL | (u64{StoragePointer / 4 + 1} << 20), // IADD.X R1, RZ, c[0][pointer + 4]
    0xeed4200000070003ULL,                                       // LDG.E R3, [R0]
    0x1c00000000170303ULL,                                       // IADD32I R3, R3, 1
    0x001f8000fc0007e0ULL,                                       // sched
    0xeedc200000070003ULL,                                       // STG.E [R0], R3
    0xe30000000007000fULL,                                       // EXIT
    0xe2400fffff87000fULL,                                       // BRA itself, the program's end
};

/// Whether the GPU's own writes skip the buffer cache, while it lives
struct ScopedSkipInvalidation {
    explicit ScopedSkipInvalidation(bool skip) {
        Settings::values.skip_cpu_inner_invalidation.SetValue(skip);
    }
    ~ScopedSkipInvalidation() {
        Settings::values.skip_cpu_inner_invalidation.SetValue(previous);
    }

    const bool previous = Settings::values.skip_cpu_inner_invalidation.GetValue();
};

/// Puts back what a pipeline cache tells the whole process about its device's dynamic state.
struct ScopedDynamicState {
    ~ScopedDynamicState() {
        VideoCommon::Nx2FastDraw::g_dynamic_vertex_input = vertex_input;
        VideoCommon::Nx2FastDraw::g_dynamic_vertex_streams = vertex_streams;
        VideoCommon::Nx2FastDraw::g_dynamic_state_mask = state_mask;
    }

    const bool vertex_input = VideoCommon::Nx2FastDraw::g_dynamic_vertex_input;
    const bool vertex_streams = VideoCommon::Nx2FastDraw::g_dynamic_vertex_streams;
    const u8 state_mask = VideoCommon::Nx2FastDraw::g_dynamic_state_mask;
};

/// The whole Vulkan rasterizer over guest memory of its own, without a window's surface.
/// Keep it on the heap: the buffer cache's page table alone is larger than Windows' stack.
struct Fixture {
    ScopedDynamicState dynamic_state;
    VideoCore::Tests::VulkanTestDevice vulkan;
    ScopedSystemTestContext context;
    Core::System system;
    Core::DeviceMemory physical;
    Tegra::MaxwellDeviceMemoryManager device_memory{physical};
    Tegra::GPU gpu{system, false, false};
    HeadlessWindow window;
    Vulkan::MemoryAllocator allocator{*vulkan.device};
    Vulkan::StateTracker tracker;
    Vulkan::Scheduler scheduler{*vulkan.device, tracker};
    std::optional<Vulkan::RasterizerVulkan> rasterizer;
    std::unique_ptr<Kernel::KProcess> process;
    Core::Asid asid{};
    std::shared_ptr<Tegra::MemoryManager> memory;
    Tegra::Control::ChannelState channel{0};
    u8* bytes{};

    Fixture() {
        system.Initialize();
        process = std::make_unique<Kernel::KProcess>(system.Kernel());
        auto& table = process->GetPageTable().GetImpl();
        table.Resize(24, 12);
        bytes = physical.GetPointerFromRaw<u8>(DeviceBase);
        std::memset(bytes, 0, MappedSize);
        for (u64 page = 0; page < MappedSize / 0x1000; ++page) {
            table.entries.GetAndFault((DeviceBase >> 12) + page)
                .Store(false, Common::PageType::Memory, 1,
                       reinterpret_cast<uintptr_t>(bytes) - DeviceBase);
        }
        process->GetMemory().SetCurrentPageTable(*process);
        asid = device_memory.RegisterProcess(&process->GetMemory());
        rasterizer.emplace(window, gpu, device_memory, *vulkan.device, allocator, tracker,
                           scheduler);
        device_memory.BindInterface(&*rasterizer);
        device_memory.Map(DeviceBase, DeviceBase, MappedSize, asid);
        memory = std::make_shared<Tegra::MemoryManager>(system, device_memory, 32, 1ULL << 31, 16);
        channel.memory_manager = memory.get();
        channel.Init(system, 0);
        channel.BindRasterizer(&*rasterizer);
        memory->Map(GpuBase, DeviceBase, MappedSize, Tegra::PTEKind::PITCH, true);
        memory->Map(Split, DeviceBase + (First - GpuBase), 0x1000, Tegra::PTEKind::PITCH, false);
        memory->Map(Split + 0x1000, DeviceBase + (Second - GpuBase), 0x1000, Tegra::PTEKind::PITCH,
                    false);
        rasterizer->InitializeChannel(channel);
        rasterizer->BindChannel(channel);

        std::memcpy(Bytes(Program), AddOne.data(), sizeof(AddOne));
    }

    ~Fixture() {
        scheduler.Finish();
        rasterizer->ReleaseChannel(channel.bind_id);
        rasterizer.reset();
        device_memory.UnregisterProcess(asid);
        system.Kernel().UnregisterKernelObject(process.get());
    }

    u8* Bytes(GPUVAddr address) {
        return bytes + (address - GpuBase);
    }

    /// Copies one image to another with the 2D engine, which makes the images there are none of.
    void Blit(GPUVAddr source, GPUVAddr destination) {
        const auto surface = [](GPUVAddr address) {
            Fermi2D::Surface result{};
            result.format = Tegra::RenderTargetFormat::A8B8G8R8_UNORM;
            result.linear = Fermi2D::MemoryLayout::Pitch;
            result.depth = 1;
            result.pitch = ImagePitch;
            result.width = ImageWidth;
            result.height = ImageHeight;
            result.addr_upper = static_cast<u32>(address >> 32);
            result.addr_lower = static_cast<u32>(address);
            return result;
        };
        const Fermi2D::Config config{
            .operation = Fermi2D::Operation::SrcCopy,
            .filter = Fermi2D::Filter::Point,
            .must_accelerate = true,
            .dst_x0 = 0,
            .dst_y0 = 0,
            .dst_x1 = static_cast<s32>(ImageWidth),
            .dst_y1 = static_cast<s32>(ImageHeight),
            .src_x0 = 0,
            .src_y0 = 0,
            .src_x1 = static_cast<s32>(ImageWidth),
            .src_y1 = static_cast<s32>(ImageHeight),
        };
        REQUIRE(rasterizer->AccelerateSurfaceCopy(surface(source), surface(destination), config));
    }

    /// Runs AddOne over a storage buffer of `words` words.
    void Dispatch(GPUVAddr address = Storage, u32 words = ImageWords) {
        const std::array<u32, 4> pointer{static_cast<u32>(address), static_cast<u32>(address >> 32),
                                         static_cast<u32>(words * sizeof(u32)), 0};
        memory->WriteBlock(Constants + StoragePointer, pointer.data(), sizeof(pointer));
        auto& compute = channel.payload->kepler_compute;
        compute.regs.code_loc.address_high = static_cast<u32>(Program >> 32);
        compute.regs.code_loc.address_low = static_cast<u32>(Program);
        auto& launch = compute.launch_description;
        launch.program_start = 0;
        launch.grid_dim_x.Assign(words);
        launch.grid_dim_y.Assign(1);
        launch.grid_dim_z.Assign(1);
        launch.block_dim_x.Assign(1);
        launch.block_dim_y.Assign(1);
        launch.block_dim_z.Assign(1);
        launch.const_buffer_enable_mask.Assign(1);
        launch.const_buffer_config[0].address_low = static_cast<u32>(Constants);
        launch.const_buffer_config[0].address_high.Assign(static_cast<u32>(Constants >> 32));
        launch.const_buffer_config[0].size.Assign(0x1000);
        rasterizer->DispatchCompute();
    }

    /// Copies one buffer to another as the copy engine does, in one line.
    void Copy(GPUVAddr source, GPUVAddr destination, u32 words = ImageWords) {
        SetDma(0x400, static_cast<u32>(source >> 32));
        SetDma(0x404, static_cast<u32>(source));
        SetDma(0x408, static_cast<u32>(destination >> 32));
        SetDma(0x40c, static_cast<u32>(destination));
        SetDma(0x418, words * sizeof(u32));
        LaunchDma(0);
    }

    void SetDma(u32 byte_offset, u32 word) {
        channel.payload->maxwell_dma.CallMethod(system, byte_offset / 4, word, true);
    }

    void LaunchDma(u32 flags) {
        SetDma(0x41c, 1); // One line
        SetDma(MaxwellDMA::LaunchDmaMethod * 4,
               static_cast<u32>(MaxwellDMA::LaunchDMA::DataTransferType::NON_PIPELINED) | flags);
    }

    /// Writes a buffer from the CPU.
    void Write(GPUVAddr address, u32 value) {
        const std::vector<u32> words(ImageWords, value);
        memory->WriteBlock(address, words.data(), ImageBytes);
    }

    /// What the CPU reads at a GPU address once the GPU is done.
    std::vector<u32> Read(GPUVAddr address) {
        rasterizer->FlushRegion(DeviceBase + (address - GpuBase), ImageBytes,
                                VideoCommon::CacheType::All);
        std::vector<u32> words(ImageWords);
        std::memcpy(words.data(), Bytes(address), ImageBytes);
        return words;
    }
};

size_t Count(const std::vector<u32>& words, u32 value) {
    UNSCOPED_INFO("The first and last words are " << words.front() << " and " << words.back());
    return static_cast<size_t>(std::ranges::count(words, value));
}

} // Anonymous namespace

TEST_CASE("A DMA copy to pages that aren't together in device memory writes those pages only",
          "[video_core][vulkan][dma_copy_split]") {
    const ScopedSkipInvalidation skip{GENERATE(false, true)};
    const auto fixture = std::make_unique<Fixture>();
    CAPTURE(Settings::values.skip_cpu_inner_invalidation.GetValue());
    auto& f = *fixture;
    // Three buffers the GPU has written: the copy's two pages and the one between them
    for (const GPUVAddr page : {First, Between, Second}) {
        f.Dispatch(page);
    }
    f.Write(Storage, 3);
    f.Write(Storage + ImageBytes, 8);
    f.Copy(Storage, Split, 2 * ImageWords);
    for (const GPUVAddr page : {First, Between, Second}) {
        f.Dispatch(page);
    }
    CHECK(Count(f.Read(First), 4) == ImageWords);
    CHECK(Count(f.Read(Between), 2) == ImageWords);
    CHECK(Count(f.Read(Second), 9) == ImageWords);
}

TEST_CASE("A DMA copy from pages that aren't together in device memory reads those pages only",
          "[video_core][vulkan][dma_copy_split]") {
    const ScopedSkipInvalidation skip{GENERATE(false, true)};
    const auto fixture = std::make_unique<Fixture>();
    CAPTURE(Settings::values.skip_cpu_inner_invalidation.GetValue());
    auto& f = *fixture;
    // Words only the GPU has: 4 and 9 in the copy's pages, and 1 between them
    f.Write(First, 3);
    f.Write(Second, 8);
    for (const GPUVAddr page : {First, Between, Second, Storage, Storage + ImageBytes}) {
        f.Dispatch(page);
    }
    f.Copy(Split, Storage, 2 * ImageWords);
    f.Dispatch(Storage);
    f.Dispatch(Storage + ImageBytes);
    CHECK(Count(f.Read(Storage), 5) == ImageWords);
    CHECK(Count(f.Read(Storage + ImageBytes), 10) == ImageWords);
}

TEST_CASE("A DMA copy to split pages leaves the image between them alone",
          "[video_core][vulkan][dma_copy_split]") {
    const ScopedSkipInvalidation skip{GENERATE(false, true)};
    const auto fixture = std::make_unique<Fixture>();
    CAPTURE(Settings::values.skip_cpu_inner_invalidation.GetValue());
    auto& f = *fixture;
    f.Write(Copies, 5);
    f.Blit(Copies, Between);
    f.Dispatch(First);
    f.Write(Storage, 3);
    f.Write(Storage + ImageBytes, 8);
    f.Copy(Storage, Split, 2 * ImageWords);
    f.Blit(Between, Copies + 0x2000);
    CHECK(Count(f.Read(Copies + 0x2000), 5) == ImageWords);
}

TEST_CASE("A DMA copy reaches a buffer that is only on the second of its split pages",
          "[video_core][vulkan][dma_copy_split]") {
    const ScopedSkipInvalidation skip{GENERATE(false, true)};
    const auto fixture = std::make_unique<Fixture>();
    CAPTURE(Settings::values.skip_cpu_inner_invalidation.GetValue());
    auto& f = *fixture;
    // From the first page of each side on, device memory has no buffer
    constexpr GPUVAddr Apart = Split + 0x10000;
    f.memory->Map(Apart, DeviceBase + (First - GpuBase), 0x1000, Tegra::PTEKind::PITCH, false);
    f.memory->Map(Apart + 0x1000, DeviceBase + (Far - GpuBase), 0x1000, Tegra::PTEKind::PITCH,
                  false);
    f.Dispatch(Far);
    f.Write(Storage, 3);
    f.Write(Storage + ImageBytes, 8);
    f.Copy(Storage, Apart, 2 * ImageWords);
    f.Dispatch(Far);
    CHECK(Count(f.Read(Far), 9) == ImageWords);
    CHECK(Count(f.Read(First), 3) == ImageWords);
}

TEST_CASE("A DMA copy over split pages starts and ends inside them",
          "[video_core][vulkan][dma_copy_split]") {
    const ScopedSkipInvalidation skip{GENERATE(false, true)};
    const auto fixture = std::make_unique<Fixture>();
    CAPTURE(Settings::values.skip_cpu_inner_invalidation.GetValue());
    auto& f = *fixture;
    for (const GPUVAddr page : {First, Between, Second}) {
        f.Dispatch(page);
    }
    f.Write(Storage, 3);
    f.Copy(Storage, Split + ImageBytes / 2, ImageWords);
    for (const GPUVAddr page : {First, Between, Second}) {
        f.Dispatch(page);
    }
    constexpr size_t Half = ImageWords / 2;
    const std::vector<u32> first = f.Read(First);
    CHECK(std::count(first.begin(), first.begin() + Half, 2U) == Half);
    CHECK(std::count(first.begin() + Half, first.end(), 4U) == Half);
    CHECK(Count(f.Read(Between), 2) == ImageWords);
    const std::vector<u32> second = f.Read(Second);
    CHECK(std::count(second.begin(), second.begin() + Half, 4U) == Half);
    CHECK(std::count(second.begin() + Half, second.end(), 2U) == Half);
}

TEST_CASE("A DMA copy goes on after a page that isn't mapped",
          "[video_core][vulkan][dma_copy_split]") {
    const ScopedSkipInvalidation skip{GENERATE(false, true)};
    const auto fixture = std::make_unique<Fixture>();
    CAPTURE(Settings::values.skip_cpu_inner_invalidation.GetValue());
    auto& f = *fixture;
    constexpr GPUVAddr Holed = Split + 0x20000; ///< The first page, none, and the second
    f.memory->Map(Holed, DeviceBase + (First - GpuBase), 0x1000, Tegra::PTEKind::PITCH, false);
    f.memory->Map(Holed + 0x2000, DeviceBase + (Second - GpuBase), 0x1000, Tegra::PTEKind::PITCH,
                  false);
    for (const GPUVAddr page : {First, Between, Second}) {
        f.Dispatch(page);
    }
    f.Write(Storage, 3);
    f.Write(Storage + ImageBytes, 8);
    f.Write(Storage + 2 * ImageBytes, 13);
    f.Copy(Storage, Holed, 3 * ImageWords);
    for (const GPUVAddr page : {First, Between, Second}) {
        f.Dispatch(page);
    }
    CHECK(Count(f.Read(First), 4) == ImageWords);
    CHECK(Count(f.Read(Between), 2) == ImageWords);
    CHECK(Count(f.Read(Second), 14) == ImageWords);
}

TEST_CASE("A DMA copy from split pages keeps the rest of an image it covers in part",
          "[video_core][vulkan][dma_copy_split]") {
    const ScopedSkipInvalidation skip{GENERATE(false, true)};
    const auto fixture = std::make_unique<Fixture>();
    CAPTURE(Settings::values.skip_cpu_inner_invalidation.GetValue());
    auto& f = *fixture;
    // An image with fives that only the GPU has, and a buffer on each of the source's pages
    f.Write(Storage, 5);
    f.Write(Copies, 1);
    f.Blit(Storage, Copies);
    f.Write(First, 3);
    f.Write(Second, 8);
    f.Dispatch(First);
    f.Dispatch(Second);
    constexpr u32 Words = 4; ///< Half of them on each page
    constexpr u32 At = 100;  ///< The first word the copy writes in the image
    f.Copy(Split + ImageBytes - Words / 2 * sizeof(u32), Copies + At * sizeof(u32), Words);
    f.Blit(Copies, Copies + 0x2000);
    const std::vector<u32> words = f.Read(Copies + 0x2000);
    CHECK(Count(words, 5) == ImageWords - Words);
    CHECK(words[At] == 4);
    CHECK(words[At + 1] == 4);
    CHECK(words[At + 2] == 9);
    CHECK(words[At + 3] == 9);
}

TEST_CASE("A DMA copy to split pages keeps the rest of the images it covers in part",
          "[video_core][vulkan][dma_copy_split]") {
    const ScopedSkipInvalidation skip{GENERATE(false, true)};
    const auto fixture = std::make_unique<Fixture>();
    CAPTURE(Settings::values.skip_cpu_inner_invalidation.GetValue());
    auto& f = *fixture;
    // An image on each page, with words that only the GPU has
    f.Write(Copies, 5);
    f.Write(Copies + ImageBytes, 7);
    f.Write(First, 1);
    f.Write(Second, 1);
    f.Blit(Copies, First);
    f.Blit(Copies + ImageBytes, Second);
    f.Write(Storage, 2);
    f.Dispatch(Storage);
    f.Copy(Storage, Split + ImageBytes / 2, ImageWords);
    f.Blit(First, Copies + 0x2000);
    f.Blit(Second, Copies + 0x3000);
    constexpr size_t Half = ImageWords / 2;
    const std::vector<u32> first = f.Read(Copies + 0x2000);
    CHECK(std::count(first.begin(), first.begin() + Half, 5U) == Half);
    CHECK(std::count(first.begin() + Half, first.end(), 3U) == Half);
    const std::vector<u32> second = f.Read(Copies + 0x3000);
    CHECK(std::count(second.begin(), second.begin() + Half, 3U) == Half);
    CHECK(std::count(second.begin() + Half, second.end(), 7U) == Half);
}

TEST_CASE("A DMA copy to split pages keeps the rest of a list word the GPU owes",
          "[video_core][vulkan][dma_copy_split]") {
    const ScopedSkipInvalidation skip{GENERATE(false, true)};
    const auto fixture = std::make_unique<Fixture>();
    CAPTURE(Settings::values.skip_cpu_inner_invalidation.GetValue());
    auto& f = *fixture;
    auto& rasterizer = *f.rasterizer;
    // A word that the GPU wrote, in a slot, and its placeholder in guest memory
    f.Write(Copies, 0x11223343);
    f.Dispatch(Copies);
    const std::optional<u32> slot = rasterizer.Nx2AcquireListSlot();
    REQUIRE(slot);
    rasterizer.Nx2SnapshotListWords(DeviceBase + (Copies - GpuBase), 1, *slot);
    constexpr GPUVAddr Word = First + ImageBytes / 2;
    const u32 placeholder = Tegra::Nx2ListIndirect::Placeholder(*slot, 0);
    f.memory->WriteBlock(Word, &placeholder, sizeof(placeholder));
    rasterizer.Nx2NoteOwedListWord(DeviceBase + (Word - GpuBase), placeholder);
    rasterizer.Nx2ReleaseListSlot(*slot);
    f.Write(Storage, 0x55665566);
    // From the word's upper half on, as the GPU thread: a flush lands owed words only there
    std::thread{[&f] {
        VideoCommon::GpuSplit::MarkGpuThread();
        f.Copy(Storage, Split + ImageBytes / 2 + sizeof(u16), ImageWords);
    }}.join();
    CHECK(f.Read(First)[ImageWords / 2] == 0x55663344);
}

TEST_CASE("Only DMA copies over split pages leave the buffers",
          "[video_core][vulkan][dma_copy_split]") {
    const auto fixture = std::make_unique<Fixture>();
    auto& f = *fixture;
    f.Dispatch(Storage, 2 * ImageWords);
    f.Dispatch(First);
    f.Copy(Storage, Copies, 2 * ImageWords);
    // The copy didn't wait for the words that only the GPU has: guest memory gets them later
    u32 first_word;
    std::memcpy(&first_word, f.Bytes(Copies), sizeof(first_word));
    CHECK(first_word == 0);
    CHECK(Count(f.Read(Copies), 1) == ImageWords);

    auto& accelerate = f.rasterizer->AccessAccelerateDMA();
    CHECK(accelerate.BufferCopy(Storage, Copies, 2 * ImageBytes));
    CHECK_FALSE(accelerate.BufferCopy(Storage, Split, 2 * ImageBytes));
    CHECK_FALSE(accelerate.BufferCopy(Split, Storage, 2 * ImageBytes));
}
