// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <chrono>
#include <exception>
#include <functional>
#include <limits>
#include <random>
#include <thread>
#include <utility>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "common/memory_numbers.h"
#include "core/core.h"
#include "core/device_memory.h"
#include "tests/core/system_test_context.h"
#include "tests/video_core/null_rasterizer.h"
#include "video_core/memory_manager.h"

TEST_CASE("A 40-bit address space maps Switch 2 VA past 128 GiB", "[memory_manager]") {
    ScopedSystemTestContext context;
    Core::System system;
    Core::DeviceMemory physical;
    Tegra::MaxwellDeviceMemoryManager device_memory{physical};
    NullRasterizer rasterizer;
    // Nx2GpuVaEnd is 0xC000000000, so the GMMU is 40 bits. 0x2109ec0000 is the map that
    // SIGSEGV'd PageTableOp when the tables only covered NvRm's 128 GiB range.
    Tegra::MemoryManager memory{system, device_memory, 40, 1ULL << 34, 16};
    memory.BindRasterizer(&rasterizer);

    constexpr GPUVAddr gpu = 0x2109ec0000ULL;
    constexpr DAddr dev = 0x1000;
    constexpr u64 size = 0x20000;
    memory.Map(gpu, dev, size, Tegra::PTEKind::PITCH, false);
    REQUIRE(memory.GpuToCpuAddress(gpu) == dev);
    REQUIRE(memory.GpuToCpuAddress(gpu + size - 1) == dev + size - 1);

    constexpr GPUVAddr past_end = 1ULL << 40;
    memory.Map(past_end, dev, size, Tegra::PTEKind::PITCH, false);
    REQUIRE_FALSE(memory.GpuToCpuAddress(past_end).has_value());

    // A map that starts on the last valid page and crosses the end must not replace that page.
    constexpr GPUVAddr last_page = past_end - 0x1000;
    constexpr DAddr last_dev = 0x3000;
    memory.Map(last_page, last_dev, 0x1000, Tegra::PTEKind::PITCH, false);
    REQUIRE(memory.GpuToCpuAddress(last_page) == last_dev);
    memory.Map(last_page, last_dev + 0x1000, 0x2000, Tegra::PTEKind::PITCH, false);
    REQUIRE(memory.GpuToCpuAddress(last_page) == last_dev);
    // Unmap refuses the same crossing range, so the page stays mapped. A destroy that
    // released backing after this would free memory the page table still points at.
    memory.Unmap(last_page, 0x2000);
    REQUIRE(memory.GpuToCpuAddress(last_page) == last_dev);
}

TEST_CASE("A 40-bit GPU address space does not commit its whole page table", "[memory_manager]") {
    ScopedSystemTestContext context;
    Core::System system;
    Core::DeviceMemory physical;
    Tegra::MaxwellDeviceMemoryManager device_memory{physical};
    NullRasterizer rasterizer;
    const auto used = [] { return Common::MemoryNumbers::Now().pc_lichii.value_or(0); };
    const u64 before = used();
    REQUIRE(before != 0);
    Tegra::MemoryManager memory{system, device_memory, 40, 1ULL << 34, 16};
    memory.BindRasterizer(&rasterizer);
    const u64 created = used();
    CAPTURE(before, created);
    // The small-page entries table alone is 64 MiB for a 40-bit space; the big-page tables are 6.
    CHECK(created - before < 32 * 1024 * 1024);

    constexpr GPUVAddr gpu = 0x2109ec0000ULL;
    constexpr DAddr dev = 0x1000;
    memory.Map(gpu, dev, 64ULL << 20, Tegra::PTEKind::PITCH, false);
    REQUIRE(memory.GpuToCpuAddress(gpu) == dev);
    const u64 mapped = used();
    CAPTURE(created, mapped);
    CHECK(mapped - created < 32 * 1024 * 1024);
}

TEST_CASE("Device space freed and mapped again every frame stays in place", "[memory_manager]") {
    Core::DeviceMemory physical;
    Tegra::MaxwellDeviceMemoryManager device_memory{physical};
    // The Yoshi demo frees a 1.5 MiB range and maps it again each frame. The free runs on the GPU
    // thread, so the next frame's allocation can come first.
    constexpr size_t size = 0x180000;
    DAddr previous = device_memory.Allocate(size);
    const DAddr lowest = previous;
    DAddr highest = previous;
    for (int frame = 0; frame < 1000; ++frame) {
        const DAddr next = device_memory.Allocate(size);
        device_memory.Free(previous, size);
        previous = next;
        highest = std::max(highest, next);
    }
    REQUIRE(highest - lowest <= 2 * size);

    // Another size doesn't take the freed block.
    const DAddr other = device_memory.Allocate(0x20000);
    REQUIRE(other > highest);
    device_memory.Free(previous, size);
    REQUIRE(device_memory.Allocate(size) == previous);
}

TEST_CASE("Kept device blocks go back to the allocator when it runs out", "[memory_manager]") {
    Core::DeviceMemory physical;
    Tegra::MaxwellDeviceMemoryManager device_memory{physical};
    // Fill the device space with a 1 GiB block between two others, free that block, then ask for
    // 512 MiB: no kept block has that size and the allocator has no space left.
    constexpr size_t freed_size = 1ULL << 30;
    REQUIRE(device_memory.Allocate(0x20000) != 0);
    const DAddr freed = device_memory.Allocate(freed_size);
    REQUIRE(freed != 0);
    const size_t rest =
        (1ULL << Tegra::MaxwellDeviceMemoryManager::AS_BITS) - 1 - freed - freed_size;
    REQUIRE(device_memory.Allocate(rest) != 0);
    device_memory.Free(freed, freed_size);
    REQUIRE(device_memory.Allocate(512ULL << 20) == freed);
}

TEST_CASE("An allocation fits once every kept device block is given back", "[memory_manager]") {
    Core::DeviceMemory physical;
    Tegra::MaxwellDeviceMemoryManager device_memory{physical};
    const DAddr first = device_memory.Allocate(1ULL << 30);
    REQUIRE(first != 0);
    device_memory.Free(first, 1ULL << 30);
    REQUIRE(device_memory.Allocate(63ULL << 30) == first);
}

TEST_CASE("A device allocation larger than the space fails after kept blocks are given back",
          "[memory_manager]") {
    Core::DeviceMemory physical;
    Tegra::MaxwellDeviceMemoryManager device_memory{physical};
    const DAddr first = device_memory.Allocate(1ULL << 30);
    REQUIRE(first != 0);
    device_memory.Free(first, 1ULL << 30);
    REQUIRE(device_memory.Allocate(65ULL << 30) == 0);
    REQUIRE(device_memory.Allocate(1ULL << 30) == first);
}

TEST_CASE("MaxContinuousRange and submapped ranges from the mapping runs match the page walk",
          "[memory_manager]") {
    const u64 big_page_bits = GENERATE(16ULL, 17ULL);
    CAPTURE(big_page_bits);
    ScopedSystemTestContext context;
    Core::System system;
    Core::DeviceMemory physical;
    Tegra::MaxwellDeviceMemoryManager device_memory{physical};
    NullRasterizer rasterizer;
    constexpr u64 address_space_bits = 32;
    constexpr GPUVAddr address_space_end = 1ULL << address_space_bits;
    Tegra::MemoryManager memory{system, device_memory, address_space_bits, 1ULL << 31,
                                big_page_bits};
    memory.BindRasterizer(&rasterizer);

    const u64 big_page = 1ULL << big_page_bits;
    constexpr u64 small_page = 0x1000;
    constexpr GPUVAddr window = 0x4000'0000;
    constexpr u64 window_size = 64ULL << 20;
    std::mt19937_64 rng{0x5eed'0000 + big_page_bits};
    const auto random = [&](u64 limit) { return std::uniform_int_distribution<u64>{0, limit - 1}(rng); };

    const auto check = [&](GPUVAddr address, size_t size) {
        CAPTURE(address, size);
        REQUIRE(memory.MaxContinuousRange(address, size) ==
                memory.MaxContinuousRangeUncached(address, size));
        REQUIRE(memory.GetMemoryLayoutSize(address) == memory.GetMemoryLayoutSizeUncached(address));
        REQUIRE(memory.GetSubmappedRange(address, size) ==
                memory.GetSubmappedRangeUncached(address, size));
        REQUIRE(memory.GetSubmappedDeviceRange(address, size) ==
                memory.GetSubmappedDeviceRangeUncached(address, size));
    };

    // Known answers first, so the comparison isn't between two zeros.
    memory.Map(window, 0x1000'0000, 4 * big_page, Tegra::PTEKind::PITCH, true);
    memory.Map(window + 4 * big_page, 0x1000'0000 + 4 * big_page, 3 * small_page,
               Tegra::PTEKind::PITCH, false);
    REQUIRE(memory.MaxContinuousRange(window + 0x10, 16ULL << 20) ==
            4 * big_page + 3 * small_page - 0x10);
    memory.Map(window + 2 * big_page, 0x2000'0000, big_page, Tegra::PTEKind::PITCH, true);
    REQUIRE(memory.MaxContinuousRange(window + 0x10, 16ULL << 20) == 2 * big_page - 0x10);
    REQUIRE(memory.MaxContinuousRange(window + 2 * big_page, 16ULL << 20) == big_page);
    memory.MapSparse(window + 3 * big_page, big_page, true);
    REQUIRE(memory.MaxContinuousRange(window + 2 * big_page, 16ULL << 20) == big_page);
    REQUIRE(memory.MaxContinuousRange(window + 3 * big_page, 16ULL << 20) == 0);
    const auto device_segments = memory.GetSubmappedDeviceRange(window + 0x10, 4 * big_page);
    REQUIRE(device_segments.size() == 3);
    REQUIRE(device_segments[0] == std::pair<DAddr, size_t>{0x1000'0010, 2 * big_page - 0x10});
    REQUIRE(device_segments[1] == std::pair<DAddr, size_t>{0x2000'0000, big_page});
    REQUIRE(device_segments[2] == std::pair<DAddr, size_t>{0x1000'0000 + 4 * big_page, 0x10});
    memory.Unmap(window, 8 * big_page);
    REQUIRE(memory.MaxContinuousRange(window, 16ULL << 20) == 0);
    REQUIRE(memory.GetSubmappedRange(window, 16ULL << 20).empty());

    // Pages contiguous in GPU memory and mapped backwards in device memory: one segment each.
    for (u64 page = 0; page < 4; ++page) {
        memory.Map(window + page * small_page, 0x3000'0000 + (3 - page) * small_page, small_page,
                   Tegra::PTEKind::PITCH, false);
    }
    REQUIRE(memory.GetSubmappedRange(window + 0x800, 3 * small_page).size() == 4);
    memory.Unmap(window, 4 * small_page);

    DAddr next_device = 0x1000'0000;
    u64 nonzero = 0;
    u64 queries = 0;
    for (int op = 0; op < 400; ++op) {
        const bool big = random(2) == 0;
        const u64 granule = big ? big_page : small_page;
        GPUVAddr address = window + random(window_size / granule) * granule;
        u64 size = (1 + random(64)) * granule;
        if (random(8) == 0) {
            // Unaligned to the page size the operation uses (mapped by whole pages anyway).
            address = window + random(window_size / small_page) * small_page;
            size = (1 + random(256)) * small_page;
        }
        size = (std::min)(size, window + window_size - address);
        const u32 kind = static_cast<u32>(random(4));
        const Tegra::PTEKind pte_kind = kind == 0 ? Tegra::PTEKind::GENERIC_16BX2
                                                  : Tegra::PTEKind::PITCH;
        switch (random(10)) {
        case 0:
        case 1:
        case 2:
            // Continues the last device range: merges with a neighbour mapped just before.
            memory.Map(address, next_device, size, pte_kind, big);
            next_device += size;
            break;
        case 3:
        case 4:
            next_device = 0x1000'0000 + random(0x4000'0000 / small_page) * small_page;
            memory.Map(address, next_device, size, pte_kind, big);
            next_device += size;
            break;
        case 5:
            // Remaps over the same GPU range with the device range shifted by a page.
            memory.Map(address, next_device + small_page, size, pte_kind, big);
            break;
        case 6:
            memory.MapSparse(address, size, big);
            break;
        default: {
            const u64 pages = random(16);
            const u64 unmap_size = 1 + pages * small_page + random(2) * 0x10;
            memory.Unmap(address, (std::min)(size, unmap_size));
            break;
        }
        }
        for (int query = 0; query < 300; ++query) {
            const GPUVAddr query_address = window - 0x10000 + random(window_size + 0x20000);
            size_t query_size;
            switch (random(4)) {
            case 0:
                query_size = 1 + random(0x100);
                break;
            case 1:
                query_size = 1 + random(0x40000);
                break;
            case 2:
                query_size = 8ULL << 20;
                break;
            default:
                query_size = 1 + random(64ULL << 20);
                break;
            }
            check(query_address, query_size);
            nonzero += memory.MaxContinuousRangeUncached(query_address, query_size) != 0;
            ++queries;
        }
    }
    REQUIRE(nonzero > queries / 10);

    for (const auto& [address, size] : {
             std::pair<GPUVAddr, size_t>{0, 0},
             std::pair<GPUVAddr, size_t>{window, 0},
             std::pair<GPUVAddr, size_t>{address_space_end - 1, 1},
             std::pair<GPUVAddr, size_t>{address_space_end - 1, 2},
             std::pair<GPUVAddr, size_t>{address_space_end, 1},
             std::pair<GPUVAddr, size_t>{window, address_space_end},
             std::pair<GPUVAddr, size_t>{window, (std::numeric_limits<size_t>::max)()},
             std::pair<GPUVAddr, size_t>{(std::numeric_limits<u64>::max)(), 2}}) {
        check(address, size);
    }

    // Mappings at the top of the address space.
    memory.Map(address_space_end - 2 * big_page, 0x3000'0000, 2 * big_page, Tegra::PTEKind::PITCH,
               true);
    for (const u64 back : {u64{1}, u64{0x10}, big_page, 2 * big_page}) {
        check(address_space_end - back, back);
        check(address_space_end - back, back + 1);
    }
}

TEST_CASE("Reads of GPU pages over unmapped device memory return zeros", "[memory_manager]") {
    ScopedSystemTestContext context;
    Core::System system;
    Core::DeviceMemory physical;
    Tegra::MaxwellDeviceMemoryManager device_memory{physical};
    NullRasterizer rasterizer;
    constexpr u64 big_page_bits = 16;
    constexpr u64 big_page = 1ULL << big_page_bits;
    Tegra::MemoryManager memory{system, device_memory, 32, 1ULL << 31, big_page_bits};
    memory.BindRasterizer(&rasterizer);

    // Device addresses nothing backs, like a Switch 2 sparse block nobody wrote yet.
    constexpr GPUVAddr window = 0x4000'0000;
    memory.Map(window, 0x1000'0000, 3 * big_page, Tegra::PTEKind::PITCH, true);
    memory.Map(window + 3 * big_page, 0x2000'0000, 2 * 0x1000, Tegra::PTEKind::PITCH, false);

    const size_t size = 3 * big_page + 2 * 0x1000 - 0x40;
    std::vector<u8> bytes(size, 0xcd);
    memory.ReadBlockUnsafe(window + 0x40, bytes.data(), size);
    REQUIRE(std::ranges::all_of(bytes, [](u8 value) { return value == 0; }));

    std::vector<u32> words(0x400, 0xcdcdcdcd);
    memory.ReadWordsUnsafe(window + big_page - 0x800, words.data(), words.size());
    REQUIRE(std::ranges::all_of(words, [](u32 value) { return value == 0; }));

    std::ranges::fill(bytes, u8{0xcd});
    memory.ReadBlock(window, bytes.data(), size);
    REQUIRE(std::ranges::all_of(bytes, [](u8 value) { return value == 0; }));
}

TEST_CASE("Device unmaps wait for deferred page count changes", "[memory_manager]") {
    Core::DeviceMemory physical;
    Tegra::MaxwellDeviceMemoryManager device_memory{physical};
    NullRasterizer rasterizer;
    device_memory.BindInterface(&rasterizer);

    device_memory.BeginDeferredCachedUpdates();
    std::atomic<bool> unmapped{};
    std::thread unmapper{[&] {
        device_memory.Unmap(0x10000, 0x1000);
        unmapped = true;
    }};
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
    CHECK_FALSE(unmapped);
    device_memory.EndDeferredCachedUpdates();
    unmapper.join();
    REQUIRE(unmapped);
}

TEST_CASE("IsRangeUnbackedZero distinguishes unbacked zeros from kept writes", "[memory_manager]") {
    ScopedSystemTestContext context;
    Core::System system;
    Core::DeviceMemory physical;
    Tegra::MaxwellDeviceMemoryManager device_memory{physical};
    NullRasterizer rasterizer;
    constexpr u64 big_page_bits = 16;
    constexpr u64 big_page = 1ULL << big_page_bits;
    Tegra::MemoryManager memory{system, device_memory, 32, 1ULL << 31, big_page_bits};
    memory.BindRasterizer(&rasterizer);

    constexpr GPUVAddr window = 0x5000'0000;
    constexpr DAddr dev = 0x1000'0000;
    // Completely unmapped GMMU range reads as unbacked zero.
    REQUIRE(memory.IsRangeUnbackedZero(window, 2 * big_page));

    // Mapped to unbacked device pages (like a lazy Switch 2 GPU-only region): still unbacked zero.
    memory.Map(window, dev, 2 * big_page, Tegra::PTEKind::PITCH, true);
    REQUIRE(memory.IsRangeUnbackedZero(window, 2 * big_page));

    // Once a non-zero kept write lands on a page in the range, IsRangeUnbackedZero must return false.
    device_memory.KeepWrites(dev + big_page, 0x1000);
    const u32 marker = 0x12345678;
    REQUIRE(device_memory.WriteKept(dev + big_page, &marker, sizeof(marker)));
    REQUIRE_FALSE(memory.IsRangeUnbackedZero(window, 2 * big_page));
    REQUIRE_FALSE(memory.IsRangeUnbackedZero(window + big_page, 0x1000));
    REQUIRE(memory.IsRangeUnbackedZero(window, big_page));
}

namespace {

class RecordingRasterizer final : public VideoCore::RasterizerInterface {
public:
    struct Call {
        DAddr addr;
        u64 size;
        VideoCommon::CacheType which;
        u8 first_byte_observed{};
    };

    explicit RecordingRasterizer(Tegra::MaxwellDeviceMemoryManager& device_memory_)
        : device_memory{device_memory_} {}

    void Draw(bool, u32) override {}
    void DrawTexture() override {}
    void Clear(u32) override {}
    void DispatchCompute() override {}
    void ResetCounter(VideoCommon::QueryType) override {}
    void Query(GPUVAddr, VideoCommon::QueryType, VideoCommon::QueryPropertiesFlags, u32,
               u32) override {}
    void BindGraphicsUniformBuffer(size_t, u32, GPUVAddr, u32) override {}
    void DisableGraphicsUniformBuffer(size_t, u32) override {}
    void SignalFence(std::function<void()>&&) override {}
    void SyncOperation(std::function<void()>&&) override {}
    void SignalSyncPoint(u32) override {}
    void SignalReference() override {}
    void ReleaseFences(bool) override {}
    void FlushAll() override {}
    void FlushRegion(DAddr addr, u64 size, VideoCommon::CacheType which) override {
        flushes.push_back(Call{addr, size, which, SampleByte(addr)});
    }
    bool MustFlushRegion(DAddr addr, u64 size, VideoCommon::CacheType which) override {
        dirty_checks.push_back(Call{addr, size, which, SampleByte(addr)});
        return dirty_target != 0 && addr <= dirty_target && dirty_target < addr + size;
    }
    VideoCore::RasterizerDownloadArea GetFlushArea(DAddr addr, u64 size) override {
        return {addr, addr + size, false};
    }
    void PrepareRegionWrite(DAddr addr, u64 size, VideoCommon::CacheType which) override {
        prepares.push_back(Call{addr, size, which, SampleByte(addr)});
    }
    void InvalidateRegion(DAddr addr, u64 size, VideoCommon::CacheType which) override {
        invalidations.push_back(Call{addr, size, which, SampleByte(addr)});
    }
    void OnCacheInvalidation(DAddr, u64) override {}
    bool OnCPUWrite(DAddr, u64) override {
        return false;
    }
    void InvalidateGPUCache() override {}
    void UnmapMemory(DAddr addr, u64 size) override {
        unmaps.emplace_back(addr, size);
        if (on_unmap) {
            std::exchange(on_unmap, {})();
        }
    }
    struct GpuModifyCall {
        size_t as_id;
        GPUVAddr addr;
        u64 size;
    };

    void ModifyGPUMemory(size_t as_id, GPUVAddr addr, u64 size) override {
        gpu_modifications.push_back(GpuModifyCall{as_id, addr, size});
    }
    void FlushAndInvalidateRegion(DAddr, u64, VideoCommon::CacheType) override {}
    void WaitForIdle() override {}
    void FragmentBarrier() override {}
    void TiledCacheBarrier() override {}
    void FlushCommands() override {}
    void TickFrame() override {}
    Tegra::Engines::AccelerateDMAInterface& AccessAccelerateDMA() override {
        std::terminate();
    }
    void AccelerateInlineToMemory(GPUVAddr, size_t, std::span<const u8>) override {}

    void ClearCalls() {
        flushes.clear();
        prepares.clear();
        invalidations.clear();
        dirty_checks.clear();
        gpu_modifications.clear();
    }

    DAddr dirty_target{};
    std::vector<Call> flushes;
    std::vector<Call> prepares;
    std::vector<Call> invalidations;
    std::vector<Call> dirty_checks;
    std::vector<GpuModifyCall> gpu_modifications;
    std::vector<std::pair<DAddr, u64>> unmaps;
    std::function<void()> on_unmap;

private:
    u8 SampleByte(DAddr addr) const {
        u8 value = 0;
        if (device_memory.ReadKept(addr, &value, sizeof(value))) {
            return value;
        }
        return 0;
    }

    Tegra::MaxwellDeviceMemoryManager& device_memory;
};

} // namespace

TEST_CASE("An unmap keeps its ranges while another one runs", "[memory_manager]") {
    ScopedSystemTestContext context;
    Core::System system;
    Core::DeviceMemory physical;
    Tegra::MaxwellDeviceMemoryManager device_memory{physical};
    RecordingRasterizer rasterizer{device_memory};
    Tegra::MemoryManager memory{system, device_memory, 32, 1ULL << 31, 16};
    memory.BindRasterizer(&rasterizer);
    constexpr u64 page = 0x1000;
    constexpr GPUVAddr split = 0x2000'0000;
    constexpr GPUVAddr other = 0x3000'0000;
    memory.Map(split, 0x1000'0000, page, Tegra::PTEKind::PITCH, false);
    memory.Map(split + page, 0x1100'0000, page, Tegra::PTEKind::PITCH, false);
    memory.Map(other, 0x1200'0000, page, Tegra::PTEKind::PITCH, false);

    // As the GPU thread does while the caller waits for it in UnmapMemory.
    rasterizer.on_unmap = [&] { memory.Unmap(other, page); };
    memory.Unmap(split, 2 * page);
    CHECK(rasterizer.unmaps == std::vector<std::pair<DAddr, u64>>{
                                   {0x1000'0000, page}, {0x1200'0000, page}, {0x1100'0000, page}});
}

TEST_CASE("MemoryManager coalesces contiguous device runs across Flush, Invalidate, Read, Write",
          "[memory_manager]") {
    ScopedSystemTestContext context;
    Core::System system;
    Core::DeviceMemory physical;
    Tegra::MaxwellDeviceMemoryManager device_memory{physical};
    RecordingRasterizer rasterizer{device_memory};
    constexpr u64 big_page_bits = 16;
    constexpr u64 small_page = 0x1000;
    constexpr u64 big_page = 1ULL << big_page_bits;
    Tegra::MemoryManager memory{system, device_memory, 32, 1ULL << 31, big_page_bits};
    memory.BindRasterizer(&rasterizer);

    // Back 256 KiB of device memory with distinct bytes via kept writes.
    constexpr DAddr dev_base = 0x1000'0000;
    constexpr size_t backing_size = 4 * big_page;
    device_memory.KeepWrites(dev_base, backing_size);
    std::vector<u8> init_page(small_page);
    for (size_t off = 0; off < backing_size; off += small_page) {
        std::memset(init_page.data(), static_cast<u8>((off / small_page) + 1), small_page);
        REQUIRE(device_memory.WriteKept(dev_base + off, init_page.data(), small_page));
    }

    // 1) Mixed 64 KiB big page + 4 contiguous 4 KiB short pages -> 1 coalesced 80 KiB run.
    constexpr GPUVAddr va_contig = 0x2000'0000;
    memory.Map(va_contig, dev_base, big_page, Tegra::PTEKind::PITCH, true);
    memory.Map(va_contig + big_page, dev_base + big_page, 4 * small_page, Tegra::PTEKind::PITCH,
               false);

    rasterizer.ClearCalls();
    memory.FlushRegion(va_contig, big_page + 4 * small_page, VideoCommon::CacheType::TextureCache);
    REQUIRE(rasterizer.flushes.size() == 1);
    REQUIRE(rasterizer.flushes[0].addr == dev_base);
    REQUIRE(rasterizer.flushes[0].size == big_page + 4 * small_page);
    REQUIRE(rasterizer.flushes[0].which == VideoCommon::CacheType::TextureCache);

    rasterizer.ClearCalls();
    memory.InvalidateRegion(va_contig, big_page + 4 * small_page, VideoCommon::CacheType::All);
    REQUIRE(rasterizer.invalidations.size() == 1);
    REQUIRE(rasterizer.invalidations[0].addr == dev_base);
    REQUIRE(rasterizer.invalidations[0].size == big_page + 4 * small_page);
    REQUIRE(rasterizer.invalidations[0].which == VideoCommon::CacheType::All);

    rasterizer.ClearCalls();
    rasterizer.dirty_target = dev_base + big_page + 2 * small_page;
    REQUIRE(memory.IsMemoryDirty(va_contig, big_page + 4 * small_page,
                                 VideoCommon::CacheType::BufferCache));
    REQUIRE(rasterizer.dirty_checks.size() == 1);
    REQUIRE(rasterizer.dirty_checks[0].addr == dev_base);
    REQUIRE(rasterizer.dirty_checks[0].size == big_page + 4 * small_page);

    // 2) ReadBlock coalesces FlushRegion on contiguous pages and preserves exact bytes.
    std::vector<u8> read_out(big_page + 4 * small_page, 0);
    rasterizer.ClearCalls();
    memory.ReadBlock(va_contig, read_out.data(), read_out.size(), VideoCommon::CacheType::All);
    REQUIRE(rasterizer.flushes.size() == 1);
    REQUIRE(rasterizer.flushes[0].addr == dev_base);
    REQUIRE(rasterizer.flushes[0].size == read_out.size());
    REQUIRE(read_out[0] == 1);
    REQUIRE(read_out[big_page] == static_cast<u8>((big_page / small_page) + 1));

    // 3) WriteBlock coalesces PrepareRegionWrite + InvalidateRegion and preserves pre/post ordering.
    std::vector<u8> write_in(big_page + 4 * small_page, 0xA5);
    rasterizer.ClearCalls();
    memory.WriteBlock(va_contig, write_in.data(), write_in.size(), VideoCommon::CacheType::All);
    REQUIRE(rasterizer.prepares.size() == 1);
    REQUIRE(rasterizer.prepares[0].addr == dev_base);
    REQUIRE(rasterizer.prepares[0].size == write_in.size());
    REQUIRE(rasterizer.prepares[0].first_byte_observed == 1); // Strictly BEFORE guest DRAM write.
    REQUIRE(rasterizer.invalidations.size() == 1);
    REQUIRE(rasterizer.invalidations[0].addr == dev_base);
    REQUIRE(rasterizer.invalidations[0].size == write_in.size());
    REQUIRE(rasterizer.invalidations[0].first_byte_observed == 0xA5); // Strictly AFTER DRAM write.

    // 4) Unmapped hole, physical gap, and aliased GPUVA pages must NOT coalesce.
    constexpr GPUVAddr va_split = 0x3000'0000;
    // Page 0: dev_base + 0x0000
    // Page 1: dev_base + 0x1000 (contiguous with page 0 -> run 0 = 8 KiB)
    // Page 2: UNMAPPED hole
    // Page 3: dev_base + 0x2000 (adjacent DAddr to page 1, separated by hole -> run 1 = 4 KiB)
    // Page 4: dev_base + 0x5000 (physical gap -> run 2 = 4 KiB)
    // Page 5: dev_base + 0x5000 (aliased same DAddr -> run 3 = 4 KiB)
    memory.Map(va_split + 0 * small_page, dev_base + 0 * small_page, 2 * small_page,
               Tegra::PTEKind::PITCH, false);
    memory.Map(va_split + 3 * small_page, dev_base + 2 * small_page, small_page,
               Tegra::PTEKind::PITCH, false);
    memory.Map(va_split + 4 * small_page, dev_base + 5 * small_page, small_page,
               Tegra::PTEKind::PITCH, false);
    memory.Map(va_split + 5 * small_page, dev_base + 5 * small_page, small_page,
               Tegra::PTEKind::PITCH, false);

    rasterizer.ClearCalls();
    memory.FlushRegion(va_split, 6 * small_page, VideoCommon::CacheType::TextureCache);
    REQUIRE(rasterizer.flushes.size() == 4);
    REQUIRE(rasterizer.flushes[0].addr == dev_base + 0 * small_page);
    REQUIRE(rasterizer.flushes[0].size == 2 * small_page);
    REQUIRE(rasterizer.flushes[1].addr == dev_base + 2 * small_page);
    REQUIRE(rasterizer.flushes[1].size == small_page);
    REQUIRE(rasterizer.flushes[2].addr == dev_base + 5 * small_page);
    REQUIRE(rasterizer.flushes[2].size == small_page);
    REQUIRE(rasterizer.flushes[3].addr == dev_base + 5 * small_page);
    REQUIRE(rasterizer.flushes[3].size == small_page);

    rasterizer.ClearCalls();
    memory.InvalidateRegion(va_split, 6 * small_page, VideoCommon::CacheType::BufferCache);
    REQUIRE(rasterizer.invalidations.size() == 4);
    REQUIRE(rasterizer.invalidations[0].size == 2 * small_page);
    REQUIRE(rasterizer.invalidations[1].addr == dev_base + 2 * small_page);
    REQUIRE(rasterizer.invalidations[2].addr == dev_base + 5 * small_page);
    REQUIRE(rasterizer.invalidations[3].addr == dev_base + 5 * small_page);

    // ReadBlock across hole + gap + alias: zeros the hole, reads exact bytes everywhere else.
    std::memset(init_page.data(), 0x5C, small_page);
    REQUIRE(device_memory.WriteKept(dev_base + 5 * small_page, init_page.data(), small_page));
    std::vector<u8> split_read(6 * small_page, 0xFF);
    rasterizer.ClearCalls();
    memory.ReadBlock(va_split, split_read.data(), split_read.size(), VideoCommon::CacheType::All);
    REQUIRE(rasterizer.flushes.size() == 4);
    REQUIRE(split_read[0] == 0xA5);
    REQUIRE(split_read[2 * small_page] == 0); // Unmapped hole must be zeroed.
    REQUIRE(split_read[2 * small_page + small_page - 1] == 0);
    REQUIRE(split_read[4 * small_page] == 0x5C);
    REQUIRE(split_read[5 * small_page] == 0x5C);

    // WriteBlock across hole + gap + alias: 4 coalesced prepares/invalidations, last alias wins.
    std::vector<u8> split_write(6 * small_page, 0);
    std::memset(split_write.data() + 0 * small_page, 0x11, 2 * small_page);
    std::memset(split_write.data() + 2 * small_page, 0x22, small_page);
    std::memset(split_write.data() + 3 * small_page, 0x33, small_page);
    std::memset(split_write.data() + 4 * small_page, 0x44, small_page);
    std::memset(split_write.data() + 5 * small_page, 0x55, small_page);
    rasterizer.ClearCalls();
    memory.WriteBlock(va_split, split_write.data(), split_write.size(),
                      VideoCommon::CacheType::All);
    REQUIRE(rasterizer.prepares.size() == 4);
    REQUIRE(rasterizer.invalidations.size() == 4);
    auto read_kept_byte = [&](DAddr addr) {
        u8 v = 0;
        REQUIRE(device_memory.ReadKept(addr, &v, sizeof(v)));
        return v;
    };
    REQUIRE(read_kept_byte(dev_base + 0 * small_page) == 0x11);
    REQUIRE(read_kept_byte(dev_base + 1 * small_page) == 0x11);
    REQUIRE(read_kept_byte(dev_base + 2 * small_page) == 0x33);
    REQUIRE(read_kept_byte(dev_base + 5 * small_page) == 0x55);

    // WriteBlockUnsafe without render_unlend skips both PrepareRegionWrite and InvalidateRegion.
    std::vector<u8> unsafe_write(2 * small_page, 0x6A);
    rasterizer.ClearCalls();
    memory.WriteBlockUnsafe(va_split, unsafe_write.data(), unsafe_write.size());
    REQUIRE(rasterizer.prepares.empty());
    REQUIRE(rasterizer.invalidations.empty());
    REQUIRE(read_kept_byte(dev_base + 0 * small_page) == 0x6A);
    REQUIRE(read_kept_byte(dev_base + 1 * small_page) == 0x6A);
}

TEST_CASE("MemoryManager notifies ModifyGPUMemory when Mapped pages change device address",
          "[memory_manager]") {
    ScopedSystemTestContext context;
    Core::System system;
    Core::DeviceMemory physical;
    Tegra::MaxwellDeviceMemoryManager device_memory{physical};
    RecordingRasterizer rasterizer{device_memory};
    constexpr u64 big_page_bits = 16;
    constexpr u64 small_page = 0x1000;
    constexpr u64 big_page = 1ULL << big_page_bits;
    Tegra::MemoryManager memory{system, device_memory, 32, 1ULL << 31, big_page_bits};
    memory.BindRasterizer(&rasterizer);

    constexpr DAddr sparse_dev = 0x1000'0000;
    constexpr DAddr tile_dev = 0x2000'0000;
    device_memory.KeepWrites(sparse_dev, 4 * big_page);
    device_memory.KeepWrites(tile_dev, 2 * big_page);
    std::vector<u8> tile_bytes(big_page, 0x7E);
    REQUIRE(device_memory.WriteKept(tile_dev, tile_bytes.data(), tile_bytes.size()));

    // Small-page path (Switch 2 lazy GPU-only sparse region + 64 KiB tile remap).
    constexpr GPUVAddr va_small = 0x3000'0000;
    rasterizer.ClearCalls();
    memory.Map(va_small, sparse_dev, 4 * big_page, Tegra::PTEKind::PITCH, false);
    REQUIRE(rasterizer.gpu_modifications.size() == 1);
    REQUIRE(rasterizer.gpu_modifications[0].addr == va_small);
    REQUIRE(rasterizer.gpu_modifications[0].size == 4 * big_page);

    // Idempotent remap to the exact same device range must not spuriously invalidate.
    rasterizer.ClearCalls();
    memory.Map(va_small, sparse_dev, 4 * big_page, Tegra::PTEKind::PITCH, false);
    REQUIRE(rasterizer.gpu_modifications.empty());

    // Remapping one 64 KiB tile inside the already-mapped region must notify once for that tile.
    rasterizer.ClearCalls();
    memory.Map(va_small + big_page, tile_dev, big_page, Tegra::PTEKind::PITCH, false);
    REQUIRE(rasterizer.gpu_modifications.size() == 1);
    REQUIRE(rasterizer.gpu_modifications[0].addr == va_small + big_page);
    REQUIRE(rasterizer.gpu_modifications[0].size == big_page);
    REQUIRE_FALSE(memory.IsContinuousRange(va_small, 4 * big_page));

    std::vector<u8> read_back(small_page, 0);
    memory.ReadBlockUnsafe(va_small + big_page, read_back.data(), read_back.size());
    REQUIRE(read_back[0] == 0x7E);

    // Partial-overlap remap: leading and trailing pages keep their device address; only middle changes.
    rasterizer.ClearCalls();
    memory.Map(va_small + big_page - small_page, sparse_dev + big_page - small_page,
               big_page + 2 * small_page, Tegra::PTEKind::PITCH, false);
    REQUIRE(rasterizer.gpu_modifications.size() == 1);
    REQUIRE(rasterizer.gpu_modifications[0].addr == va_small + big_page);
    REQUIRE(rasterizer.gpu_modifications[0].size == big_page);
    REQUIRE(memory.IsContinuousRange(va_small, 4 * big_page));

    memory.ReadBlockUnsafe(va_small + big_page, read_back.data(), read_back.size());
    REQUIRE(read_back[0] == 0);

    // Big-page path: initial map, idempotent remap, changed remap, and partial-overlap remap.
    constexpr GPUVAddr va_big = 0x4000'0000;
    rasterizer.ClearCalls();
    memory.Map(va_big, sparse_dev, 4 * big_page, Tegra::PTEKind::PITCH, true);
    REQUIRE(rasterizer.gpu_modifications.size() == 1);
    REQUIRE(rasterizer.gpu_modifications[0].addr == va_big);
    REQUIRE(rasterizer.gpu_modifications[0].size == 4 * big_page);

    rasterizer.ClearCalls();
    memory.Map(va_big, sparse_dev, 4 * big_page, Tegra::PTEKind::PITCH, true);
    REQUIRE(rasterizer.gpu_modifications.empty());

    rasterizer.ClearCalls();
    memory.Map(va_big + big_page, tile_dev, 2 * big_page, Tegra::PTEKind::PITCH, true);
    REQUIRE(rasterizer.gpu_modifications.size() == 1);
    REQUIRE(rasterizer.gpu_modifications[0].addr == va_big + big_page);
    REQUIRE(rasterizer.gpu_modifications[0].size == 2 * big_page);

    rasterizer.ClearCalls();
    memory.Map(va_big, sparse_dev, 4 * big_page, Tegra::PTEKind::PITCH, true);
    REQUIRE(rasterizer.gpu_modifications.size() == 1);
    REQUIRE(rasterizer.gpu_modifications[0].addr == va_big + big_page);
    REQUIRE(rasterizer.gpu_modifications[0].size == 2 * big_page);
}

TEST_CASE("Every query sees the small pages mapped in a big page reservation", "[memory_manager]") {
    const u64 big_page_bits = GENERATE(16ULL, 17ULL);
    CAPTURE(big_page_bits);
    ScopedSystemTestContext context;
    Core::System system;
    Core::DeviceMemory physical;
    Tegra::MaxwellDeviceMemoryManager device_memory{physical};
    RecordingRasterizer rasterizer{device_memory};
    Tegra::MemoryManager memory{system, device_memory, 32, 1ULL << 31, big_page_bits};
    memory.BindRasterizer(&rasterizer);

    constexpr u64 small_page = 0x1000;
    constexpr GPUVAddr window = 0x3000'0000;
    constexpr DAddr dev = 0x1000'0000;
    const u64 big_page = 1ULL << big_page_bits;
    const u64 window_size = 2 * big_page;
    const size_t big_pages = big_page / small_page;
    const size_t pages = window_size / small_page;

    // Each device page holds a byte of its own.
    device_memory.KeepWrites(dev, window_size);
    const auto fill = [&] {
        for (size_t page = 0; page < pages; ++page) {
            const std::vector<u8> bytes(small_page, static_cast<u8>(page + 1));
            REQUIRE(device_memory.WriteKept(dev + page * small_page, bytes.data(), bytes.size()));
        }
    };
    fill();

    // The device address of each small page of the window, 0 where nothing is mapped.
    std::vector<DAddr> expected(pages);
    const auto check_range = [&](size_t first, size_t last) {
        CAPTURE(first, last);
        const GPUVAddr address = window + first * small_page;
        const size_t size = (last - first) * small_page;
        std::vector<std::pair<GPUVAddr, size_t>> gpu_runs;
        std::vector<std::pair<DAddr, size_t>> device_runs;
        bool full = true;
        for (size_t page = first; page < last; ++page) {
            if (expected[page] == 0) {
                full = false;
            } else if (page != first && expected[page - 1] != 0 &&
                       expected[page - 1] + small_page == expected[page]) {
                gpu_runs.back().second += small_page;
                device_runs.back().second += small_page;
            } else {
                gpu_runs.emplace_back(window + page * small_page, small_page);
                device_runs.emplace_back(expected[page], small_page);
            }
        }
        const bool mapped = expected[first] != 0;
        const bool empty = gpu_runs.empty();
        const size_t continuous = mapped ? gpu_runs.front().second : 0;

        REQUIRE(memory.GpuToCpuAddress(address).value_or(0) == expected[first]);
        REQUIRE(memory.GpuToCpuSpan(address, size).first.value_or(0) == expected[first]);
        REQUIRE(memory.MaxContinuousRange(address, size) == continuous);
        REQUIRE(memory.MaxContinuousRangeUncached(address, size) == continuous);
        REQUIRE(memory.IsContinuousRange(address, size) == (continuous == size));
        REQUIRE(memory.IsFullyMappedRange(address, size) == full);
        REQUIRE(std::ranges::equal(memory.GetSubmappedRange(address, size), gpu_runs));
        REQUIRE(std::ranges::equal(memory.GetSubmappedRangeUncached(address, size), gpu_runs));
        REQUIRE(std::ranges::equal(memory.GetSubmappedDeviceRange(address, size), device_runs));
        REQUIRE(
            std::ranges::equal(memory.GetSubmappedDeviceRangeUncached(address, size), device_runs));
        rasterizer.dirty_target = empty ? 0 : device_runs.back().first;
        REQUIRE(memory.IsMemoryDirty(address, size) == !empty);
        rasterizer.dirty_checks.clear();
        // Kept writes are neither zeros nor readable in place.
        REQUIRE(memory.IsRangeUnbackedZero(address, size) == empty);
        std::vector<std::span<const u8>> spans;
        REQUIRE(memory.CollectReadableHostSpans(address, size, spans) == empty);
        REQUIRE(spans.empty());
    };
    const auto check = [&] {
        for (size_t first = 0; first < pages; ++first) {
            for (size_t last = first + 1; last <= pages; ++last) {
                check_range(first, last);
            }
        }
        std::vector<u8> content(window_size);
        for (size_t page = 0; page < pages; ++page) {
            if (expected[page] != 0) {
                std::memset(content.data() + page * small_page,
                            static_cast<u8>((expected[page] - dev) / small_page + 1), small_page);
            }
        }
        std::vector<u8> read(window_size, 0xCD);
        memory.ReadBlock(window, read.data(), read.size());
        REQUIRE(read == content);
        std::ranges::fill(read, u8{0xCD});
        memory.ReadBlockUnsafe(window, read.data(), read.size());
        REQUIRE(read == content);

        // A write reaches the pages mapped in the window and no other.
        const std::vector<u8> written(window_size, 0xEE);
        memory.WriteBlock(window, written.data(), written.size());
        for (size_t page = 0; page < pages; ++page) {
            CAPTURE(page);
            const DAddr address = dev + page * small_page;
            u8 byte{};
            REQUIRE(device_memory.ReadKept(address, &byte, sizeof(byte)));
            const bool reached = std::ranges::find(expected, address) != expected.end();
            REQUIRE(byte == (reached ? 0xEE : page + 1));
        }
        fill();
    };
    const auto map = [&](size_t page, size_t device_page, size_t count, bool big) {
        memory.Map(window + page * small_page, dev + device_page * small_page, count * small_page,
                   Tegra::PTEKind::PITCH, big);
        for (size_t i = 0; i < count; ++i) {
            expected[page + i] = dev + (device_page + i) * small_page;
        }
    };
    const auto clear = [&](size_t page, size_t count) {
        std::fill_n(expected.begin() + page, count, DAddr{});
    };

    // Nothing in the reservation.
    memory.MapSparse(window, window_size, true);
    check();

    // A buffer across its two big pages, and another in the first.
    const size_t across = big_pages - 2;
    map(across, 3, 4, false);
    check();
    map(1, 9, 1, false);
    check();

    // The first buffer goes, as nvhost-as-gpu unmaps one in a reservation: its small pages stay
    // reserved, next to a mapped one in the first big page and alone in the second.
    memory.MapSparse(window + across * small_page, 4 * small_page, false);
    clear(across, 4);
    check();

    // Reserving the first big page again drops the other one, and the caches hear of it.
    rasterizer.ClearCalls();
    memory.MapSparse(window, big_page, true);
    clear(0, big_pages);
    REQUIRE(std::ranges::any_of(rasterizer.gpu_modifications, [&](const auto& call) {
        return call.addr <= window + small_page && window + 2 * small_page <= call.addr + call.size;
    }));
    check();

    // Reserving the second one again leaves its reserved small pages: they still count as empty,
    // also next to a mapped one.
    memory.MapSparse(window + big_page, big_page, true);
    check();
    map(big_pages + 2, 7, 1, false);
    check();

    // A reservation that ends inside a big page drops the small pages up to there, at once.
    map(across, 3, 4, false);
    rasterizer.ClearCalls();
    memory.MapSparse(window, big_page + small_page, true);
    clear(0, big_pages + 1);
    REQUIRE(rasterizer.gpu_modifications.size() == 1);
    REQUIRE(rasterizer.gpu_modifications[0].addr == window + across * small_page);
    REQUIRE(rasterizer.gpu_modifications[0].size == 3 * small_page);
    check();
    memory.MapSparse(window + big_page, big_page, true);
    clear(big_pages, big_pages);
    check();

    // Also when a big page was mapped over the small ones in between.
    map(2, 5, 2, false);
    map(0, 0, big_pages, true);
    check();
    memory.MapSparse(window, big_page, true);
    clear(0, big_pages);
    check();

    // Unmap of one small page: its device page is reported, and its neighbour stays.
    map(2, 5, 2, false);
    rasterizer.unmaps.clear();
    memory.Unmap(window + 2 * small_page, small_page);
    clear(2, 1);
    CHECK(rasterizer.unmaps ==
          std::vector<std::pair<DAddr, u64>>{{dev + 5 * small_page, small_page}});
    check();

    memory.Unmap(window, window_size);
    clear(0, pages);
    check();

    // A reservation that does not fit in the address space changes nothing.
    constexpr GPUVAddr space_end = 1ULL << 32;
    memory.Map(space_end - small_page, dev, small_page, Tegra::PTEKind::PITCH, false);
    memory.MapSparse(space_end - big_page, 2 * big_page, true);
    memory.MapSparse(space_end, big_page, true);
    REQUIRE(memory.GpuToCpuAddress(space_end - small_page) == dev);
    REQUIRE(memory.MaxContinuousRange(space_end - small_page, small_page) == small_page);
}
