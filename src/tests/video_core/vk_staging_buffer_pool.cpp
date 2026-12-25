// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <exception>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "common/scope_exit.h"
#include "common/settings.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"

#include "tests/video_core/vulkan_test_device.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

TEST_CASE("Vulkan staging: follower threads can reuse and retire the same pool",
          "[vulkan_staging_threads]") {
    VideoCore::Tests::VulkanTestDevice test;
    auto& render_thread = Settings::values.render_thread;
    const bool previous = render_thread.GetValue();
    render_thread.SetValue(true);
    SCOPE_EXIT {
        render_thread.SetValue(previous);
    };
    Vulkan::MemoryAllocator allocator(*test.device);
    Vulkan::StateTracker state_tracker;
    Vulkan::Scheduler scheduler(*test.device, state_tracker);
    if (!scheduler.RenderRecordersEnabled()) {
        SKIP("Render thread explicitly disabled in the environment");
    }
    Vulkan::StagingBufferPool pool(*test.device, allocator, scheduler, nullptr, 16);

    constexpr size_t size = 4096;
    constexpr size_t batch = 32;
    constexpr auto usage = Vulkan::MemoryUsage::Download;
    std::array<std::array<Vulkan::StagingBufferRef, batch>, 2> refs{};
    std::array<u64, 2 * batch> warmed{};
    for (size_t side = 0; side < refs.size(); ++side) {
        for (size_t i = 0; i < batch; ++i) {
            auto& ref = refs[side][i];
            ref = pool.Request(size, usage, true);
            REQUIRE(ref.buffer != VK_NULL_HANDLE);
            warmed[side * batch + i] = ref.index;
        }
    }
    for (auto& side : refs) {
        for (auto& ref : side) {
            pool.FreeDeferred(ref);
        }
    }
    std::ranges::sort(warmed);
    scheduler.Finish();

    for (u32 round = 0; round < 64; ++round) {
        std::barrier phase{2};
        std::array<std::exception_ptr, 2> errors{};
        const auto run = [&](size_t side) {
            size_t count = 0;
            phase.arrive_and_wait();
            try {
                for (auto& ref : refs[side]) {
                    ref = pool.Request(size, usage, true);
                    ++count;
                }
            } catch (...) {
                errors[side] = std::current_exception();
            }
            phase.arrive_and_wait();
            for (size_t i = 0; i < count; ++i) {
                pool.FreeDeferred(refs[side][i]);
            }
        };
        std::jthread render{run, 1};
        run(0);
        render.join();
        REQUIRE_FALSE(errors[0]);
        REQUIRE_FALSE(errors[1]);
        std::array<u64, warmed.size()> ids{};
        for (size_t side = 0; side < refs.size(); ++side) {
            for (size_t i = 0; i < batch; ++i) {
                REQUIRE(refs[side][i].buffer != VK_NULL_HANDLE);
                ids[side * batch + i] = refs[side][i].index;
            }
        }
        std::ranges::sort(ids);
        REQUIRE(ids == warmed);
        REQUIRE(pool.CachedBytes(usage) == warmed.size() * size);
        scheduler.Finish();
    }
    pool.ReleaseMemory();
    REQUIRE(pool.CachedBytes(usage) == 0);
}

TEST_CASE("StreamRing: ExtendTick protects regions across mid-configure flushes", "[video_core]") {
    constexpr size_t RegionSize = 4096;
    constexpr size_t NumRegions = 4;
    Vulkan::StreamRing<NumRegions> ring(RegionSize * NumRegions, 256);

    u64 gpu_done = 0;
    const auto is_free = [&](u64 tick) { return gpu_done >= tick; };

    // Allocate across regions 0..3 at tick 1.
    REQUIRE(ring.Allocate(RegionSize, 1, is_free) == 0U);
    REQUIRE(ring.Allocate(RegionSize, 1, is_free) == RegionSize);
    REQUIRE(ring.Allocate(RegionSize, 1, is_free) == RegionSize * 2);
    REQUIRE(ring.Allocate(RegionSize - 256, 1, is_free) == RegionSize * 3);

    // Mid-configure flush moved the draw to tick 2: extend tick 1 regions to tick 2.
    ring.ExtendTick(1, 2);

    // Once GPU finishes tick 1 only, region 0 must still NOT be recycled.
    gpu_done = 1;
    REQUIRE_FALSE(ring.Allocate(256, 3, is_free).has_value());

    // Once GPU finishes tick 2, wrapping into region 0 succeeds.
    gpu_done = 2;
    const auto wrapped = ring.Allocate(RegionSize - 256, 3, is_free);
    REQUIRE(wrapped == 0U);
}

// #3369: a request that can't be met returns nothing, so a caller that can skip or retry its work
// does not throw from the GPU thread and abort the process. This one is refused by its size, before
// any allocation; vk_upload_staging_memory.cpp has the ones the device refuses.
TEST_CASE("Vulkan staging: a request of 4 GiB or more returns nothing", "[vulkan_staging_oom]") {
    VideoCore::Tests::VulkanTestDevice test;
    Vulkan::MemoryAllocator allocator(*test.device);
    Vulkan::StateTracker state_tracker;
    Vulkan::Scheduler scheduler(*test.device, state_tracker);
    Vulkan::StagingBufferPool pool(*test.device, allocator, scheduler);

    CHECK_FALSE(pool.TryRequest(size_t{1} << 32, Vulkan::MemoryUsage::DeviceLocal, true));
    // 1 TiB: no device backs it, and the pool rounds a request up to a power of two under a 32-bit
    // level, which used to wrap a request this large to a small buffer.
    constexpr size_t impossible = size_t{1} << 40;
    CHECK_FALSE(pool.TryRequest(impossible, Vulkan::MemoryUsage::DeviceLocal, true));
    CHECK_FALSE(pool.TryRequest(impossible, Vulkan::MemoryUsage::Download, true));
    CHECK_FALSE(pool.TryRequest(impossible, Vulkan::MemoryUsage::Download));
    REQUIRE_THROWS_AS(pool.Request(impossible, Vulkan::MemoryUsage::DeviceLocal, true),
                      Vulkan::vk::Exception);

    auto fits = pool.TryRequest(1 << 20, Vulkan::MemoryUsage::Download, true);
    REQUIRE(fits);
    CHECK(fits->buffer != VK_NULL_HANDLE);
    CHECK(fits->mapped_span.size() == (1u << 20));
    pool.FreeDeferred(*fits);
}

TEST_CASE("Vulkan staging: failures are logged once in ten seconds for each size",
          "[vulkan_staging_oom]") {
    Vulkan::StagingFailureLog log;
    const Vulkan::StagingFailureLog::Clock::time_point start{std::chrono::hours{1}};
    CHECK(log.ShouldLog(24 << 20, start));
    CHECK_FALSE(log.ShouldLog(24 << 20, start + std::chrono::seconds{9}));
    // Another size may be the one that ends the process.
    CHECK(log.ShouldLog(48 << 20, start + std::chrono::seconds{9}));
    CHECK(log.ShouldLog(24 << 20, start + std::chrono::seconds{10}));
    CHECK(log.ShouldLog(0, start));
    CHECK(log.ShouldLog(~size_t{0}, start));
}
