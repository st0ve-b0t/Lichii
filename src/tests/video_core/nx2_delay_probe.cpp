// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <chrono>
#include <string_view>

#include <catch2/catch_test_macros.hpp>

// First: the X11 headers behind the Vulkan ones define macros it can't be read with.
#include "video_core/renderer_vulkan/ab_switches.h"

#include "tests/video_core/vulkan_test_device.h"
#include "video_core/nx2_delay_probe.h"
#include "video_core/renderer_vulkan/vk_gpu_delay.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

namespace {

using namespace VideoCommon::DelayProbe;
using VideoCommon::DrainSite;

u64 AddedNs(Place place) {
    return g_added_ns[static_cast<size_t>(place)].load();
}

template <Place place>
struct On {
    On() {
        Switch<place>().Set(true);
    }
    ~On() {
        Switch<place>().Set(false);
    }
};

} // Anonymous namespace

TEST_CASE("Delay probe: only a place that is on is delayed", "[video_core]") {
    const u64 back = AddedNs(Place::Back);
    const u64 reads = AddedNs(Place::Reads);
    At<Place::Back>();
    At<Place::Reads>();
    REQUIRE(AddedNs(Place::Back) == back);
    {
        const On<Place::Back> on;
        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < 100; ++i) {
            At<Place::Back>();
            At<Place::Reads>();
        }
        const auto took = std::chrono::steady_clock::now() - start;
        const u64 added = AddedNs(Place::Back) - back;
        // What it says it added is what passed, at least the asked amount.
        CHECK(added >= 100 * DelayNs[static_cast<size_t>(Place::Back)]);
        CHECK(took >= std::chrono::nanoseconds{added});
    }
    const u64 after = AddedNs(Place::Back);
    At<Place::Back>();
    CHECK(AddedNs(Place::Back) == after);
    CHECK(AddedNs(Place::Reads) == reads);
}

TEST_CASE("Delay probe: the front is delayed once in so many macros", "[video_core]") {
    const On<Place::Front> on;
    int delayed = 0;
    for (u32 i = 0; i < MacrosPerDelay * 5; ++i) {
        const u64 before = AddedNs(Place::Front);
        AtFrontMacro();
        delayed += AddedNs(Place::Front) != before ? 1 : 0;
    }
    CHECK(delayed == 5);
}

TEST_CASE("Delay probe: the front's waits by place", "[video_core]") {
    const On<Place::Drains> drains;
    const On<Place::Lists> lists;
    for (u32 index = 0; index < static_cast<u32>(DrainSite::Count); ++index) {
        const auto site = static_cast<DrainSite>(index);
        const u64 drains_before = AddedNs(Place::Drains);
        const u64 lists_before = AddedNs(Place::Lists);
        AfterFrontWait(site);
        CHECK((AddedNs(Place::Drains) != drains_before) == (PlaceOf(site) == Place::Drains));
        CHECK((AddedNs(Place::Lists) != lists_before) == (PlaceOf(site) == Place::Lists));
    }
    CHECK(PlaceOf(DrainSite::Acquire) == Place::Drains);
    CHECK(PlaceOf(DrainSite::ListWriters) == Place::Lists);
    CHECK(PlaceOf(DrainSite::RingFull) == Place::Count);
}

TEST_CASE("Delay probe: the cycle can flip every place, none of them by default", "[video_core]") {
    for (const char* const name : SwitchNames) {
        CHECK(std::ranges::count_if(Vulkan::ab_switches, [name](const auto& entry) {
                  return std::string_view{entry.name} == name;
              }) == 1);
    }
    CHECK(std::string_view{Vulkan::default_ab_plan}.find("DELAY_") == std::string_view::npos);
}

TEST_CASE("GPU delay: the next fill's size", "[video_core]") {
    using Vulkan::GpuDelay;
    constexpr VkDeviceSize mib = VkDeviceSize{1} << 20;
    CHECK(GpuDelay::NextBytes(4 * mib, 50'000.0, 50'000.0) == 4 * mib);
    CHECK(GpuDelay::NextBytes(4 * mib, 25'000.0, 50'000.0) == 8 * mib);
    CHECK(GpuDelay::NextBytes(4 * mib, 1.0, 50'000.0) == 16 * mib);
    CHECK(GpuDelay::NextBytes(4 * mib, 0.0, 50'000.0) == 16 * mib);
    CHECK(GpuDelay::NextBytes(4 * mib, 1e9, 50'000.0) == mib);
    CHECK(GpuDelay::NextBytes(GpuDelay::BufferBytes, 1.0, 50'000.0) == GpuDelay::BufferBytes);
    CHECK(GpuDelay::NextBytes(GpuDelay::MinBytes, 1e9, 50'000.0) == GpuDelay::MinBytes);
    CHECK(GpuDelay::NextBytes(4 * mib + 4, 70'000.0, 50'000.0) % 4 == 0);
}

TEST_CASE("GPU delay: fills take about the time asked for", "[video_core]") {
    VideoCore::Tests::VulkanTestDevice test;
    const Vulkan::Device& device = *test.device;
    Vulkan::MemoryAllocator allocator{device};
    Vulkan::GpuDelay delay{device, allocator};
    const auto& logical = device.GetLogical();
    const auto pool = logical.CreateCommandPool({
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .pNext = nullptr,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = device.GetGraphicsFamily(),
    });
    const auto handles = pool.Allocate(1, VK_COMMAND_BUFFER_LEVEL_PRIMARY);
    const auto submit = [&](u64 tick, u64 passed) {
        const Vulkan::vk::CommandBuffer cmdbuf{handles[0], device.GetDispatchLoader()};
        cmdbuf.Begin({
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .pNext = nullptr,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
            .pInheritanceInfo = nullptr,
        });
        delay.Record(cmdbuf, tick, passed);
        cmdbuf.End();
        REQUIRE(device.GetGraphicsQueue().Submit(VkSubmitInfo{
                    .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                    .pNext = nullptr,
                    .waitSemaphoreCount = 0,
                    .pWaitSemaphores = nullptr,
                    .pWaitDstStageMask = nullptr,
                    .commandBufferCount = 1,
                    .pCommandBuffers = cmdbuf.address(),
                    .signalSemaphoreCount = 0,
                    .pSignalSemaphores = nullptr,
                }) == VK_SUCCESS);
        logical.WaitIdle();
    };

    const u64 before = AddedNs(Place::Gpu);
    submit(1, 0);
    CHECK(delay.LastTick() == 0); // Off: it records nothing.
    const On<Place::Gpu> on;
    submit(2, 1);
    CHECK(delay.LastTick() == 2);
    submit(3, 1);
    CHECK(AddedNs(Place::Gpu) == before); // Tick 2 is not known to have passed.
    // More than it has slots, so that they are used again.
    u64 tick = 4;
    for (; tick < 700; ++tick) {
        submit(tick, tick - 1);
    }
    const u64 settled = AddedNs(Place::Gpu);
    CHECK(settled > before);
    for (; tick < 900; ++tick) {
        submit(tick, tick - 1);
    }
    // Wide: a software driver on a shared machine.
    const double mean = static_cast<double>(AddedNs(Place::Gpu) - settled) / 200.0;
    const double asked = DelayNs[static_cast<size_t>(Place::Gpu)];
    INFO("mean ns " << mean);
    CHECK(mean > asked / 5.0);
    CHECK(mean < asked * 10.0);
}
