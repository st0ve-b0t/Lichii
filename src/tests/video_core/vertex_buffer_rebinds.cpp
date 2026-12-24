// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <atomic>

#include <catch2/catch_test_macros.hpp>

// Before the Vulkan headers, for Xlib's macros.
#include "video_core/engines/maxwell_3d.h"

#include "common/common_types.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "tests/video_core/vulkan_test_device.h"
#include "video_core/renderer_vulkan/vk_buffer_arena.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"

namespace {
std::atomic<u32> binds{};
std::atomic<VkDeviceSize> last_stride{};

VKAPI_ATTR void VKAPI_CALL CountBinds(VkCommandBuffer, u32, u32, const VkBuffer*,
                                      const VkDeviceSize*, const VkDeviceSize*,
                                      const VkDeviceSize* strides) {
    ++binds;
    last_stride = strides != nullptr ? strides[0] : 0;
}
} // Anonymous namespace

// The compute fallback for mesh shaders draws with a pipeline whose vertex strides are static,
// which discards the strides vkCmdBindVertexBuffers2 set. Without dynamic vertex input nothing
// else sets them, so the same vertex buffers have to be bound again after such a draw.
TEST_CASE("Vertex buffers are bound again once a mesh fallback pipeline discarded their strides",
          "[video_core][buffer_arena]") {
    const bool dynamic_input = Settings::values.vertex_input_dynamic_state.GetValue();
    SCOPE_EXIT {
        Settings::values.vertex_input_dynamic_state.SetValue(dynamic_input);
    };
    Settings::values.vertex_input_dynamic_state.SetValue(false);
    VideoCore::Tests::VulkanTestDevice test;
    REQUIRE_FALSE(test.device->IsExtVertexInputDynamicStateSupported());
    // Counts the binds instead of passing them to the driver, so the buffer needs no memory.
    auto& dispatch = const_cast<Vulkan::vk::DeviceDispatch&>(test.device->GetDispatchLoader());
    dispatch.vkCmdBindVertexBuffers2EXT = CountBinds;
    binds = 0;

    Vulkan::StateTracker tracker;
    Tegra::Engines::Maxwell3D::DirtyState::Flags flags{};
    tracker.SwapFlags(&flags);
    Vulkan::Scheduler scheduler(*test.device, tracker);
    Vulkan::BufferArena arena(*test.device, scheduler);

    int storage{};
    const auto buffer = reinterpret_cast<VkBuffer>(&storage);
    constexpr std::array<u64, 1> offsets{0}, sizes{256}, strides{32};
    const auto bind_run = [&] {
        arena.BindVertices(0, std::span{&buffer, 1}, offsets, sizes, strides, true);
    };
    const auto bind_one = [&] { arena.BindVertex(1, buffer, 0, 256, 32, true); };
    const auto recorded = [&] {
        Vulkan::BufferArena::PlayPending();
        scheduler.WaitWorker();
        return binds.exchange(0);
    };

    bind_run();
    bind_one();
    REQUIRE(recorded() == 2);
    // Nothing discarded them: the same binds are skipped.
    bind_run();
    bind_one();
    REQUIRE(recorded() == 0);

    // What RasterizerVulkan::UpdateDynamicStates does for a mesh fallback draw.
    tracker.InvalidateInputState();
    last_stride = 0;
    bind_run();
    bind_one();
    CHECK(recorded() == 2);
    CHECK(last_stride == 32);
    bind_run();
    bind_one();
    CHECK(recorded() == 0);

    // A draw GPURender plays names the buffers it needs; those not bound since come back too.
    tracker.InvalidateInputState();
    arena.PlayCollected({}, 1, 0b11);
    CHECK(recorded() == 1);
}
