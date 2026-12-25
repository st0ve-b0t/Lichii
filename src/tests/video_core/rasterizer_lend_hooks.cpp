// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstdlib>
#include <cstring>
#include <memory>

#include <catch2/catch_test_macros.hpp>

#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/device_memory.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/graphics_context.h"
#include "tests/core/system_test_context.h"
#include "video_core/gpu.h"
#include "video_core/gpu_split.h"
#include "video_core/host1x/gpu_device_memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/nx2_fast_draw.h"

// Last: Vulkan's headers bring X11's macros, which break enumerators in the headers above
#include "tests/video_core/vulkan_test_device.h"
#include "video_core/renderer_vulkan/vk_rasterizer.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

namespace {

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

/// Makes a rasterizer and destroys it, then overwrites its memory, so that a use of it crashes.
/// The caller keeps that memory: freed, it could hold anything by then.
void MakeAndDestroyRasterizer(Core::System& system, VideoCore::Tests::VulkanTestDevice& vulkan,
                              Vulkan::MemoryAllocator& allocator, Vulkan::StateTracker& tracker,
                              Vulkan::Scheduler& scheduler, Vulkan::RasterizerVulkan* rasterizer) {
    // A pipeline cache tells the whole process about its device's dynamic state.
    namespace FastDraw = VideoCommon::Nx2FastDraw;
    const bool vertex_input = FastDraw::g_dynamic_vertex_input;
    const bool vertex_streams = FastDraw::g_dynamic_vertex_streams;
    const u8 state_mask = FastDraw::g_dynamic_state_mask;
    SCOPE_EXIT {
        FastDraw::g_dynamic_vertex_input = vertex_input;
        FastDraw::g_dynamic_vertex_streams = vertex_streams;
        FastDraw::g_dynamic_state_mask = state_mask;
    };
    const auto physical = std::make_unique<Core::DeviceMemory>();
    const auto device_memory = std::make_unique<Tegra::MaxwellDeviceMemoryManager>(*physical);
    const auto gpu = std::make_unique<Tegra::GPU>(system, false, false);
    HeadlessWindow window;
    std::construct_at(rasterizer, window, *gpu, *device_memory, *vulkan.device, allocator, tracker,
                      scheduler);
    std::destroy_at(rasterizer);
    std::memset(static_cast<void*>(rasterizer), 0xff, sizeof(*rasterizer));
}

/// The switch in the environment that keeps the back from lending with its hooks, or null. Read as
/// GpuSplit::MaybeStart reads it.
const char* SwitchedOff() {
    const char* const split = std::getenv("EDEN_NX2_SPLIT");
    if (split != nullptr && split[0] != '1' && split[0] != '2') {
        return "EDEN_NX2_SPLIT";
    }
    for (const char* const name : {"EDEN_NX2_RENDER_OWNS", "EDEN_NX2_RENDER_UNLEND"}) {
        if (!VideoCommon::GpuSplit::RenderSwitch(name)) {
            return name;
        }
    }
    return nullptr;
}

} // namespace

TEST_CASE("A destroyed rasterizer takes no part in lent calls",
          "[video_core][gpu_split][render_follower][rasterizer]") {
    using VideoCommon::GpuSplit;
    if (const char* const name = SwitchedOff()) {
        SKIP(name << " in the environment turns off what this tests");
    }
    VideoCore::Tests::VulkanTestDevice vulkan;
    auto& render_thread = Settings::values.render_thread;
    const bool previous_render_thread = render_thread.GetValue();
    render_thread.SetValue(true);
    SCOPE_EXIT {
        render_thread.SetValue(previous_render_thread);
    };
    ScopedSystemTestContext context;
    Core::System system;
    system.Initialize();
    Vulkan::MemoryAllocator allocator{*vulkan.device};
    Vulkan::StateTracker tracker;
    Vulkan::Scheduler scheduler{*vulkan.device, tracker};
    if (!scheduler.RenderRecordersEnabled()) {
        SKIP("The device or the environment has no render thread");
    }
    std::allocator<Vulkan::RasterizerVulkan> storage;
    Vulkan::RasterizerVulkan* const rasterizer = storage.allocate(1);
    SCOPE_EXIT {
        storage.deallocate(rasterizer, 1);
    };
    MakeAndDestroyRasterizer(system, vulkan, allocator, tracker, scheduler, rasterizer);

    auto& split = GpuSplit::Get();
    REQUIRE_FALSE(split.Active());
    const bool ampere = Tegra::g_nx2_ampere.exchange(true);
    const auto backend = Settings::values.renderer_backend.GetValue();
    Settings::values.renderer_backend.SetValue(Settings::RendererBackend::Vulkan);
    SCOPE_EXIT {
        split.Stop();
        split.ConfigureRenderFollower(false, false, false);
        Settings::values.renderer_backend.SetValue(backend);
        Tegra::g_nx2_ampere.store(ampere);
    };
    split.ConfigureRenderFollower(true, true, true);
    split.MaybeStart(system);
    REQUIRE(split.Active());

    // The hooks run around a lent call only while GPURender owns the renderer's state and direct
    // draws go to it unlent, as it is here by default.
    bool lends = false;
    bool ran = false;
    split.Run([&] {
        lends = GpuSplit::Unlends();
        split.LendRender([&] { ran = true; });
    });
    REQUIRE(lends);
    CHECK(ran);
}
