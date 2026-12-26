// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/vk_state_tracker.h"

#include "tests/video_core/vulkan_test_device.h"
#include "video_core/renderer_vulkan/blit_image.h"
#include "video_core/renderer_vulkan/vk_descriptor_pool.h"
#include "video_core/renderer_vulkan/vk_render_pass_cache.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/renderer_vulkan/vk_staging_buffer_pool.h"
#include "video_core/renderer_vulkan/vk_texture_cache.h"
#include "video_core/renderer_vulkan/vk_update_descriptor.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

namespace {
using VideoCore::Surface::PixelFormat;

struct Harness {
    Harness()
        : allocator(*test.device), scheduler(*test.device, tracker),
          staging(*test.device, allocator, scheduler, nullptr, 8),
          descriptors(*test.device, scheduler),
          blit(*test.device, scheduler, tracker, descriptors), render_passes(*test.device),
          queue(*test.device, Vulkan::UpdateDescriptorQueue::COMPUTE_FRAME_PAYLOAD_SIZE),
          runtime(*test.device, scheduler, allocator, staging, blit, render_passes, descriptors,
                  queue) {}

    /// A command that notes `step` when the worker records it.
    auto Step(int step) {
        return [this, step](Vulkan::vk::CommandBuffer) { steps.push_back(step); };
    }

    /// What emulated mesh draw `step` does: its dispatch before the open pass if it may.
    bool MeshDraw(const Vulkan::Framebuffer& framebuffer, int step) {
        scheduler.KeepHoistSlots(true);
        const bool hoisted = scheduler.CanHoist(&framebuffer);
        if (hoisted) {
            scheduler.Hoist(Step(-step));
        } else {
            scheduler.RequestOutsideRenderPassOperationContext();
            scheduler.Record(Step(-step));
            scheduler.OpenHoistSlot();
        }
        scheduler.RequestRenderpass(&framebuffer);
        scheduler.Record(Step(step));
        return hoisted;
    }

    /// The same with EDEN_NX2_MESH_BATCH: one that can't be hoisted opens a slot and is its first.
    bool BatchedMeshDraw(const Vulkan::Framebuffer& framebuffer, int step) {
        scheduler.KeepHoistSlots(true);
        const bool hoisted = scheduler.CanHoist(&framebuffer);
        if (!hoisted) {
            scheduler.RequestOutsideRenderPassOperationContext();
            scheduler.OpenHoistSlot();
        }
        scheduler.Hoist(Step(-step), Vulkan::Scheduler::HoistBarriers::Shared);
        scheduler.RequestRenderpass(&framebuffer);
        scheduler.Record(Step(step));
        return hoisted;
    }

    void Draw(const Vulkan::Framebuffer& framebuffer, int step) {
        scheduler.RequestRenderpass(&framebuffer);
        scheduler.Record(Step(step));
    }

    VideoCore::Tests::VulkanTestDevice test;
    Vulkan::MemoryAllocator allocator;
    Vulkan::StateTracker tracker;
    std::vector<int> steps; ///< Outlives the scheduler's worker, which adds to it
    Vulkan::Scheduler scheduler;
    Vulkan::StagingBufferPool staging;
    Vulkan::DescriptorPool descriptors;
    Vulkan::BlitImageHelper blit;
    Vulkan::RenderPassCache render_passes;
    Vulkan::UpdateDescriptorQueue queue;
    Vulkan::TextureCacheRuntime runtime;
};

struct Target {
    explicit Target(Harness& h, GPUVAddr gpu_addr)
        : image(h.runtime, Info(), gpu_addr, 0),
          view(h.runtime,
               VideoCommon::ImageViewInfo(VideoCommon::ImageViewType::e2D,
                                          PixelFormat::A8B8G8R8_UNORM, {{0, 0}, {1, 1}}),
               VideoCommon::ImageId{}, image),
          views{&view}, framebuffer(h.runtime, views, nullptr, Key()) {
        h.runtime.TransitionImageLayout(image);
    }

    static VideoCommon::ImageInfo Info() {
        VideoCommon::ImageInfo info;
        info.format = PixelFormat::A8B8G8R8_UNORM;
        info.type = VideoCommon::ImageType::e2D;
        info.size = {4, 4, 1};
        info.resources = {1, 1};
        return info;
    }
    static VideoCommon::RenderTargets Key() {
        VideoCommon::RenderTargets key{};
        key.size = {4, 4};
        return key;
    }

    Vulkan::Image image;
    Vulkan::ImageView view;
    std::array<Vulkan::ImageView*, VideoCommon::NUM_RT> views;
    Vulkan::Framebuffer framebuffer;
};
} // namespace

TEST_CASE("Mesh dispatches run before the pass they continue, whichever draw began it",
          "[video_core][vulkan]") {
    Harness h;
    Target a(h, 0x100000);
    // The first emulated mesh draw asks for slots; the pass it finds open has none.
    h.Draw(a.framebuffer, 1);
    CHECK_FALSE(h.MeshDraw(a.framebuffer, 2));
    CHECK(h.MeshDraw(a.framebuffer, 3));
    // Another pass, begun by an ordinary draw.
    h.scheduler.RequestOutsideRenderPassOperationContext();
    h.scheduler.Record(h.Step(100));
    h.Draw(a.framebuffer, 4);
    CHECK(h.MeshDraw(a.framebuffer, 5));
    h.Draw(a.framebuffer, 6);
    CHECK(h.MeshDraw(a.framebuffer, 7));
    h.scheduler.Finish();
    // In their order, before their pass and after all that was recorded before it.
    CHECK(h.steps == std::vector{1, -2, -3, 2, 3, 100, -5, -7, 4, 5, 6, 7});
}

TEST_CASE("Mesh dispatches that share barriers run in the same places", "[video_core][vulkan]") {
    Harness h;
    Target a(h, 0x100000);
    Target b(h, 0x200000);
    h.Draw(a.framebuffer, 1);
    CHECK_FALSE(h.BatchedMeshDraw(a.framebuffer, 2));
    CHECK(h.BatchedMeshDraw(a.framebuffer, 3));
    // One with barriers of its own among them: the switch was flipped.
    CHECK(h.MeshDraw(a.framebuffer, 4));
    CHECK(h.BatchedMeshDraw(a.framebuffer, 5));
    CHECK_FALSE(h.BatchedMeshDraw(b.framebuffer, 6));
    SECTION("the worker has the slot's commands") {
        h.scheduler.DispatchWork();
        CHECK_FALSE(h.BatchedMeshDraw(b.framebuffer, 7));
        h.scheduler.Finish();
        CHECK(h.steps == std::vector{1, -2, -3, -4, -5, 2, 3, 4, 5, -6, 6, -7, 7});
    }
    SECTION("the pass goes on") {
        CHECK(h.BatchedMeshDraw(b.framebuffer, 7));
        h.scheduler.Finish();
        CHECK(h.steps == std::vector{1, -2, -3, -4, -5, 2, 3, 4, 5, -6, -7, 6, 7});
    }
}

TEST_CASE("Mesh dispatches stay in place where the open pass may feed them",
          "[video_core][vulkan]") {
    Harness h;
    Target a(h, 0x100000);
    Target b(h, 0x200000);
    h.MeshDraw(a.framebuffer, 1);
    REQUIRE(h.scheduler.HasHoistSlot());
    SECTION("a draw of the pass writes buffers or images") {
        h.scheduler.NoteRenderPassStores();
        CHECK_FALSE(h.MeshDraw(a.framebuffer, 2));
    }
    SECTION("the draw begins a pass of its own") {
        CHECK_FALSE(h.MeshDraw(b.framebuffer, 2));
    }
    SECTION("the worker has the slot's commands") {
        h.scheduler.DispatchWork();
        CHECK_FALSE(h.MeshDraw(a.framebuffer, 2));
    }
    SECTION("the submission ended") {
        h.scheduler.Flush();
        CHECK_FALSE(h.MeshDraw(a.framebuffer, 2));
    }
    h.scheduler.Finish();
    CHECK(h.steps == std::vector{-1, 1, -2, 2});
}

TEST_CASE("Without emulated mesh draws passes begin without a slot", "[video_core][vulkan]") {
    Harness h;
    Target a(h, 0x100000);
    h.Draw(a.framebuffer, 1);
    CHECK_FALSE(h.scheduler.HasHoistSlot());
    h.MeshDraw(a.framebuffer, 2);
    h.scheduler.KeepHoistSlots(false);
    h.scheduler.RequestOutsideRenderPassOperationContext();
    h.Draw(a.framebuffer, 3);
    CHECK_FALSE(h.scheduler.HasHoistSlot());
    h.scheduler.Finish();
    CHECK(h.steps == std::vector{1, -2, 2, 3});
}
