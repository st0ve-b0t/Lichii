// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "common/dkb_frame_trace.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"

#include "tests/video_core/vulkan_test_device.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"

TEST_CASE("The host GPU is timed only for a frame that was asked for", "[video_core][vulkan]") {
    using Mark = Vulkan::Scheduler::FrameMark;
    if (Common::DkbFrameTrace::Enabled()) {
        SKIP("The frame trace times every frame");
    }
    VideoCore::Tests::VulkanTestDevice test;
    Vulkan::StateTracker state_tracker;
    Vulkan::Scheduler scheduler(*test.device, state_tracker);

    CHECK(scheduler.NextFrameMark() == Mark::None);
    CHECK(scheduler.NextFrameMark() == Mark::None);

    scheduler.RequestGpuBusySample();
    CHECK(scheduler.NextFrameMark() == Mark::Start);
    CHECK(scheduler.NextFrameMark() == Mark::End);
    CHECK(scheduler.NextFrameMark() == Mark::None);
}
