// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/vk_state_tracker.h"

#include "common/scope_exit.h"
#include "tests/common/temp_dir.h"
#include "tests/video_core/vulkan_test_device.h"
#include "video_core/nx2_debug_control.h"
#include "video_core/renderer_vulkan/vk_frame_dump.h"
#include "video_core/renderer_vulkan/vk_scheduler.h"
#include "video_core/vulkan_common/vulkan_memory_allocator.h"

namespace {
using Vulkan::FrameDumpSchedule;
using Step = FrameDumpSchedule::Step;
using namespace std::chrono_literals;
} // Anonymous namespace

TEST_CASE("Frame dump first pass accepts only a decimal pass number", "[frame_dump_schedule]") {
    CHECK(Vulkan::ParseFrameDumpFirstPass("0") == 0U);
    CHECK(Vulkan::ParseFrameDumpFirstPass("220") == 220U);
    CHECK_FALSE(Vulkan::ParseFrameDumpFirstPass(""));
    CHECK_FALSE(Vulkan::ParseFrameDumpFirstPass("-1"));
    CHECK_FALSE(Vulkan::ParseFrameDumpFirstPass("220f"));
    CHECK_FALSE(Vulkan::ParseFrameDumpFirstPass("4294967296"));
}

TEST_CASE("Frame dump schedule is idle until configured or armed", "[frame_dump_schedule]") {
    FrameDumpSchedule schedule;
    REQUIRE(schedule.Tick(100.0) == Step::None);
    REQUIRE_FALSE(schedule.Capturing());
    REQUIRE_FALSE(Vulkan::RecordingSampledTextures());
}

TEST_CASE("Frame dump schedule records sampled textures for an armed sampled capture",
          "[frame_dump_schedule]") {
    FrameDumpSchedule schedule;
    REQUIRE(schedule.Arm(true, false, 7));
    REQUIRE_FALSE(Vulkan::RecordingSampledTextures());
    // The pipelines read the flag while the captured frame is drawn, between Start and Finish.
    REQUIRE(schedule.Tick(0.0) == Step::Start);
    REQUIRE(schedule.Capturing());
    REQUIRE(schedule.Sampled());
    REQUIRE_FALSE(schedule.Buffers());
    REQUIRE(schedule.CaptureId() == 7);
    REQUIRE(Vulkan::RecordingSampledTextures());
    REQUIRE_FALSE(schedule.Arm(false, false, 8));
    REQUIRE(schedule.Tick(0.0) == Step::Finish);
    REQUIRE_FALSE(schedule.Capturing());
    REQUIRE_FALSE(Vulkan::RecordingSampledTextures());
    REQUIRE(schedule.Tick(0.0) == Step::None);

    // The next request decides again: this one does not read sampled textures back.
    REQUIRE(schedule.Arm(false, false, 8));
    REQUIRE(schedule.Tick(0.0) == Step::Start);
    REQUIRE(schedule.CaptureId() == 8);
    REQUIRE_FALSE(Vulkan::RecordingSampledTextures());
    REQUIRE(schedule.Tick(0.0) == Step::Finish);

    REQUIRE(schedule.Arm(true, false, 9));
    REQUIRE(schedule.Tick(0.0) == Step::Start);
    REQUIRE(Vulkan::RecordingSampledTextures());
    schedule.Abort();
    REQUIRE_FALSE(schedule.Capturing());
    REQUIRE_FALSE(Vulkan::RecordingSampledTextures());
    REQUIRE(schedule.Tick(0.0) == Step::None);
}

TEST_CASE("Frame dump schedule goes on past a present that follows only a few draws",
          "[frame_dump_schedule]") {
    FrameDumpSchedule schedule;
    REQUIRE(schedule.Arm(true, false, 1));
    REQUIRE(schedule.Tick(0.0) == Step::Start);
    REQUIRE(schedule.Tick(0.0, 1) == Step::Extend);
    REQUIRE(schedule.Capturing());
    REQUIRE(Vulkan::RecordingSampledTextures());
    REQUIRE_FALSE(schedule.Arm(false, false, 2));
    REQUIRE(schedule.Tick(0.0, 1200) == Step::Finish);
    REQUIRE_FALSE(schedule.Capturing());

    // A game that draws little still gets its capture, and each capture counts its own presents.
    for (u64 id = 3; id < 5; ++id) {
        REQUIRE(schedule.Arm(false, false, id));
        REQUIRE(schedule.Tick(0.0) == Step::Start);
        for (u32 tick = 1; tick < FrameDumpSchedule::MaxCaptureTicks; ++tick) {
            REQUIRE(schedule.Tick(0.0, tick) == Step::Extend);
            // A present that repeats the last frame does not count.
            REQUIRE(schedule.Tick(0.0, tick) == Step::Extend);
        }
        REQUIRE(schedule.Tick(0.0, FrameDumpSchedule::MaxCaptureTicks) == Step::Finish);
    }
}

TEST_CASE("Frame dump schedule ends a capture that was given up", "[frame_dump_schedule]") {
    FrameDumpSchedule schedule;
    REQUIRE(schedule.Arm(true, false, 1));
    REQUIRE(schedule.Tick(0.0) == Step::Start);
    REQUIRE(schedule.Tick(0.0, 1) == Step::Extend);
    schedule.EndAtNextTick();
    REQUIRE(schedule.Tick(0.0, 1) == Step::Finish);
    REQUIRE(schedule.Arm(true, false, 2));
}

TEST_CASE("Frame dump patience runs out without new work or after its total limit",
          "[frame_dump_schedule]") {
    using Vulkan::FrameDumpPatience;
    const FrameDumpPatience::Clock::time_point start{};
    FrameDumpPatience idle{start, 1};
    CHECK_FALSE(idle.RanOut(start + FrameDumpPatience::IdleLimit - 1ms, 1));
    CHECK_FALSE(idle.RanOut(start + FrameDumpPatience::IdleLimit, 2));
    CHECK_FALSE(idle.RanOut(start + 2 * FrameDumpPatience::IdleLimit - 1ms, 2));
    CHECK(idle.RanOut(start + 2 * FrameDumpPatience::IdleLimit, 2));

    FrameDumpPatience busy{start, 0};
    u32 work = 0;
    for (auto now = start; now < start + FrameDumpPatience::TotalLimit; now += 1s) {
        REQUIRE_FALSE(busy.RanOut(now, ++work));
    }
    CHECK(busy.RanOut(start + FrameDumpPatience::TotalLimit, ++work));
}

TEST_CASE("A capture keeps its frame when the game stops presenting", "[frame_dump_schedule]") {
    VideoCore::Tests::VulkanTestDevice test;
    Vulkan::MemoryAllocator allocator(*test.device);
    Vulkan::StateTracker tracker;
    Vulkan::Scheduler scheduler(*test.device, tracker);
    const Tests::TempDir temp{"frame-dump"};
    const auto summary = [&](const std::filesystem::path& directory) {
        std::ifstream manifest{directory / "manifest.jsonl"};
        std::string found;
        size_t count = 0;
        for (std::string line; std::getline(manifest, line);) {
            if (line.find(R"("kind":"summary")") != std::string::npos) {
                found = line;
                ++count;
            }
        }
        CHECK(count == 1);
        return found;
    };

    VideoCore::Nx2Debug::BeginSession();
    SCOPE_EXIT {
        VideoCore::Nx2Debug::EndSession();
    };
    Vulkan::FrameDump dump{*test.device, allocator, scheduler};
    dump.Arm({.id = 1, .directory = temp / "frozen", .sampled = true});
    dump.TickFrame();
    REQUIRE(dump.Capturing());
    dump.NoteDraw({});
    dump.TickFrame();
    REQUIRE(dump.Capturing());
    const auto frozen = VideoCore::Nx2Debug::WaitCapture(1, 30s);
    REQUIRE(frozen);
    CHECK(frozen->error.empty());
    CHECK(summary(temp / "frozen").find(R"("draws":1,)") != std::string::npos);

    // The same when the game goes on presenting without drawing.
    dump.TickFrame();
    REQUIRE_FALSE(dump.Capturing());
    dump.Arm({.id = 3, .directory = temp / "still", .sampled = true});
    dump.TickFrame();
    dump.NoteDraw({});
    std::optional<VideoCore::Nx2Debug::CaptureResult> still;
    for (const auto begin = std::chrono::steady_clock::now();
         !still && std::chrono::steady_clock::now() - begin < 30s;) {
        dump.TickFrame();
        still = VideoCore::Nx2Debug::WaitCapture(3, 16ms);
    }
    REQUIRE(still);
    CHECK(still->error.empty());
    CHECK(summary(temp / "still").find(R"("draws":1,)") != std::string::npos);

    // Draws after that are dropped, and the next present lets another capture start.
    dump.NoteDraw({});
    dump.TickFrame();
    REQUIRE_FALSE(dump.Capturing());
    dump.Arm({.id = 2, .directory = temp / "whole", .sampled = true});
    dump.TickFrame();
    dump.NoteDraw({});
    dump.TickFrame();
    for (u32 draw = 0; draw < FrameDumpSchedule::MinCaptureWork; ++draw) {
        dump.NoteDraw({});
    }
    dump.TickFrame();
    REQUIRE_FALSE(dump.Capturing());
    const auto whole = VideoCore::Nx2Debug::WaitCapture(2, 30s);
    REQUIRE(whole);
    CHECK(whole->error.empty());
    {
        Vulkan::FrameDump closing{*test.device, allocator, scheduler};
        closing.Arm({.id = 4, .directory = temp / "closing", .sampled = true});
        closing.TickFrame();
        closing.NoteDraw({});
        closing.TickFrame();
    }
    CHECK_FALSE(Vulkan::RecordingSampledTextures());
    CHECK(summary(temp / "closing").find(R"("draws":1,)") != std::string::npos);
    CHECK(summary(temp / "whole").find(R"("draws":17,)") != std::string::npos);
    CHECK(summary(temp / "frozen").find(R"("draws":1,)") != std::string::npos);
}

TEST_CASE("A capture that waits for more draws keeps its frame when the game closes",
          "[frame_dump_schedule]") {
    VideoCore::Tests::VulkanTestDevice test;
    Vulkan::MemoryAllocator allocator(*test.device);
    Vulkan::StateTracker tracker;
    Vulkan::Scheduler scheduler(*test.device, tracker);
    const Tests::TempDir temp{"frame-dump-closing"};
    {
        Vulkan::FrameDump dump{*test.device, allocator, scheduler};
        dump.Arm({.id = 1, .directory = temp / "closing", .sampled = true});
        dump.TickFrame();
        dump.NoteDraw({});
        dump.TickFrame();
        REQUIRE(dump.Capturing());
        // Time for the writer to take the summary and wait for more. The summary has to be there
        // however far the writer got.
        std::this_thread::sleep_for(50ms);
    }
    std::ifstream manifest{temp / "closing" / "manifest.jsonl"};
    size_t summaries = 0;
    for (std::string line; std::getline(manifest, line);) {
        summaries += line.find(R"("kind":"summary","images":0,"passes":0,"draws":1,)") !=
                     std::string::npos;
    }
    CHECK(summaries == 1);
}

TEST_CASE("Frame dump schedule records buffers independently of sampled textures",
          "[frame_dump_schedule]") {
    FrameDumpSchedule schedule;
    REQUIRE(schedule.Arm(false, true, 3));
    REQUIRE(schedule.Tick(0.0) == Step::Start);
    REQUIRE(schedule.Buffers());
    REQUIRE_FALSE(schedule.Sampled());
    // Buffers come from the buffer cache's bindings, not from the pipelines' sampled list.
    REQUIRE_FALSE(Vulkan::RecordingSampledTextures());
    REQUIRE(schedule.Tick(0.0) == Step::Finish);
    REQUIRE(schedule.Arm(true, true, 4));
    REQUIRE(schedule.Tick(0.0) == Step::Start);
    REQUIRE(schedule.Buffers());
    REQUIRE(Vulkan::RecordingSampledTextures());
    REQUIRE(schedule.Tick(0.0) == Step::Finish);
}

TEST_CASE("Frame dump schedule follows EDEN_NX2_FRAME_DUMP_AT", "[frame_dump_schedule]") {
    FrameDumpSchedule by_frame;
    by_frame.Configure("3f", {}, true);
    REQUIRE(by_frame.Tick(1000.0) == Step::None);
    REQUIRE(by_frame.Tick(1000.0) == Step::None);
    REQUIRE(by_frame.Tick(1000.0) == Step::Start);
    REQUIRE(by_frame.Frame() == 3);
    REQUIRE(by_frame.Sampled());
    REQUIRE(by_frame.Buffers());
    REQUIRE(Vulkan::RecordingSampledTextures());
    REQUIRE(by_frame.Tick(1000.0) == Step::Finish);
    REQUIRE(by_frame.Tick(1000.0) == Step::None);

    FrameDumpSchedule by_seconds;
    by_seconds.Configure("0.5", {}, false);
    REQUIRE(by_seconds.Tick(0.4) == Step::None);
    REQUIRE(by_seconds.Tick(0.6) == Step::Start);
    REQUIRE_FALSE(Vulkan::RecordingSampledTextures());
    REQUIRE(by_seconds.Tick(0.7) == Step::Finish);

    const Tests::TempDir directory{"lichii-frame-dump-schedule"};
    const auto trigger = directory / "capture.now";
    FrameDumpSchedule by_file;
    by_file.Configure("file", trigger, false);
    for (int frame = 1; frame <= 60; ++frame) {
        REQUIRE(by_file.Tick(1000.0) == Step::None);
    }
    std::ofstream{trigger}.put('\n');
    for (int frame = 61; frame < 90; ++frame) {
        REQUIRE(by_file.Tick(1000.0) == Step::None);
    }
    REQUIRE(by_file.Tick(1000.0) == Step::Start);
    REQUIRE(by_file.Frame() == 90);
}
