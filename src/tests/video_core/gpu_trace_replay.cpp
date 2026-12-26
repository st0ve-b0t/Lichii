// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// A GPU trace replay's failure paths, on the null renderer (no device needed). Guest memory
// commits are refused once the System is up (ReplayOptions::on_system_up), as when Windows is out
// of commit: the kernel's own commits, made before, still succeed.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <future>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/settings.h"
#include "core/core.h"
#include "core/device_memory.h"
#include "core/hle/service/nvdrv/devices/nx2_stub_device.h"
#include "tests/common/host_memory_test_access.h"
#include "tests/common/temp_dir.h"
#include "tests/core/system_test_context.h"
#include "video_core/gpu_trace/replay.h"
#include "video_core/gpu_trace/trace_file.h"
#include "video_core/nx2.h"

namespace {
using namespace VideoCommon::GpuTrace;

/// What a replay changes globally, put back after the test.
class ReplaySettingsGuard {
public:
    ~ReplaySettingsGuard() {
        Settings::values.renderer_backend.SetValue(renderer);
        Settings::values.use_asynchronous_gpu_emulation.SetValue(async_gpu);
        Settings::values.resolution_setup.SetValue(resolution);
        Settings::SetCurrentProgramID(program_id);
        Settings::SetCurrentProgramIsSwitch2(switch2);
        Tegra::g_nx2_ampere = ampere;
        Service::Nvidia::Devices::g_nx2_driver = driver;
    }

private:
    const Settings::RendererBackend renderer = Settings::values.renderer_backend.GetValue();
    const bool async_gpu = Settings::values.use_asynchronous_gpu_emulation.GetValue();
    const Settings::ResolutionSetup resolution = Settings::values.resolution_setup.GetValue();
    const u64 program_id = Settings::GetCurrentProgramID();
    const bool switch2 = Settings::CurrentProgramIsSwitch2();
    const bool ampere = Tegra::g_nx2_ampere.load();
    const bool driver = Service::Nvidia::Devices::g_nx2_driver.load();
};

/// Starts a trace: its config record.
void WriteConfig(Writer& writer) {
    const std::string config =
        R"({"program_id":"0100000000010000","width":64,"height":64,"switch2":false})";
    writer.Write(RecordType::Config,
                 std::span<const u8>{reinterpret_cast<const u8*>(config.data()), config.size()});
}

/// Replays with guest memory commits refused once the System is up. A replay that hangs ends
/// the test process with a message instead of hanging the whole run.
bool ReplayRefusingCommits(const std::filesystem::path& trace, const std::filesystem::path& out,
                           std::string& error) {
    ReplayOptions options{.trace = trace, .out = out};
    options.null_renderer = true;
    options.on_system_up = [](Core::System& system) {
        Common::HostMemoryTestAccess::FailCommits(system.DeviceMemory().buffer, true);
    };
    auto system = std::make_shared<Core::System>();
    auto result = std::make_shared<std::promise<std::pair<bool, std::string>>>();
    auto done = result->get_future();
    std::thread replay{[system, options, result] {
        std::string replay_error;
        const bool ok = Replay(*system, options, replay_error);
        result->set_value({ok, replay_error});
    }};
    if (done.wait_for(std::chrono::seconds{60}) != std::future_status::ready) {
        std::fprintf(stderr, "the GPU trace replay of %s hangs\n", trace.string().c_str());
        std::_Exit(1);
    }
    replay.join();
    auto [ok, replay_error] = done.get();
    error = replay_error;
    return ok;
}

std::vector<u8> Page(u8 value) {
    return std::vector<u8>(0x1000, value);
}
} // Anonymous namespace

TEST_CASE("A replay whose snapshot memory is refused fails without waiting for an unstarted GPU",
          "[video_core][gpu_trace][replay]") {
    const ScopedSystemTestContext context;
    const ReplaySettingsGuard settings;
    const Tests::TempDir directory{"lichii-gpu-trace-replay"};
    const auto trace = directory / "trace.lxtrace";
    {
        Writer writer{trace};
        REQUIRE(writer.IsOpen());
        WriteConfig(writer);
        writer.WriteMemory(0x10000, Page(0x5a));
        writer.Write(RecordType::SnapshotEnd, std::span<const u8>{});
        REQUIRE(writer.Finish());
    }
    std::string error;
    // Before the fix, Shutdown waited for the GPU to be idle, and the GPU worker had not started:
    // the replay hung.
    CHECK_FALSE(ReplayRefusingCommits(trace, directory / "out", error));
    CHECK(error.find("could not be committed") != std::string::npos);
}

TEST_CASE("A replay fails its bring-up when a snapshot SMMU map is refused",
          "[video_core][gpu_trace][replay]") {
    const ScopedSystemTestContext context;
    const ReplaySettingsGuard settings;
    const Tests::TempDir directory{"lichii-gpu-trace-replay"};
    const auto trace = directory / "trace.lxtrace";
    {
        Writer writer{trace};
        REQUIRE(writer.IsOpen());
        WriteConfig(writer);
        writer.WritePod(RecordType::SmmuMap, SmmuMapRecord{0x100000, 0x10000, 0x1000});
        writer.Write(RecordType::SnapshotEnd, std::span<const u8>{});
        // A record the stream rejects with an error of its own: a replay that went on past the
        // dropped map fails here instead, so the commit error can only come from the bring-up.
        const u8 short_present = 0;
        writer.Write(RecordType::Present, std::span<const u8>{&short_present, 1});
        REQUIRE(writer.Finish());
    }
    std::string error;
    // Before the fix, the replay went on into the stream and stopped at the short present.
    CHECK_FALSE(ReplayRefusingCommits(trace, directory / "out", error));
    CHECK(error.find("could not be committed") != std::string::npos);
    CHECK(error.find("short present record") == std::string::npos);
    CHECK_FALSE(std::filesystem::exists(directory / "out" / "frames.json"));
}

TEST_CASE("A replay stops before capturing a present over memory it dropped",
          "[video_core][gpu_trace][replay]") {
    const ScopedSystemTestContext context;
    const ReplaySettingsGuard settings;
    const Tests::TempDir directory{"lichii-gpu-trace-replay"};
    const auto trace = directory / "trace.lxtrace";
    {
        Writer writer{trace};
        REQUIRE(writer.IsOpen());
        WriteConfig(writer);
        writer.Write(RecordType::SnapshotEnd, std::span<const u8>{});
        // A guest CPU write the replay can't commit, then a present that would capture a frame.
        writer.WriteMemory(0x10000, Page(0x5a));
        PresentLayer layer{};
        layer.width = 64;
        layer.height = 64;
        layer.stride = 64 * 4;
        std::vector<u8> present(sizeof(PresentRecord) + sizeof(PresentLayer));
        const PresentRecord header{.time_ns = 0, .layer_count = 1, .fence_count = 0};
        std::memcpy(present.data(), &header, sizeof(header));
        std::memcpy(present.data() + sizeof(header), &layer, sizeof(layer));
        writer.Write(RecordType::Present, present);
        REQUIRE(writer.Finish());
    }
    std::string error;
    // Before the fix, the present was composited and captured, and the drop was reported after.
    CHECK_FALSE(ReplayRefusingCommits(trace, directory / "out", error));
    CHECK(error.find("could not be committed") != std::string::npos);
    CHECK_FALSE(std::filesystem::exists(directory / "out" / "frame-0000.png"));
}
