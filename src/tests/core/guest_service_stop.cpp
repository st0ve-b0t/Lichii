// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/fs/path_util.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/cpu_manager.h"
#include "core/device_memory.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/graphics_context.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/svc.h"
#include "core/hle/service/am/applet_manager.h"
#include "core/hle/service/server_manager.h"
#include "tests/common/host_memory_test_access.h"
#include "tests/core/system_test_context.h"
#include "video_core/gpu.h"

namespace {

class HeadlessWindow final : public Core::Frontend::EmuWindow {
public:
    HeadlessWindow() {
        UpdateCurrentFramebufferLayout(1280, 720);
    }
    std::unique_ptr<Core::Frontend::GraphicsContext> CreateSharedContext() const override {
        return std::make_unique<Core::Frontend::GraphicsContext>();
    }
    bool IsShown() const override {
        return true;
    }
};

/// An NRO that sleeps in a loop.
std::vector<u8> SleepingNro() {
    std::vector<u8> nro(0x3000);
    const auto put = [&nro](size_t offset, u32 value) {
        std::memcpy(nro.data() + offset, &value, sizeof(value));
    };
    put(0x00, 0x14000020); // b #0x80
    std::memcpy(nro.data() + 0x10, "NRO0", 4);
    put(0x18, 0x3000);
    for (u32 segment = 0; segment < 3; ++segment) {
        put(0x20 + segment * 8, segment * 0x1000);
        put(0x24 + segment * 8, 0x1000);
    }
    put(0x80, 0xD2807D00); // mov x0, #1000
    put(0x84, 0xD4000161); // svc #0xb (SleepThread)
    put(0x88, 0x17FFFFFE); // b #0x80
    return nro;
}

} // namespace

// A service cut short keeps its locks and callbacks, which the next game then runs into.
TEST_CASE("Stopping a game lets the services on the guest cores return", "[core][kernel]") {
    ScopedSystemTestContext environment;
    const auto path = environment.Directory() / "sleep.nro";
    const auto nro = SleepingNro();
    std::ofstream{path, std::ios::binary}.write(reinterpret_cast<const char*>(nro.data()),
                                                static_cast<std::streamsize>(nro.size()));
    Settings::values.use_multi_core.SetValue(true);
    Settings::values.renderer_backend.SetValue(Settings::RendererBackend::Null);
    Settings::values.sink_id.SetValue(Settings::AudioEngine::Null);

    Core::System system;
    REQUIRE(system.Initialize());
    HeadlessWindow window;
    Service::AM::FrontendAppletParameters params{
        .applet_id = Service::AM::AppletId::Application,
        .applet_type = Service::AM::AppletType::Application,
    };
    REQUIRE(system.Load(window, Common::FS::PathToUTF8String(path), params) ==
            Core::SystemResultStatus::Success);

    bool returned = false;
    system.Kernel().RunOnGuestCoreProcess("test", [&system, &returned] {
        Service::ServerManager::RunServer(std::make_unique<Service::ServerManager>(system));
        // As a service that waits for another one while it frees its objects.
        Kernel::Svc::SleepThread(system, 50'000'000);
        returned = true;
    });
    system.GPU().Start();
    system.GetCpuManager().OnGpuReady();
    system.Run();
    std::this_thread::sleep_for(std::chrono::milliseconds{200});
    system.ShutdownMainProcess();
    CHECK(returned);
}

TEST_CASE("A game the host has no memory to start is refused instead of never running",
          "[core][kernel][host_memory_commit]") {
    ScopedSystemTestContext environment;
    const auto path = environment.Directory() / "sleep.nro";
    const auto nro = SleepingNro();
    std::ofstream{path, std::ios::binary}.write(reinterpret_cast<const char*>(nro.data()),
                                                static_cast<std::streamsize>(nro.size()));
    Settings::values.renderer_backend.SetValue(Settings::RendererBackend::Null);
    Settings::values.sink_id.SetValue(Settings::AudioEngine::Null);

    Core::System system;
    REQUIRE(system.Initialize());
    HeadlessWindow window;
    Service::AM::FrontendAppletParameters params{
        .applet_id = Service::AM::AppletId::Application,
        .applet_type = Service::AM::AppletType::Application,
    };
    const auto stop = [&system] {
        system.GPU().Start();
        system.GetCpuManager().OnGpuReady();
        system.Run();
        system.ShutdownMainProcess();
    };
    auto& buffer = system.DeviceMemory().buffer;
    // Enough for the kernel and the program, as after a game that used up the rest.
    Common::HostMemoryTestAccess::SetCommitRoom(buffer, size_t{64} << 20);
    const auto refused = system.Load(window, Common::FS::PathToUTF8String(path), params);
    if (refused == Core::SystemResultStatus::Success) {
        stop();
    }
    REQUIRE(refused == Core::SystemResultStatus::ErrorMemoryAllocation);
    CHECK_FALSE(system.IsPoweredOn());

    Common::HostMemoryTestAccess::SetCommitRoom(
        buffer, Common::HostMemoryTestAccess::UnlimitedCommitRoom);
    REQUIRE(system.Load(window, Common::FS::PathToUTF8String(path), params) ==
            Core::SystemResultStatus::Success);
    stop();
}
