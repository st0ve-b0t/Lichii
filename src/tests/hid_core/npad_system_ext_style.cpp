// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/fs/path_util.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/cpu_manager.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/graphics_context.h"
#include "core/hle/ipc.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/service/am/applet_manager.h"
#include "core/hle/service/hid/hid_server.h"
#include "core/hle/service/hid/hid_system_server.h"
#include "core/hle/service/server_manager.h"
#include "core/hle/service/sm/sm.h"
#include "hid_core/resource_manager.h"
#include "hid_core/resources/npad/npad.h"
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

struct ExtStyle {
    u32 magic;
    u32 result;
    u64 footer_type;
    u64 sub_style;
};

ExtStyle GetNpadSystemExtStyle(Core::System& system,
                               std::shared_ptr<Service::SessionRequestManager> manager,
                               Service::HID::IHidSystemServer& hid_sys,
                               Core::HID::NpadIdType npad_id) {
    auto& kernel = system.Kernel();
    std::array<u32_le, IPC::COMMAND_BUFFER_LENGTH> words{};
    IPC::CommandHeader header{};
    header.type.Assign(IPC::CommandType::Request);
    header.data_size.Assign(9);
    std::memcpy(words.data(), &header, sizeof(header));
    words[4] = 0x49434653; // SFCI
    words[6] = 307;
    words[8] = static_cast<u32>(npad_id);
    Service::HLERequestContext request{kernel, system.ApplicationMemory(), nullptr,
                                       Kernel::GetCurrentThreadPointer(kernel)};
    request.SetSessionRequestManager(std::move(manager));
    request.PopulateFromIncomingCommandBuffer(words.data());
    hid_sys.InvokeRequest(request);
    const u32* const reply = request.CommandBuffer();
    ExtStyle style{.magic = reply[4], .result = reply[6]};
    std::memcpy(&style.footer_type, reply + 8, sizeof(u64));
    std::memcpy(&style.sub_style, reply + 10, sizeof(u64));
    return style;
}

} // Anonymous namespace

TEST_CASE("hid:sys tells an applet which controller a player has", "[hid][npad]") {
    using Core::HID::NpadIdType;
    using Core::HID::NpadStyleIndex;
    using Core::HID::NpadStyleSet;

    ScopedSystemTestContext environment;
    const auto path = environment.Directory() / "sleep.nro";
    const auto nro = SleepingNro();
    std::ofstream{path, std::ios::binary}.write(reinterpret_cast<const char*>(nro.data()),
                                                static_cast<std::streamsize>(nro.size()));
    const auto backend = Settings::values.renderer_backend.GetValue();
    const auto sink = Settings::values.sink_id.GetValue();
    const bool auto_stub = Settings::values.use_auto_stub.GetValue();
    SCOPE_EXIT {
        Settings::values.use_auto_stub.SetValue(auto_stub);
        Settings::values.sink_id.SetValue(sink);
        Settings::values.renderer_backend.SetValue(backend);
    };
    Settings::values.use_multi_core.SetValue(true);
    Settings::values.renderer_backend.SetValue(Settings::RendererBackend::Null);
    Settings::values.sink_id.SetValue(Settings::AudioEngine::Null);
    // Applets always have it; the program loaded here is not one.
    Settings::values.use_auto_stub.SetValue(true);

    Core::System system;
    REQUIRE(system.Initialize());
    HeadlessWindow window;
    Service::AM::FrontendAppletParameters params{
        .applet_id = Service::AM::AppletId::Application,
        .applet_type = Service::AM::AppletType::Application,
    };
    REQUIRE(system.Load(window, Common::FS::PathToUTF8String(path), params) ==
            Core::SystemResultStatus::Success);

    std::promise<std::array<ExtStyle, 3>> replies;
    system.Kernel().RunOnGuestCoreProcess("test", [&] {
        auto& services = system.ServiceManager();
        const auto hid = services.GetService<Service::HID::IHidServer>("hid", true);
        const auto hid_sys = services.GetService<Service::HID::IHidSystemServer>("hid:sys", true);
        const u64 aruid = system.ApplicationProcess()->GetProcessId();
        const auto resources = hid->GetResourceManager();
        resources->RegisterAppletResourceUserId(aruid, true); // unless AM already did
        resources->CreateAppletResource(aruid);
        const auto npad = resources->GetNpad();
        npad->SetSupportedNpadStyleSet(system.Kernel(), aruid, NpadStyleSet::Fullkey);
        npad->AddNewControllerAt(system.Kernel(), aruid, NpadStyleIndex::Fullkey,
                                 NpadIdType::Player1);
        Service::ServerManager server{system};
        server.SkipLoop();
        const auto manager =
            std::make_shared<Service::SessionRequestManager>(system.Kernel(), server);
        replies.set_value(
            {GetNpadSystemExtStyle(system, manager, *hid_sys, NpadIdType::Player1),
             GetNpadSystemExtStyle(system, manager, *hid_sys, NpadIdType::Player2),
             GetNpadSystemExtStyle(system, manager, *hid_sys, NpadIdType::Invalid)});
    });
    system.GPU().Start();
    system.GetCpuManager().OnGpuReady();
    system.Run();
    auto result = replies.get_future();
    const bool replied = result.wait_for(std::chrono::seconds{30}) == std::future_status::ready;
    system.ShutdownMainProcess();
    REQUIRE(replied);

    const auto [player1, player2, nobody] = result.get();
    for (const ExtStyle& style : {player1, player2, nobody}) {
        CHECK(style.magic == 0x4f434653); // SFCO
        CHECK(style.result == ResultSuccess.raw);
        CHECK(style.sub_style == 0);
    }
    CHECK(player1.footer_type ==
          static_cast<u64>(Service::HID::AppletFooterUiType::SwitchProController));
    CHECK(player2.footer_type == static_cast<u64>(Service::HID::AppletFooterUiType::None));
    CHECK(nobody.footer_type == static_cast<u64>(Service::HID::AppletFooterUiType::None));
}
