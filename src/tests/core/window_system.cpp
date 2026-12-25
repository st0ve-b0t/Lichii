// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <memory>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "common/scope_exit.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/service/am/applet.h"
#include "core/hle/service/am/applet_manager.h"
#include "core/hle/service/am/event_observer.h"
#include "core/hle/service/am/window_system.h"
#include "core/hle/service/os/process.h"
#include "core/loader/loader.h"
#include "tests/core/system_test_context.h"

namespace {

class EmptyProcessLoader final : public Loader::AppLoader {
public:
    EmptyProcessLoader() : AppLoader(nullptr) {}

    Loader::FileType GetFileType() const override {
        return Loader::FileType::Unknown;
    }

    LoadResult Load(Kernel::KProcess& process, Core::System& system) override {
        auto& kernel = system.Kernel();
        if (process
                .Initialize(kernel, Kernel::Svc::CreateProcessParameter{},
                            kernel.GetSystemResourceLimit(), false)
                .IsError()) {
            return {Loader::ResultStatus::ErrorNotInitialized, {}};
        }
        return {Loader::ResultStatus::Success, LoadParameters{}};
    }
};

} // Anonymous namespace

TEST_CASE("An empty window system requests exit once per session", "[core][am][window_system]") {
    ScopedSystemTestContext environment;
    Core::System system;
    int exit_requests = 0;
    system.RegisterExitCallback([&] {
        ++exit_requests;
        system.SetShuttingDown(true);
    });

    for (int session = 1; session <= 2; ++session) {
        CAPTURE(session);
        system.SetShuttingDown(false);
        Service::AM::WindowSystem window_system{system};
        window_system.Update();
        REQUIRE(system.IsShuttingDown());
        CHECK(exit_requests == session);

        for (int update = 0; update < 4096; ++update) {
            window_system.Update();
        }
        CHECK(exit_requests == session);
    }
}

// The system overlay kept the session open on a still picture after the game had closed itself.
TEST_CASE("A game that exits ends the session with the system overlay still running",
          "[core][am][window_system]") {
    using namespace Service::AM;

    const bool with_overlay = GENERATE(false, true);
    CAPTURE(with_overlay);

    ScopedSystemTestContext environment;
    Core::System system;
    REQUIRE(system.Initialize());
    std::atomic<int> exit_requests{};
    system.RegisterExitCallback([&] { ++exit_requests; });
    auto& kernel = system.Kernel();
    Kernel::KThread bootstrap{kernel};
    REQUIRE(Kernel::KThread::InitializeDummyThread(system, &bootstrap, nullptr).IsSuccess());
    kernel.SetCurrentEmuThread(&bootstrap);
    kernel.Initialize();
    SCOPE_EXIT {
        system.CoreTiming().ClearPendingEvents();
        kernel.Shutdown();
        kernel.SetCurrentEmuThread(nullptr);
        kernel.UnregisterKernelObject(&bootstrap);
    };

    system.GetAppletManager().CreateAndInsertByFrontendAppletParameters(
        std::make_unique<Service::Process>(system), {.applet_id = AppletId::Application});
    WindowSystem window_system{system};
    EventObserver observer{system, window_system};
    const auto application = window_system.GetMainApplet();
    REQUIRE(application != nullptr);

    if (with_overlay) {
        auto overlay =
            std::make_shared<Applet>(system, std::make_unique<Service::Process>(system), false);
        overlay->aruid.pid = 1;
        overlay->applet_id = AppletId::OverlayDisplay;
        window_system.TrackApplet(overlay, false);
        REQUIRE(window_system.GetOverlayDisplayApplet() == overlay);
    }

    window_system.Update();
    CHECK(exit_requests == 0);

    EmptyProcessLoader loader;
    Loader::ResultStatus load_result{};
    REQUIRE(application->process->Initialize(loader, load_result));
    auto* const process = application->process->GetHandle();
    // Termination closes the reference a running process holds on itself.
    process->Open(kernel);
    process->DoWorkerTaskImpl(kernel);
    REQUIRE(application->process->IsTerminated());

    window_system.Update();
    CHECK(window_system.GetMainApplet() == nullptr);
    CHECK(exit_requests == 1);

    window_system.Update();
    CHECK(exit_requests == 1);
    application->process->Finalize();
}
