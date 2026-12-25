// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <memory>

#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>

#include "common/scope_exit.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/service/am/am_results.h"
#include "core/hle/service/am/applet.h"
#include "core/hle/service/am/applet_data_broker.h"
#include "core/hle/service/am/applet_manager.h"
#include "core/hle/service/am/event_observer.h"
#include "core/hle/service/am/service/storage.h"
#include "core/hle/service/am/window_system.h"
#include "core/hle/service/os/process.h"
#include "tests/core/system_test_context.h"

// A library applet's program that was started as an application still asks for its launch arguments.
TEST_CASE("Every program the frontend starts has applet storage channels", "[core][am][applets]") {
    using namespace Service::AM;

    ScopedSystemTestContext environment;
    Core::System system;
    REQUIRE(system.Initialize());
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

    for (const auto applet_id : {AppletId::Application, AppletId::MiiEdit}) {
        CAPTURE(static_cast<u32>(applet_id));
        system.GetAppletManager().CreateAndInsertByFrontendAppletParameters(
            std::make_unique<Service::Process>(system),
            {.program_id = static_cast<u64>(AppletProgramId::MiiEdit), .applet_id = applet_id});
        WindowSystem window_system{system};
        EventObserver observer{system, window_system};

        const auto applet = window_system.GetMainApplet();
        REQUIRE(applet != nullptr);
        REQUIRE(applet->caller_applet_broker != nullptr);
        std::shared_ptr<IStorage> argument;
        const auto result = applet->caller_applet_broker->GetInData().Pop(kernel, &argument);
        CHECK(result == (applet_id == AppletId::MiiEdit ? ResultSuccess : ResultNoDataInChannel));
    }
}
