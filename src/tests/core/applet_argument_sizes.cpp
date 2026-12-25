// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/scope_exit.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/frontend/applets/controller.h"
#include "core/frontend/applets/error.h"
#include "core/frontend/applets/profile_select.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/service/am/applet.h"
#include "core/hle/service/am/applet_data_broker.h"
#include "core/hle/service/am/frontend/applet_controller.h"
#include "core/hle/service/am/frontend/applet_error.h"
#include "core/hle/service/am/frontend/applet_profile_select.h"
#include "core/hle/service/am/frontend/applets.h"
#include "core/hle/service/am/service/storage.h"
#include "hid_core/hid_types.h"
#include "tests/core/system_test_context.h"

namespace {

using namespace Service::AM;
using namespace Service::AM::Frontend;

struct ControllerFrontend final : Core::Frontend::ControllerApplet {
    void Close() const override {}
    void ReconfigureControllers(ReconfigureCallback,
                                const Core::Frontend::ControllerParameters& value) const override {
        parameters = value;
    }
    mutable std::optional<Core::Frontend::ControllerParameters> parameters;
};

struct ErrorFrontend final : Core::Frontend::ErrorApplet {
    void Close() const override {}
    void ShowError(Core::Frontend::ErrorCode value, FinishedCallback) const override {
        error = value;
    }
    void ShowErrorWithTimestamp(Core::Frontend::ErrorCode, std::chrono::seconds,
                                FinishedCallback) const override {}
    void ShowCustomErrorText(Core::Frontend::ErrorCode, std::string, std::string,
                             FinishedCallback) const override {}
    mutable std::optional<Core::Frontend::ErrorCode> error;
};

struct ProfileFrontend final : Core::Frontend::ProfileSelectApplet {
    void Close() const override {}
    void SelectProfile(SelectProfileCallback,
                       const Core::Frontend::ProfileSelectParameters& value) const override {
        parameters = value;
    }
    mutable std::optional<Core::Frontend::ProfileSelectParameters> parameters;
};

template <typename T>
std::vector<u8> Bytes(const T& value, std::size_t size = sizeof(T), u8 fill = 0xFF) {
    std::vector<u8> data(size, fill);
    std::memcpy(data.data(), &value, (std::min)(size, sizeof(T)));
    return data;
}

} // namespace

// The game picks the size of each storage it gives an applet, and a failed ASSERT only logs.
TEST_CASE("Applets read only as much of an argument as it has room for", "[core][am][applets]") {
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

    const auto start = [&](FrontendApplet& frontend, AppletDataBroker& broker, u32 library_version,
                           std::vector<std::vector<u8>> arguments) {
        CommonArguments common{};
        common.size = CommonArgumentSize{sizeof(CommonArguments)};
        common.library_version = library_version;
        arguments.insert(arguments.begin(), Bytes(common));
        for (auto& argument : arguments) {
            broker.GetInData().Push(kernel, std::make_shared<IStorage>(system, std::move(argument)));
        }
        frontend.Initialize();
        frontend.Execute();
    };
    const auto applet =
        std::make_shared<Applet>(system, std::make_unique<Service::Process>(system), false);
    const auto broker = std::make_shared<AppletDataBroker>(system);
    applet->caller_applet_broker = broker;

    SECTION("a controller argument that is too long stays out of the fields after it") {
        ControllerSupportArgPrivate private_arg{};
        private_arg.arg_private_size = sizeof(private_arg);
        private_arg.arg_size = sizeof(ControllerSupportArgNew);
        private_arg.style_set = Core::HID::NpadStyleSet::Fullkey;
        ControllerSupportArgNew user_arg{};
        user_arg.header.player_count_max = 4;

        const ControllerFrontend frontend;
        Controller controller{system, applet, LibraryAppletMode::AllForeground, frontend};
        // The update and key remapping arguments, the complete flag and the status follow it.
        start(controller, *broker, static_cast<u32>(ControllerAppletVersion::Version8),
              {Bytes(private_arg), Bytes(user_arg, sizeof(user_arg) + 0x1C)});
        CHECK(controller.GetStatus().IsSuccess());
        REQUIRE(frontend.parameters.has_value());
        CHECK(frontend.parameters->max_players == 4);
    }

    SECTION("an error argument that is too short reads as zero past its end") {
        const ErrorFrontend frontend;
        Error error{system, applet, LibraryAppletMode::AllForeground, frontend};
        start(error, *broker, 1, {std::vector<u8>{static_cast<u8>(ErrorAppletMode::ShowError)}});
        REQUIRE(frontend.error.has_value());
        REQUIRE(frontend.error->result.has_value());
        CHECK(frontend.error->result->raw == 0);
    }

    SECTION("a profile argument that is too short reads as zero past its end") {
        UiSettings settings{};
        settings.mode = UiMode::UserSelector;
        const ProfileFrontend frontend;
        ProfileSelect profile{system, applet, LibraryAppletMode::AllForeground, frontend};
        start(profile, *broker, static_cast<u32>(ProfileSelectAppletVersion::Version2),
              {Bytes(settings, sizeof(settings.mode))});
        REQUIRE(frontend.parameters.has_value());
        CHECK(frontend.parameters->mode == UiMode::UserSelector);
        CHECK(frontend.parameters->invalid_uid_list == decltype(settings.invalid_uid_list){});
        CHECK_FALSE(frontend.parameters->display_options.is_skip_enabled);
    }
}
