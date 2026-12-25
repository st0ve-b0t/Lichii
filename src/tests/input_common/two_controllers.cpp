// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <memory>
#include <string>
#include <vector>

#include <SDL3/SDL.h>
#include <catch2/catch_test_macros.hpp>

#include "common/param_package.h"
#include "common/settings.h"
#include "core/core.h"
#include "hid_core/frontend/emulated_controller.h"
#include "hid_core/hid_core.h"
#include "input_common/main.h"
#include "lichii/util/controller_auto_assign.h"
#include "tests/core/system_test_context.h"

#define VMA_IMPLEMENTATION
#include "video_core/vulkan_common/vma.h"

namespace {

using Core::HID::NpadIdType;

constexpr Uint16 XboxOneS = 0x02e0;
constexpr Uint16 XboxOneSNewFirmware = 0x02fd;

class VirtualPad {
public:
    /// SDL's XInput driver puts the slot in the name, which changes the CRC in the GUID.
    VirtualPad(InputCommon::InputSubsystem& input_, int slot, Uint16 product = XboxOneS)
        : VirtualPad{input_, "XInput Controller #" + std::to_string(slot), product,
                     SDL_JOYSTICK_TYPE_GAMEPAD} {}

    VirtualPad(InputCommon::InputSubsystem& input_, const std::string& name, Uint16 product,
               SDL_JoystickType type)
        : input{input_} {
        SDL_VirtualJoystickDesc desc;
        SDL_INIT_INTERFACE(&desc);
        desc.type = static_cast<Uint16>(type);
        desc.vendor_id = 0x045e;
        desc.product_id = product;
        desc.nbuttons = SDL_GAMEPAD_BUTTON_COUNT;
        desc.naxes = SDL_GAMEPAD_AXIS_COUNT;
        desc.name = name.c_str();
        id = SDL_AttachVirtualJoystick(&desc);
        REQUIRE(id != 0);
        input.PumpEvents();
    }

    ~VirtualPad() {
        SDL_DetachVirtualJoystick(id);
        input.PumpEvents();
    }

    VirtualPad(const VirtualPad&) = delete;
    VirtualPad& operator=(const VirtualPad&) = delete;

    Common::ParamPackage Device() const {
        return input.GetGamepadDevice(id);
    }

    int Port() const {
        return Device().Get("port", -1);
    }

    void HoldA(bool down) {
        REQUIRE(SDL_SetJoystickVirtualButton(SDL_GetJoystickFromID(id), SDL_GAMEPAD_BUTTON_EAST,
                                             down));
        input.PumpEvents();
    }

private:
    InputCommon::InputSubsystem& input;
    SDL_JoystickID id{};
};

struct Setup {
    Setup() {
        // Only virtual pads: they skip SDL's filter, which refuses every real one here.
        SDL_SetHint(SDL_HINT_GAMECONTROLLER_IGNORE_DEVICES_EXCEPT, "0x0001/0x0001");
        Settings::values.enable_joycon_driver = false;
        input.Initialize();
        for (std::size_t i = 0; i < players.size(); ++i) {
            players[i] = {};
            players[i].connected = i < 2;
        }
    }

    ~Setup() {
        system.HIDCore().UnloadInputDevices();
        input.Shutdown();
        players = previous_players;
        Settings::values.enable_joycon_driver = previous_joycon_driver;
        SDL_ResetHint(SDL_HINT_GAMECONTROLLER_IGNORE_DEVICES_EXCEPT);
    }

    /// Selects the pad for the player, as the Input Device list does, and saves it.
    void Give(NpadIdType player, const VirtualPad& pad) {
        auto* const controller = system.HIDCore().GetEmulatedController(player);
        controller->SetNpadStyleIndex(Core::HID::NpadStyleIndex::Fullkey);
        controller->Connect();
        for (const auto& [index, param] : input.GetButtonMappingForDevice(pad.Device())) {
            controller->SetButtonParam(static_cast<std::size_t>(index), param);
        }
        for (const auto& [index, param] : input.GetAnalogMappingForDevice(pad.Device())) {
            controller->SetStickParam(static_cast<std::size_t>(index), param);
        }
        controller->SaveCurrentConfig();
    }

    bool HoldsA(NpadIdType player) {
        return system.HIDCore().GetEmulatedController(player)->GetNpadButtons().a != 0;
    }

    void AutoAssign() {
        AutoAssignController(system.HIDCore(), input, auto_assign_key);
    }

    std::vector<std::string> Labels() const {
        std::vector<std::string> labels;
        for (const auto& device : input.GetInputDevices()) {
            if (device.Get("engine", "") == "sdl") {
                labels.push_back(device.Get("display", ""));
            }
        }
        std::ranges::sort(labels);
        return labels;
    }

    void CheckEachPadDrivesItsPlayer(VirtualPad& first, VirtualPad& second) {
        first.HoldA(true);
        CHECK(HoldsA(NpadIdType::Player1));
        CHECK_FALSE(HoldsA(NpadIdType::Player2));
        first.HoldA(false);
        second.HoldA(true);
        CHECK_FALSE(HoldsA(NpadIdType::Player1));
        CHECK(HoldsA(NpadIdType::Player2));
        second.HoldA(false);
    }

    ScopedSystemTestContext environment;
    std::array<Settings::PlayerInput, 10>& players = Settings::values.players.GetValue();
    const std::array<Settings::PlayerInput, 10> previous_players = players;
    const bool previous_joycon_driver = Settings::values.enable_joycon_driver.GetValue();
    InputCommon::InputSubsystem input;
    Core::System system;
    std::string auto_assign_key;
};

} // namespace

TEST_CASE("Two identical controllers each drive their own player", "[input_common]") {
    Setup setup;
    auto first = std::make_unique<VirtualPad>(setup.input, 1);
    VirtualPad second{setup.input, 2};
    REQUIRE(first->Device().Get("guid", "") == second.Device().Get("guid", ""));
    CHECK(setup.Labels() ==
          std::vector<std::string>{"Xbox One Controller 0", "Xbox One Controller 1"});
    setup.Give(NpadIdType::Player1, *first);
    setup.Give(NpadIdType::Player2, second);
    setup.CheckEachPadDrivesItsPlayer(*first, second);

    first.reset();
    CHECK(setup.Labels() == std::vector<std::string>{"Xbox One Controller 1"});
    CHECK(second.Port() == 1);
    first = std::make_unique<VirtualPad>(setup.input, 1);
    CHECK(first->Port() == 0);
    setup.CheckEachPadDrivesItsPlayer(*first, second);
}

TEST_CASE("Saved players find their controllers after a restart", "[input_common]") {
    Setup setup;
    {
        VirtualPad first{setup.input, 1};
        VirtualPad second{setup.input, 2};
        setup.Give(NpadIdType::Player1, first);
        setup.Give(NpadIdType::Player2, second);
    }
    setup.system.HIDCore().UnloadInputDevices();
    setup.input.Shutdown();
    setup.input.Initialize();
    setup.system.HIDCore().ReloadInputDevices();
    VirtualPad first{setup.input, 1};
    VirtualPad second{setup.input, 2};
    setup.CheckEachPadDrivesItsPlayer(first, second);
}

TEST_CASE("Controllers that share a name are listed under different numbers", "[input_common]") {
    Setup setup;
    VirtualPad first{setup.input, 1};
    auto second = std::make_unique<VirtualPad>(setup.input, 2, XboxOneSNewFirmware);
    REQUIRE(first.Device().Get("guid", "") != second->Device().Get("guid", ""));
    const std::vector<std::string> both{"Xbox One Controller 0", "Xbox One Controller 1"};
    CHECK(setup.Labels() == both);
    CHECK(first.Port() == 0);
    CHECK(second->Port() == 0);

    second.reset();
    VirtualPad third{setup.input, 2};
    CHECK(third.Port() == 1);
    second = std::make_unique<VirtualPad>(setup.input, 3, XboxOneSNewFirmware);
    CHECK(second->Port() == 0);
    CHECK(setup.Labels() == std::vector<std::string>{"Xbox One Controller 0",
                                                     "Xbox One Controller 1",
                                                     "Xbox One Controller 2"});
}

TEST_CASE("Joysticks without a name are listed under different numbers", "[input_common]") {
    Setup setup;
    VirtualPad first{setup.input, "", XboxOneS, SDL_JOYSTICK_TYPE_UNKNOWN};
    VirtualPad second{setup.input, "", XboxOneS, SDL_JOYSTICK_TYPE_UNKNOWN};
    const auto labels = setup.Labels();
    REQUIRE(labels.size() == 2);
    CHECK(labels[0] != labels[1]);
}

TEST_CASE("Player 1 does not take the controller of Player 2", "[input_common]") {
    Setup setup;
    auto first = std::make_unique<VirtualPad>(setup.input, 1);
    VirtualPad second{setup.input, 2};
    setup.Give(NpadIdType::Player1, *first);
    setup.Give(NpadIdType::Player2, second);
    setup.AutoAssign();

    first.reset();
    setup.AutoAssign();
    second.HoldA(true);
    CHECK_FALSE(setup.HoldsA(NpadIdType::Player1));
    second.HoldA(false);

    first = std::make_unique<VirtualPad>(setup.input, 1);
    setup.AutoAssign();
    setup.CheckEachPadDrivesItsPlayer(*first, second);
}

TEST_CASE("Player 1 does not take the controller that holds Player 2's sticks", "[input_common]") {
    Setup setup;
    auto first = std::make_unique<VirtualPad>(setup.input, 1);
    VirtualPad second{setup.input, 2};
    setup.Give(NpadIdType::Player1, *first);
    setup.Give(NpadIdType::Player2, second);
    setup.players[1].buttons.fill(InputCommon::GenerateKeyboardParam(0));
    first.reset();
    setup.AutoAssign();
    second.HoldA(true);
    CHECK_FALSE(setup.HoldsA(NpadIdType::Player1));
}

TEST_CASE("Player 1 takes the only controller when nobody uses it", "[input_common]") {
    Setup setup;
    auto first = std::make_unique<VirtualPad>(setup.input, 1);
    VirtualPad second{setup.input, 2};
    setup.Give(NpadIdType::Player1, *first);
    setup.Give(NpadIdType::Player2, second);
    first.reset();
    setup.AutoAssign();

    setup.players[1].connected = false;
    setup.AutoAssign();
    second.HoldA(true);
    CHECK(setup.HoldsA(NpadIdType::Player1));
}
