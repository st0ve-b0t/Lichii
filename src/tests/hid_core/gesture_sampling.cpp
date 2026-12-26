// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <memory>
#include <mutex>
#include <optional>

#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>

#include "common/scope_exit.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/kernel.h"
#include "hid_core/hid_core.h"
#include "hid_core/resources/applet_resource.h"
#include "hid_core/resources/shared_memory_format.h"
#include "hid_core/resources/touch_screen/touch_screen_driver.h"
#include "hid_core/resources/touch_screen/touch_screen_resource.h"
#include "tests/core/system_test_context.h"

// nn::hid::GetGestureStates starts over until the sampling numbers it read are consecutive. With a
// gap in the entries it never returned, and the game froze.
TEST_CASE("Every applet gets gestures without a gap", "[hid][touch]") {
    using namespace Service::HID;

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

    constexpr u64 game = 1;
    constexpr u64 keyboard = 2;
    auto applets = std::make_shared<AppletResource>(system);
    std::recursive_mutex shared_mutex;
    std::mutex input_mutex;
    TouchResource touch{system};
    touch.SetTouchDriver(std::make_shared<TouchDriver>(system.HIDCore()));
    touch.SetAppletResource(applets, &shared_mutex);
    touch.SetInputEvent(nullptr, &input_mutex);
    touch.SetHandheldConfig(std::make_shared<HandheldConfig>());
    touch.SetTimerEvent(Core::Timing::CreateEvent(
        "gesture-test",
        [](s64, std::chrono::nanoseconds) -> std::optional<std::chrono::nanoseconds> {
            return std::nullopt;
        }));

    const auto gestures = [&](u64 aruid) -> const auto& {
        SharedMemoryFormat* shared{};
        REQUIRE(applets->GetSharedMemoryFormat(&shared, aruid).IsSuccess());
        return shared->gesture.gesture_lifo;
    };
    for (const u64 aruid : {game, keyboard}) {
        REQUIRE(applets->RegisterAppletResourceUserId(aruid, true).IsSuccess());
        REQUIRE(applets->CreateAppletResource(aruid).IsSuccess());
        REQUIRE(touch.ActivateGesture().IsSuccess());
        REQUIRE(touch.ActivateGesture(aruid, 0).IsSuccess());
    }
    // The keyboard covers the game.
    applets->EnableTouchScreen(game, false);

    s64 timestamp = 0;
    bool keyboard_tapped = false;
    const auto update = [&] {
        touch.OnTouchUpdate(timestamp += 4'000'000);
        keyboard_tapped |= gestures(keyboard).ReadCurrentEntry().state.type == GestureType::Tap;
        CHECK(gestures(game).ReadCurrentEntry().state.type == GestureType::Idle);
    };
    for (u32 tap = 0; tap < 4; tap++) {
        AutoPilotState finger{};
        finger.count = 1;
        finger.state[0].position = {.x = 400 + tap, .y = 300};
        REQUIRE(touch.SetTouchScreenAutoPilotState(finger).IsSuccess());
        update();
        REQUIRE(touch.UnsetTouchScreenAutoPilotState().IsSuccess());
        update();
        update();
        update();
    }
    CHECK(keyboard_tapped);

    for (const u64 aruid : {game, keyboard}) {
        CAPTURE(aruid);
        const auto& lifo = gestures(aruid);
        REQUIRE(lifo.buffer_count > 4);
        const s64 newest = lifo.ReadCurrentEntry().state.sampling_number;
        for (s64 age = 0; age < lifo.buffer_count; age++) {
            const auto size = static_cast<s64>(lifo.entries.size());
            const auto& entry = lifo.entries[(lifo.buffer_tail + size - age) % size];
            CHECK(entry.state.sampling_number == newest - age);
        }
    }

    // Another gesture ID starts the game's entries over, here while a finger is on the keyboard.
    AutoPilotState finger{};
    finger.count = 1;
    finger.state[0].position = {.x = 400, .y = 300};
    REQUIRE(touch.SetTouchScreenAutoPilotState(finger).IsSuccess());
    update();
    REQUIRE(touch.ActivateGesture(game, 1).IsSuccess());
    REQUIRE(gestures(game).buffer_count == 1);
    const auto& on_keyboard = gestures(keyboard).ReadCurrentEntry().state;
    const auto& on_game = gestures(game).ReadCurrentEntry().state;
    CHECK(on_keyboard.type == GestureType::Touch);
    CHECK(on_game.type == GestureType::Idle);
    CHECK(on_game.point_count == 0);
    CHECK(on_game.sampling_number == on_keyboard.sampling_number);

    // Getting touch input back doesn't show the game what was done on the keyboard before.
    applets->EnableTouchScreen(game, true);
    REQUIRE(touch.ActivateGesture(game, 2).IsSuccess());
    REQUIRE(gestures(game).buffer_count == 1);
    CHECK(gestures(game).ReadCurrentEntry().state.type == GestureType::Idle);
    CHECK(gestures(game).ReadCurrentEntry().state.point_count == 0);
    CHECK(gestures(game).ReadCurrentEntry().state.sampling_number == on_keyboard.sampling_number);

    // Nor does an applet that starts now get to see it.
    constexpr u64 late = 3;
    REQUIRE(applets->RegisterAppletResourceUserId(late, true).IsSuccess());
    REQUIRE(applets->CreateAppletResource(late).IsSuccess());
    REQUIRE(touch.ActivateGesture(late, 0).IsSuccess());
    REQUIRE(gestures(late).buffer_count == 1);
    CHECK(gestures(late).ReadCurrentEntry().state.type == GestureType::Idle);
    CHECK(gestures(late).ReadCurrentEntry().state.sampling_number == on_keyboard.sampling_number);

    // What the finger does from now on reaches both, and stays when the game starts over.
    REQUIRE(touch.UnsetTouchScreenAutoPilotState().IsSuccess());
    touch.OnTouchUpdate(timestamp += 4'000'000);
    const s64 newest = gestures(keyboard).ReadCurrentEntry().state.sampling_number;
    for (const u64 aruid : {game, late}) {
        CAPTURE(aruid);
        const auto& lifo = gestures(aruid);
        CHECK(lifo.ReadCurrentEntry().state.type == GestureType::Tap);
        CHECK(lifo.ReadCurrentEntry().state.sampling_number == newest);
        CHECK(lifo.ReadPreviousEntry().state.sampling_number == newest - 1);
    }
    REQUIRE(touch.ActivateGesture(game, 3).IsSuccess());
    REQUIRE(gestures(game).buffer_count == 1);
    CHECK(gestures(game).ReadCurrentEntry().state.type == GestureType::Tap);
    CHECK(gestures(game).ReadCurrentEntry().state.sampling_number == newest);
}
