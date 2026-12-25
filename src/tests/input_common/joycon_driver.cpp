// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "common/input.h"
#include "input_common/helpers/joycon_driver.h"

using namespace InputCommon::Joycon;
using Common::Input::DriverResult;

// The SDL calls the driver makes, answered by a controller that never stops sending reports.
struct SDL_hid_device {
    std::mutex mutex;
    std::optional<SubCommandResponse> reply;
    std::atomic<bool> plugged_in{true};
    u8 color{};
};

namespace {
std::map<std::wstring, SDL_hid_device> devices;
} // namespace

SDL_hid_device* SDL_hid_open(unsigned short, unsigned short, const wchar_t* serial_number) {
    return &devices.at(serial_number);
}

int SDL_hid_set_nonblocking(SDL_hid_device*, int) {
    return 0;
}

int SDL_hid_write(SDL_hid_device* device, const unsigned char* data, size_t length) {
    SubCommandPacket packet{};
    std::memcpy(&packet, data, std::min(length, sizeof(packet)));
    if (packet.output_report == OutputReport::RUMBLE_AND_SUBCMD) {
        SubCommandResponse reply{};
        reply.input_report.report_mode = ReportMode::SUBCMD_REPLY;
        reply.sub_command = packet.sub_command;
        if (packet.sub_command == SubCommand::SPI_FLASH_READ) {
            std::memcpy(reply.command_data.data(), packet.command_data.data(),
                        sizeof(ReadSpiPacket));
            if (reply.spi_address == SpiAddress::COLOR_DATA) {
                std::fill(reply.command_data.begin() + sizeof(ReadSpiPacket),
                          reply.command_data.end(), device->color);
            }
        }
        std::scoped_lock lock{device->mutex};
        device->reply = reply;
    }
    return static_cast<int>(length);
}

int SDL_hid_read_timeout(SDL_hid_device* device, unsigned char* data, size_t length, int) {
    if (!device->plugged_in) {
        return -1;
    }
    {
        std::scoped_lock lock{device->mutex};
        if (device->reply) {
            const size_t size = std::min(length, sizeof(*device->reply));
            std::memcpy(data, &*device->reply, size);
            device->reply.reset();
            return static_cast<int>(size);
        }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{1});
    InputReportActive report{};
    report.report_mode = ReportMode::STANDARD_FULL_60HZ;
    std::memcpy(data, &report, std::min(length, sizeof(report)));
    return static_cast<int>(sizeof(report));
}

namespace {
constexpr u16 LeftJoycon = 0x2006;
constexpr u16 RightJoycon = 0x2007;
constexpr u16 ProController = 0x2009;

// What one connection received. The battery comes last in a report.
struct Received {
    std::atomic<u32> color{};
    std::atomic<int> buttons{};
    std::atomic<int> sticks{};
    std::atomic<int> motions{};
    std::atomic<int> reports{};

    JoyconCallbacks Callbacks() {
        return {
            .on_battery_data = [this](Battery) { ++reports; },
            .on_color_data = [this](Color value) { color = value.body; },
            .on_button_data = [this](int, bool) { ++buttons; },
            .on_stick_data = [this](int, f32) { ++sticks; },
            .on_motion_data = [this](int, const MotionData&) { ++motions; },
            .on_ring_data = [](f32) {},
            .on_amiibo_data = [](const TagInfo&) {},
            .on_camera_data = [](const std::vector<u8>&, IrsResolution) {},
        };
    }
};

template <typename Condition>
bool WaitFor(Condition condition) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{10};
    while (!condition()) {
        if (std::chrono::steady_clock::now() > deadline) {
            return false;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    return true;
}

SDL_hid_device& PlugIn(const std::wstring& serial, u8 color) {
    auto& device = devices[serial];
    device.color = color;
    device.plugged_in = true;
    return device;
}

void Connect(JoyconDriver& driver, u16 product, std::wstring serial, Received& received) {
    SDL_hid_device_info info{};
    info.vendor_id = 0x057e;
    info.product_id = product;
    info.serial_number = serial.data();
    REQUIRE(driver.RequestDeviceAccess(&info) == DriverResult::Success);
    REQUIRE(driver.InitializeDevice(received.Callbacks()) == DriverResult::Success);
}
} // namespace

TEST_CASE("A controller that already sends reports is read from its first one", "[joycon_driver]") {
    const auto [product, buttons, sticks, motions] =
        GENERATE(Catch::Generators::table<u16, int, int, int>({
            {LeftJoycon, 11, 2, 1},
            {RightJoycon, 11, 2, 1},
            {ProController, 18, 4, 2},
        }));
    CAPTURE(product);
    PlugIn(L"first-report", 0x11);
    Received received;
    JoyconDriver driver{0};
    Connect(driver, product, L"first-report", received);

    REQUIRE(WaitFor([&] { return received.reports >= 3; }));
    driver.Stop();
    CHECK(received.color == 0x111111);
    CHECK(received.buttons == received.reports * buttons);
    CHECK(received.sticks == received.reports * sticks);
    CHECK(received.motions == received.reports * motions);
}

TEST_CASE("A reconnected controller reports to its new callbacks only", "[joycon_driver]") {
    std::array<Received, 20> connections;
    auto& device = PlugIn(L"reconnected-pad", 0x22);
    JoyconDriver driver{0};
    Connect(driver, LeftJoycon, L"reconnected-pad", connections[0]);
    REQUIRE(WaitFor([&] { return connections[0].reports > 0; }));

    for (size_t i = 1; i < connections.size(); ++i) {
        CAPTURE(i);
        device.plugged_in = false;
        REQUIRE(WaitFor([&] { return !driver.IsConnected(); }));
        const int previous_reports = connections[i - 1].reports;

        PlugIn(L"reconnected-pad", 0x33);
        Connect(driver, LeftJoycon, L"reconnected-pad", connections[i]);
        REQUIRE(WaitFor([&] { return connections[i].reports > 0; }));
        CHECK(connections[i].color == 0x333333);
        CHECK(connections[i - 1].reports == previous_reports);
    }
}

TEST_CASE("A second controller joins while the first one is read", "[joycon_driver]") {
    PlugIn(L"left-joycon-1", 0x44);
    PlugIn(L"right-joycon-1", 0x55);
    Received left;
    Received right;
    JoyconDriver left_driver{0};
    JoyconDriver right_driver{0};
    Connect(left_driver, LeftJoycon, L"left-joycon-1", left);
    REQUIRE(WaitFor([&] { return left.reports > 0; }));

    Connect(right_driver, RightJoycon, L"right-joycon-1", right);
    const int left_reports = left.reports;
    REQUIRE(WaitFor([&] { return right.reports > 0 && left.reports > left_reports; }));
    CHECK(left.color == 0x444444);
    CHECK(right.color == 0x555555);
}
