// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <boost/asio.hpp>
#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>

#include "common/input.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/uuid.h"
#include "input_common/drivers/udp_client.h"
#include "input_common/helpers/udp_protocol.h"

namespace {

using namespace std::chrono_literals;
namespace DSU = InputCommon::CemuhookUDP;
using boost::asio::ip::udp;
using Common::Input::DriverResult;
using Common::Input::VibrationSide;

struct Rumble {
    u8 pad;
    u8 motor;
    u8 intensity;
};

// A DSU server with pads in slots 0 and 1. Without a motor count it ignores the rumble messages,
// like servers that only know the original protocol.
class RumbleServer {
public:
    explicit RumbleServer(std::optional<int> motors_)
        : motors(motors_.value_or(NO_ANSWER)),
          socket(io, udp::endpoint{boost::asio::ip::address_v4::loopback(), 0}),
          port(socket.local_endpoint().port()) {
        socket.non_blocking(true);
        worker = std::jthread([this](std::stop_token stop) { Serve(stop); });
    }

    u16 Port() const {
        return port;
    }

    std::vector<Rumble> Received() {
        std::scoped_lock lock{mutex};
        return received;
    }

    std::size_t PadRequests() {
        std::scoped_lock lock{mutex};
        return pad_requests;
    }

    // Tells the client right away instead of when it asks next
    void SetMotors(int count) {
        motors = count;
        announce = true;
    }

    // As if a server that only knows the original protocol had taken over the port
    void StopAnswering() {
        motors = NO_ANSWER;
    }

    // Goes up each time the server finds nothing more to read
    u32 IdleRounds() const {
        return idle_rounds;
    }

    void Forget() {
        std::scoped_lock lock{mutex};
        received.clear();
    }

    // The intensity a motor was last given
    std::optional<u8> Last(u8 motor) {
        std::scoped_lock lock{mutex};
        const auto last = std::find_if(received.rbegin(), received.rend(),
                                       [&](const Rumble& rumble) { return rumble.motor == motor; });
        return last == received.rend() ? std::nullopt : std::optional{last->intensity};
    }

private:
    void SendMotorInfo(u8 port_id, const udp::endpoint& receiver) {
        DSU::Response::MotorInfo info{};
        info.id = port_id;
        if (port_id < 2) {
            info.state = DSU::Response::State::Connected;
            info.motor_count = static_cast<u8>(motors.load());
        }
        boost::system::error_code error;
        const auto message = DSU::CreateMessage(DSU::SERVER_MAGIC, info, 0);
        socket.send_to(boost::asio::buffer(&message, sizeof(message)), receiver, 0, error);
    }

    void Serve(std::stop_token stop) {
        std::array<u8, DSU::MAX_PACKET_SIZE> buffer{};
        udp::endpoint client;
        while (!stop.stop_requested()) {
            if (client.port() != 0 && announce.exchange(false)) {
                SendMotorInfo(0, client);
            }
            udp::endpoint sender;
            boost::system::error_code error;
            const auto size = socket.receive_from(boost::asio::buffer(buffer), sender, 0, error);
            if (error || size < sizeof(DSU::Header)) {
                ++idle_rounds;
                std::this_thread::sleep_for(1ms);
                continue;
            }
            client = sender;
            DSU::Header header{};
            std::memcpy(&header, buffer.data(), sizeof(header));
            if (header.type == DSU::Type::PadData) {
                std::scoped_lock lock{mutex};
                ++pad_requests;
            } else if (header.type == DSU::Type::MotorInfo && motors != NO_ANSWER &&
                       size == sizeof(DSU::Message<DSU::Request::MotorInfo>)) {
                DSU::Request::MotorInfo request{};
                std::memcpy(&request, buffer.data() + sizeof(header), sizeof(request));
                SendMotorInfo(request.port_id, sender);
            } else if (header.type == DSU::Type::Rumble &&
                       size == sizeof(DSU::Message<DSU::Request::Rumble>)) {
                DSU::Request::Rumble rumble{};
                std::memcpy(&rumble, buffer.data() + sizeof(header), sizeof(rumble));
                std::scoped_lock lock{mutex};
                received.push_back({rumble.port_id, rumble.motor_id, rumble.intensity});
            }
        }
    }

    static constexpr int NO_ANSWER = -1;
    std::atomic<int> motors;
    std::atomic<bool> announce{};
    std::atomic<u32> idle_rounds{};
    std::mutex mutex;
    std::vector<Rumble> received;
    std::size_t pad_requests{};
    boost::asio::io_context io;
    udp::socket socket;
    const u16 port;
    std::jthread worker;
};

PadIdentifier FirstPad(const RumbleServer& server) {
    return {.guid = Common::UUID{"00000000-0000-0000-0000-00007f000001"},
            .port = server.Port(),
            .pad = 0};
}

// Frequencies at which MapRumbleByBand plays an amplitude of 1 at full strength
Common::Input::VibrationStatus Vibration(f32 low, f32 high,
                                         VibrationSide side = VibrationSide::Both) {
    return {
        .low_amplitude = low,
        .low_frequency = 100.0f,
        .high_amplitude = high,
        .high_frequency = 200.0f,
        .type = Common::Input::VibrationAmplificationType::Linear,
        .side = side,
    };
}

bool WaitFor(auto predicate, std::chrono::steady_clock::duration timeout) {
    const auto end = std::chrono::steady_clock::now() + timeout;
    while (!predicate()) {
        if (std::chrono::steady_clock::now() >= end) {
            return false;
        }
        std::this_thread::sleep_for(5ms);
    }
    return true;
}

// Waits until the server has read everything that was sent to it so far
bool Drain(const RumbleServer& server) {
    // The first round may have looked before the last message arrived
    const u32 rounds = server.IdleRounds();
    return WaitFor([&] { return server.IdleRounds() >= rounds + 2; }, 1s);
}

} // namespace

TEST_CASE("DSU vibration reaches the motors of the server", "[udp_rumble]") {
    RumbleServer two_motors{2};
    RumbleServer one_motor{1};
    RumbleServer no_answer{std::nullopt};
    const auto previous_servers = Settings::values.udp_input_servers.GetValue();
    SCOPE_EXIT {
        Settings::values.udp_input_servers.SetValue(previous_servers);
    };
    Settings::values.udp_input_servers.SetValue(
        fmt::format("127.0.0.1:{},127.0.0.1:{},127.0.0.1:{}", two_motors.Port(), one_motor.Port(),
                    no_answer.Port()));
    auto client = std::make_unique<DSU::UDPClient>("cemuhookudp");
    const auto two = FirstPad(two_motors);
    auto one = FirstPad(one_motor);
    one.pad = 4;
    auto none = FirstPad(no_answer);
    none.pad = 8;

    // Nothing is known about the motors before the server was asked
    CHECK_FALSE(client->IsVibrationEnabled(two));
    CHECK(client->SetVibration(two, Vibration(0.0f, 0.0f)) == DriverResult::NotSupported);
    CHECK(two_motors.Received().empty());
    REQUIRE(WaitFor(
        [&] {
            return client->IsVibrationEnabled(two) && client->IsVibrationEnabled(one) &&
                   no_answer.PadRequests() > 0;
        },
        8s));

    // The heavy motor is the first one
    CHECK(client->SetVibration(two, Vibration(1.0f, 0.0f)) == DriverResult::Success);
    CHECK(WaitFor([&] { return two_motors.Last(0) == 255 && two_motors.Last(1) == 0; }, 1s));
    CHECK(client->SetVibration(two, Vibration(0.0f, 1.0f)) == DriverResult::Success);
    CHECK(WaitFor([&] { return two_motors.Last(0) == 0 && two_motors.Last(1) == 255; }, 1s));

    // A single motor plays the stronger of the two
    CHECK(client->SetVibration(one, Vibration(0.0f, 1.0f)) == DriverResult::Success);
    CHECK(WaitFor([&] { return one_motor.Last(0) == 255; }, 1s));
    CHECK_FALSE(one_motor.Last(1).has_value());

    // Both sides of the emulated controller are this pad: one must not silence the other
    client->SetVibration(two, Vibration(1.0f, 0.0f, VibrationSide::Left));
    client->SetVibration(two, Vibration(0.0f, 0.0f, VibrationSide::Right));
    CHECK(WaitFor([&] { return two_motors.Last(0) == 255 && two_motors.Last(1) == 0; }, 1s));

    // The server turns a motor off that is not asked for again, so the state is repeated
    REQUIRE(Drain(two_motors));
    two_motors.Forget();
    std::this_thread::sleep_for(1100ms);
    const auto repeated = two_motors.Received();
    CHECK(repeated.size() >= 2 * 2);
    CHECK(repeated.size() <= 2 * 10);
    CHECK(std::ranges::all_of(repeated, [](const Rumble& rumble) {
        return rumble.pad == 0 && rumble.intensity == (rumble.motor == 0 ? 255 : 0);
    }));

    client->SetVibration(two, Vibration(0.0f, 0.0f));
    CHECK(WaitFor([&] { return two_motors.Last(0) == 0 && two_motors.Last(1) == 0; }, 1s));

    // A server that does not answer never gets rumble, nor does a pad of another server
    CHECK_FALSE(client->IsVibrationEnabled(none));
    CHECK(client->SetVibration(none, Vibration(1.0f, 1.0f)) == DriverResult::NotSupported);
    auto stranger = two;
    stranger.port = none.port;
    CHECK(client->SetVibration(stranger, Vibration(1.0f, 1.0f)) == DriverResult::NotSupported);
    CHECK(client->SetVibration(PadIdentifier{}, Vibration(1.0f, 1.0f)) ==
          DriverResult::NotSupported);
    CHECK(no_answer.Received().empty());

    // Closing the client turns a running motor off
    CHECK(client->SetVibration(one, Vibration(1.0f, 1.0f)) == DriverResult::Success);
    CHECK(WaitFor([&] { return one_motor.Last(0) == 255; }, 1s));
    client.reset();
    CHECK(WaitFor([&] { return one_motor.Last(0) == 0; }, 1s));
}

TEST_CASE("DSU vibration stops with the motors and does not come back", "[udp_rumble]") {
    RumbleServer server{2};
    const auto previous_servers = Settings::values.udp_input_servers.GetValue();
    SCOPE_EXIT {
        Settings::values.udp_input_servers.SetValue(previous_servers);
    };
    Settings::values.udp_input_servers.SetValue(fmt::format("127.0.0.1:{}", server.Port()));
    DSU::UDPClient client{"cemuhookudp"};
    const auto pad = FirstPad(server);
    REQUIRE(WaitFor([&] { return client.IsVibrationEnabled(pad); }, 8s));
    client.SetVibration(pad, Vibration(1.0f, 1.0f));
    REQUIRE(WaitFor([&] { return server.Last(0) == 255 && server.Last(1) == 255; }, 1s));

    // A motor that goes away gets a stop, the other one goes on
    server.SetMotors(1);
    CHECK(WaitFor([&] { return server.Last(1) == 0; }, 1s));
    CHECK(WaitFor([&] { return server.Last(0) == 255; }, 1s));

    server.SetMotors(0);
    REQUIRE(WaitFor([&] { return !client.IsVibrationEnabled(pad); }, 8s));
    REQUIRE(Drain(server));
    CHECK(server.Last(0) == 0);
    server.Forget();
    CHECK(client.SetVibration(pad, Vibration(0.0f, 0.0f)) == DriverResult::NotSupported);
    std::this_thread::sleep_for(600ms);
    CHECK(server.Received().empty());

    // This may be another controller, so it is left alone until it gets a vibration
    server.SetMotors(1);
    REQUIRE(WaitFor([&] { return client.IsVibrationEnabled(pad); }, 8s));
    std::this_thread::sleep_for(600ms);
    CHECK(server.Received().empty());
}

TEST_CASE("DSU vibration is not kept for a pad without motors", "[udp_rumble]") {
    RumbleServer server{0};
    const auto previous_servers = Settings::values.udp_input_servers.GetValue();
    SCOPE_EXIT {
        Settings::values.udp_input_servers.SetValue(previous_servers);
    };
    Settings::values.udp_input_servers.SetValue(fmt::format("127.0.0.1:{}", server.Port()));
    DSU::UDPClient client{"cemuhookudp"};
    const auto pad = FirstPad(server);
    REQUIRE(WaitFor([&] { return server.PadRequests() > 0; }, 8s));
    CHECK(client.SetVibration(pad, Vibration(1.0f, 1.0f)) == DriverResult::NotSupported);
    CHECK_FALSE(client.HoldsVibration(pad, VibrationSide::Both));
    server.SetMotors(1);
    REQUIRE(WaitFor([&] { return client.IsVibrationEnabled(pad); }, 8s));
    // Nor is anything sent to a pad that only got a stop, or a vibration too weak for its motors
    CHECK(client.SetVibration(pad, Vibration(0.0f, 0.0f)) == DriverResult::Success);
    CHECK(client.SetVibration(pad, Vibration(1e-6f, 1e-6f)) == DriverResult::Success);
    std::this_thread::sleep_for(600ms);
    CHECK(server.Received().empty());

    // The motors are stopped and forgotten once the server doesn't answer for them any more
    client.SetVibration(pad, Vibration(1.0f, 1.0f));
    REQUIRE(WaitFor([&] { return server.Last(0) == 255; }, 1s));
    server.StopAnswering();
    REQUIRE(WaitFor(
        [&] {
            client.SetVibration(pad, Vibration(1.0f, 1.0f));
            return !client.IsVibrationEnabled(pad);
        },
        12s));
    REQUIRE(Drain(server));
    CHECK(server.Last(0) == 0);
    server.Forget();
    CHECK(client.SetVibration(pad, Vibration(1.0f, 1.0f)) == DriverResult::NotSupported);
    std::this_thread::sleep_for(600ms);
    CHECK(server.Received().empty());
}

TEST_CASE("DSU vibration ends unless it is requested again", "[udp_rumble]") {
    RumbleServer server{1};
    const auto previous_servers = Settings::values.udp_input_servers.GetValue();
    SCOPE_EXIT {
        Settings::values.udp_input_servers.SetValue(previous_servers);
    };
    Settings::values.udp_input_servers.SetValue(fmt::format("127.0.0.1:{}", server.Port()));
    DSU::UDPClient client{"cemuhookudp"};
    const auto pad = FirstPad(server);
    REQUIRE(WaitFor([&] { return client.IsVibrationEnabled(pad); }, 8s));
    const auto vibration = Vibration(1.0f, 1.0f, VibrationSide::Left);
    CHECK_FALSE(client.HoldsVibration(pad, VibrationSide::Left));
    client.SetVibration(pad, vibration);
    CHECK(client.HoldsVibration(pad, VibrationSide::Left));
    CHECK_FALSE(client.HoldsVibration(pad, VibrationSide::Right));
    REQUIRE(WaitFor([&] { return server.Last(0) == 255; }, 1s));

    // EmulatedController passes a vibration that didn't change on only if it is not held
    int renewed = 0;
    WaitFor(
        [&] {
            if (!client.HoldsVibration(pad, VibrationSide::Left)) {
                client.SetVibration(pad, vibration);
                ++renewed;
            }
            return false;
        },
        3s);
    CHECK(renewed >= 1);
    CHECK(renewed <= 3);
    CHECK(std::ranges::all_of(server.Received(),
                              [](const Rumble& rumble) { return rumble.intensity == 255; }));

    // Paused, or vibration turned off: no stop arrives
    CHECK(WaitFor([&] { return server.Last(0) == 0; }, 4s));

    // Another server may answer after a reload: the motors have to be asked for again, and it
    // knows nothing of the vibration
    client.SetVibration(pad, vibration);
    CHECK(client.HoldsVibration(pad, VibrationSide::Left));
    client.ReloadSockets();
    CHECK_FALSE(client.HoldsVibration(pad, VibrationSide::Left));
    CHECK_FALSE(client.IsVibrationEnabled(pad));
    CHECK(client.SetVibration(pad, vibration) == DriverResult::NotSupported);
}
