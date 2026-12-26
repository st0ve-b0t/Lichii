// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "network/packet.h"

namespace Network {

TEST_CASE("Packet: vector read round-trips a written vector", "[network]") {
    Packet packet;
    const std::vector<u8> sent{1, 2, 3, 4, 5};
    packet.Write(sent);

    std::vector<u8> received;
    packet.Read(received);
    CHECK(packet);
    CHECK(received == sent);
}

TEST_CASE("Packet: vector read takes exactly the remaining bytes", "[network]") {
    Packet packet;
    packet.Write(static_cast<u32>(2));
    packet.Write(static_cast<u8>(7));
    packet.Write(static_cast<u8>(9));

    std::vector<u8> received;
    packet.Read(received);
    CHECK(packet);
    CHECK((received == std::vector<u8>{7, 9}));
}

TEST_CASE("Packet: vector read of an empty vector stays valid", "[network]") {
    Packet packet;
    packet.Write(static_cast<u32>(0));

    std::vector<u8> received;
    packet.Read(received);
    CHECK(packet);
    CHECK(received.empty());
}

TEST_CASE("Packet: vector read rejects a count past the packet", "[network]") {
    Packet packet;
    packet.Write(static_cast<u32>(10));
    packet.Write(static_cast<u8>(1));
    packet.Write(static_cast<u8>(2));

    std::vector<u8> received;
    packet.Read(received);
    CHECK_FALSE(packet);
    CHECK(received.empty());
}

TEST_CASE("Packet: vector read rejects a huge count without allocating", "[network]") {
    Packet packet;
    packet.Write(static_cast<u32>(0xFFFFFFFF));
    packet.Write(static_cast<u8>(1));

    std::vector<u8> received;
    packet.Read(received);
    CHECK_FALSE(packet);
    CHECK(received.empty());
}

TEST_CASE("Packet: vector read keeps short strings", "[network]") {
    // A moderator's ban list: names and addresses are shorter than a std::string.
    const std::vector<std::string> names{"", "a", "Link", "a name of twenty chr"};
    const std::vector<std::string> addresses{"10.0.0.1"};
    Packet packet;
    packet.Write(names);
    packet.Write(addresses);

    std::vector<std::string> received_names;
    std::vector<std::string> received_addresses;
    packet.Read(received_names);
    packet.Read(received_addresses);
    CHECK(packet);
    CHECK(received_names == names);
    CHECK(received_addresses == addresses);
    CHECK(packet.EndOfPacket());
}

TEST_CASE("Packet: vector read rejects more strings than the packet has lengths for",
          "[network]") {
    Packet packet;
    packet.Write(static_cast<u32>(3));
    packet.Write(std::string{});
    packet.Write(std::string{});

    std::vector<std::string> received;
    packet.Read(received);
    CHECK_FALSE(packet);
    CHECK(received.empty());
}

TEST_CASE("Packet: vector read after ignoring past the end fails cleanly", "[network]") {
    Packet packet;
    packet.Append("\x01", 1);
    packet.IgnoreBytes(sizeof(u16)); // past the end, like a truncated message id

    std::vector<u8> received;
    packet.Read(received);
    CHECK_FALSE(packet);
    CHECK(received.empty());
}

} // namespace Network
