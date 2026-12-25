// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstring>
#include <mutex>

#include <catch2/catch_test_macros.hpp>

#include "core/hle/service/ldn/lan_discovery.h"
#include "network/room_member.h"

namespace {

class ScanCapDiscovery : public Service::LDN::LANDiscovery {
public:
    std::size_t ScanResultCount() {
        std::scoped_lock lock{packet_mutex};
        return scan_results.size();
    }
};

Network::LDNPacket MakeScanResponse(u16 seed) {
    Service::LDN::NetworkInfo info{};
    // A distinct BSSID per packet so each one is a new scan result entry.
    info.common.bssid = {0x02, 0x00, 0x00, 0x5e, static_cast<u8>(seed >> 8),
                         static_cast<u8>(seed & 0xFF)};

    Network::LDNPacket packet{};
    packet.type = Network::LDNPacketType::ScanResp;
    packet.data.resize(sizeof(info));
    std::memcpy(packet.data.data(), &info, sizeof(info));
    return packet;
}

} // namespace

// Anyone on the LAN or in the room can send ScanResp packets, and scan results are only
// cleared when the next scan starts. The table must stay bounded at 256 networks, while a
// repeat of an already-known network still refreshes its entry.
TEST_CASE("LDN scan results cap at 256 networks", "[core][ldn]") {
    ScanCapDiscovery discovery;

    constexpr std::size_t ScanResultsMax = 256;
    for (std::size_t i = 0; i < ScanResultsMax; ++i) {
        discovery.ReceivePacket(MakeScanResponse(static_cast<u16>(i)));
    }
    REQUIRE(discovery.ScanResultCount() == ScanResultsMax);

    // A 257th distinct network is dropped.
    discovery.ReceivePacket(MakeScanResponse(0x0100));
    REQUIRE(discovery.ScanResultCount() == ScanResultsMax);

    // A repeat of a known BSSID is still accepted (the entry is refreshed, not added).
    discovery.ReceivePacket(MakeScanResponse(0x00));
    REQUIRE(discovery.ScanResultCount() == ScanResultsMax);
}
