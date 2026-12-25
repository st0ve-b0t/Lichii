// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <stop_token>

#include <catch2/catch_test_macros.hpp>

#include "video_core/host1x/syncpoint_manager.h"

using Tegra::Host1x::SyncpointManager;

namespace {
// Way past the table: an unchecked index into the syncpoint arrays faults outright.
constexpr u32 FarId = 0x40000000;
// One past the last valid id: an unchecked index lands on adjacent members and silently
// reads or corrupts them.
constexpr u32 EdgeId = SyncpointManager::NUM_MAX_SYNCPOINTS;
} // namespace

TEST_CASE("Syncpoint value reads reject out-of-range ids", "[video_core][syncpoint_invalid_ids]") {
    SyncpointManager manager;
    REQUIRE(manager.GetGuestSyncpointValue(FarId) == 0);
    REQUIRE(manager.GetHostSyncpointValue(FarId) == 0);
    REQUIRE(manager.GetGuestSyncpointValue(EdgeId) == 0);
    REQUIRE(manager.GetHostSyncpointValue(EdgeId) == 0);
}

TEST_CASE("Syncpoint readiness treats out-of-range ids as reached",
          "[video_core][syncpoint_invalid_ids]") {
    SyncpointManager manager;
    REQUIRE(manager.IsReadyGuest(FarId, 1));
    REQUIRE(manager.IsReadyHost(FarId, 1));
    REQUIRE(manager.IsReadyGuest(EdgeId, 1));
    REQUIRE(manager.IsReadyHost(EdgeId, 1));
}

TEST_CASE("Syncpoint actions on out-of-range ids run at once with a zero handle",
          "[video_core][syncpoint_invalid_ids]") {
    SyncpointManager manager;
    u32 calls{};
    const auto guest = manager.RegisterGuestAction(FarId, 1, [&] { ++calls; });
    const auto host = manager.RegisterHostAction(EdgeId, 1, [&] { ++calls; });
    REQUIRE(guest == 0);
    REQUIRE(host == 0);
    REQUIRE(calls == 2);
    // Their deregisters, and any deregister against an out-of-range id, are no-ops.
    manager.DeregisterGuestAction(FarId, guest);
    manager.DeregisterHostAction(EdgeId, host);
    manager.DeregisterGuestAction(EdgeId, 12345);
    manager.DeregisterHostAction(FarId, 6789);
}

TEST_CASE("Syncpoint waits on out-of-range ids return at once",
          "[video_core][syncpoint_invalid_ids]") {
    SyncpointManager manager;
    manager.WaitGuest(FarId, 1);
    manager.WaitHost(EdgeId, 1);
    std::stop_source source;
    REQUIRE(manager.WaitHost(FarId, 1, source.get_token()));
}

TEST_CASE("Syncpoint manager still serves valid ids after guarding",
          "[video_core][syncpoint_invalid_ids]") {
    SyncpointManager manager;
    constexpr u32 last = SyncpointManager::NUM_MAX_SYNCPOINTS - 1;
    manager.IncrementGuest(FarId);
    manager.IncrementHost(FarId);
    manager.IncrementGuest(last);
    manager.IncrementHost(last);
    REQUIRE(manager.GetGuestSyncpointValue(last) == 1);
    REQUIRE(manager.GetHostSyncpointValue(last) == 1);
    REQUIRE(manager.IsReadyGuest(last, 1));
    REQUIRE(manager.IsReadyHost(last, 1));
    REQUIRE_FALSE(manager.IsReadyGuest(0, 1));
    REQUIRE_FALSE(manager.IsReadyHost(0, 1));
}
