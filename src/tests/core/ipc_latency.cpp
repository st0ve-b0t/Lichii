// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <chrono>

#include <catch2/catch_test_macros.hpp>

#include "core/hle/service/ipc_latency.h"

namespace {
using namespace std::chrono_literals;
using namespace Service::IpcLatency;

TEST_CASE("Service latency requires a positive threshold in microseconds", "[ipc_latency]") {
    CHECK(Threshold(nullptr) == 0us);
    for (const char* invalid : {"", "0", "-1", " 1", "1ms", "9999999999999999999999"}) {
        CHECK(Threshold(invalid) == 0us);
    }
    CHECK(Threshold("2500") == 2500us);
}

TEST_CASE("Service latency separates lock acquisition from dispatch", "[ipc_latency]") {
    constexpr Clock::time_point start{};
    const auto locked = start + 400us;
    CHECK_FALSE(Measure(0us, start, locked, start + 2ms));
    CHECK_FALSE(Measure(1ms, start, locked, start + 999us));

    const auto exact = Measure(1ms, start, locked, start + 1ms);
    REQUIRE(exact);
    CHECK(exact->lock == 400us);
    CHECK(exact->dispatch == 600us);

    const auto unlocked = Measure(1ms, start, start, start + 2ms);
    REQUIRE(unlocked);
    CHECK(unlocked->lock == 0us);
    CHECK(unlocked->dispatch == 2ms);
}

TEST_CASE("IPC latency tracing stops at the shared record limit", "[ipc_latency]") {
    TraceBudget budget;
    REQUIRE(budget.HasSpace());
    for (unsigned n = TraceBudget::Limit; n > 0; --n) {
        REQUIRE(budget.TryReserve() == n - 1);
    }
    CHECK_FALSE(budget.HasSpace());
    CHECK_FALSE(budget.TryReserve());
    CHECK_FALSE(budget.TryReserve());
}

} // Anonymous namespace
