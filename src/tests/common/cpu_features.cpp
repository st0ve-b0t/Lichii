// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "common/cpu_features.h"

#ifdef ARCHITECTURE_x86_64

#include <fstream>
#include <string>

TEST_CASE("The TSC is usable while Linux lists it, whichever clock is current", "[common][clock]") {
    CHECK(Common::ListsTsc("tsc hpet acpi_pm \n"));
    CHECK(Common::ListsTsc("tsc kvm-clock \n"));
    CHECK(Common::ListsTsc("hpet acpi_pm tsc"));
    CHECK(Common::ListsTsc("tsc"));
}

TEST_CASE("The TSC is not usable once Linux took it off the list", "[common][clock]") {
    CHECK_FALSE(Common::ListsTsc("hpet acpi_pm \n"));
    CHECK_FALSE(Common::ListsTsc("acpi_pm"));
    CHECK_FALSE(Common::ListsTsc("hyperv_clocksource_tsc_page acpi_pm \n"));
    CHECK_FALSE(Common::ListsTsc("tsc-early hpet \n"));
    CHECK_FALSE(Common::ListsTsc(" \n"));
    CHECK_FALSE(Common::ListsTsc(""));
}

TEST_CASE("The GPU tick follows the system clock however long the host has been up",
          "[common][clock]") {
    const Common::WallClock clock{false, 0};
    const s64 before = clock.GetTimeNS().count();
    const s64 tick = clock.GetGPUTick();
    const s64 after = clock.GetTimeNS().count();
    CHECK(tick >= before / 625 * 384);
    CHECK(tick <= (after / 625 + 1) * 384);
}

#ifdef __linux__
TEST_CASE("The host clock leaves a TSC that this Linux rejected", "[common][clock]") {
    std::ifstream file{"/sys/devices/system/clocksource/clocksource0/available_clocksource"};
    std::string clock_sources;
    if (!std::getline(file, clock_sources) || Common::ListsTsc(clock_sources)) {
        SKIP("This Linux did not reject the TSC");
    }
    CHECK_FALSE(Common::g_wall_clock.IsNative());
}
#endif

#endif
