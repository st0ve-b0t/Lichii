// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <chrono>
#include <memory>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "common/cpu_features.h"
#include "common/uuid.h"
#include "core/core_timing.h"
#include "core/hle/kernel/k_shared_memory.h"
#include "core/hle/service/psc/time/manager.h"
#include "core/hle/service/psc/time/service_manager.h"
#include "core/hle/service/server_manager.h"
#include "tests/audio_core/sysmix_test_context.h"

using namespace Service::PSC::Time;

TEST_CASE("The clocks that a game reads move over the time that the host slept", "[core][time]") {
    using namespace std::chrono_literals;

    SysmixTests::Context context;
    auto& system = context.system;
    Service::ServerManager server{system};
    server.SkipLoop();
    const auto time = std::make_shared<TimeManager>(system);
    ServiceManager service{system, time, &server};

    const auto& shared = *reinterpret_cast<const SharedMemoryStruct*>(
        system.Kernel().GetTimeSharedMem().GetPointer());
    const auto read = [](const auto& entry) { return entry.m_value[entry.m_counter % 2]; };

    const auto source_id = Common::UUID::MakeRandomWithSeed(1);
    constexpr s64 before = std::chrono::nanoseconds{1000h}.count();
    constexpr s64 after = before + std::chrono::nanoseconds{10min}.count();
    // The service adds this offset to every base time that it gets.
    const s64 offset = GENERATE(0, 1, -1) * std::chrono::nanoseconds{1h}.count();
    REQUIRE(service.SetupStandardSteadyClockCore(false, source_id, before - offset, offset, 0)
                .IsSuccess());
    REQUIRE(read(shared.steady_time_points).time_point == before);
    REQUIRE(read(shared.continuous_adjustment_time_points).lower == before);
    // The game reads the clock from memory, so the service hasn't seen this time pass.
    system.CoreTiming().AddTicks(120 * Common::WallClock::CPUTickFreq);
    u64 ticks = system.CoreTiming().GetClockTicks();

    SECTION("A sleep moves both of them at once") {
        service.StepStandardSteadyClockBaseTime(after - offset);

        const auto adjustment = read(shared.continuous_adjustment_time_points);
        CHECK(read(shared.steady_time_points).time_point == after);
        CHECK(adjustment.lower == after);
        CHECK(adjustment.upper == after);
        CHECK(adjustment.diff_scale == 0);
        CHECK(adjustment.clock_source_id == source_id);
    }

    SECTION("A sleep finishes a gap that a regular update began to close") {
        REQUIRE(service.SetStandardSteadyClockBaseTime(after - offset).IsSuccess());
        service.StepStandardSteadyClockBaseTime(after - offset);

        CHECK(read(shared.steady_time_points).time_point == after);
        CHECK(read(shared.continuous_adjustment_time_points).lower == after);
    }

    SECTION("The regular update still closes a gap slowly") {
        REQUIRE(service.SetStandardSteadyClockBaseTime(after - offset).IsSuccess());

        const auto adjustment = read(shared.continuous_adjustment_time_points);
        CHECK(read(shared.steady_time_points).time_point == after);
        CHECK(adjustment.lower == before);
        CHECK(adjustment.upper == after);
        CHECK(adjustment.diff_scale == 55);
    }

    SECTION("A sleep never moves them back") {
        service.StepStandardSteadyClockBaseTime(before - offset -
                                                std::chrono::nanoseconds{30s}.count());

        CHECK(read(shared.steady_time_points).time_point == before);
        CHECK(read(shared.continuous_adjustment_time_points).lower == before);
    }

    SECTION("A sleep never moves them back after a regular update that kept them in place") {
        const s64 earlier = before - offset - std::chrono::nanoseconds{30s}.count();
        REQUIRE(service.SetStandardSteadyClockBaseTime(before - offset).IsSuccess());
        REQUIRE(service.SetStandardSteadyClockBaseTime(earlier).IsSuccess());
        REQUIRE(read(shared.steady_time_points).time_point == before);

        system.CoreTiming().AddTicks(120 * Common::WallClock::CPUTickFreq);
        ticks = system.CoreTiming().GetClockTicks();
        service.StepStandardSteadyClockBaseTime(earlier);

        CHECK(read(shared.steady_time_points).time_point == before);
    }

    CHECK(system.CoreTiming().GetClockTicks() == ticks);
}
