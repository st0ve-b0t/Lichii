// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <span>

#include <catch2/catch_test_macros.hpp>

#include "core/file_sys/system_archive/time_zone_binary.h"
#include "core/file_sys/vfs/vfs.h"
#include "core/hle/service/psc/time/time_zone.h"

using namespace Service::PSC::Time;

namespace {
u32 ToPosix(TimeZone& time_zone, std::array<s64, 2>& out, const CalendarTime& calendar) {
    u32 count{};
    out = {};
    REQUIRE(time_zone.ToPosixTimeWithMyRule(count, out, out.size(), calendar) == ResultSuccess);
    return count;
}
} // namespace

TEST_CASE("ToPosixTime returns both times in the repeated hour after a DST fall-back",
          "[time]") {
    const auto file =
        FileSys::SystemArchive::TimeZoneBinary()->GetFileRelative("zoneinfo/America/Los_Angeles");
    REQUIRE(file != nullptr);
    const auto binary = file->ReadAllBytes();

    TimeZone time_zone;
    REQUIRE(time_zone.ParseBinary(LocationName{}, binary) == ResultSuccess);
    time_zone.SetInitialized();

    std::array<s64, 2> out{};
    REQUIRE(ToPosix(time_zone, out, {2026, 11, 1, 1, 30, 0}) == 2);
    CHECK(out[0] == 1793521800);
    CHECK(out[1] == 1793525400);

    REQUIRE(ToPosix(time_zone, out, {2026, 11, 1, 0, 0, 0}) == 1);
    CHECK(out[0] == 1793516400);
    REQUIRE(ToPosix(time_zone, out, {2026, 11, 1, 2, 0, 0}) == 1);
    CHECK(out[0] == 1793527200);

    CHECK(ToPosix(time_zone, out, {2026, 3, 8, 2, 30, 0}) == 0);
}

TEST_CASE("ToPosixTime refuses an empty output buffer instead of writing past it", "[time]") {
    const auto file =
        FileSys::SystemArchive::TimeZoneBinary()->GetFileRelative("zoneinfo/America/Los_Angeles");
    REQUIRE(file != nullptr);
    const auto binary = file->ReadAllBytes();

    TimeZone time_zone;
    REQUIRE(time_zone.ParseBinary(LocationName{}, binary) == ResultSuccess);
    time_zone.SetInitialized();

    constexpr s64 sentinel = 0x5a5a5a5a;
    // The handler gets the guest buffer as a span; a guest that passes nothing leaves it empty
    // and pointing at whatever follows. The sentinel stands in for that memory.
    std::array<s64, 2> memory{sentinel, sentinel};
    const std::span<s64> empty{memory.data() + 1, std::size_t{0}};
    u32 count{7};
    CHECK(time_zone.ToPosixTimeWithMyRule(count, empty, empty.size(), {2026, 6, 1, 12, 0, 0}) ==
          ResultInvalidArgument);
    CHECK(memory[1] == sentinel);

    count = 0;
    std::array<s64, 1> one{};
    CHECK(time_zone.ToPosixTimeWithMyRule(count, one, one.size(), {2026, 6, 1, 12, 0, 0}) ==
          ResultSuccess);
    CHECK(count == 1);
}
