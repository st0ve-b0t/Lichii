// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "core/hle/service/mii/types/raw_data.h"

// Regression tests for the Ver3 table lookups. A Ver3 color is a 3-bit field read from a
// guest or an amiibo, so it can be 0 to 7, but the eye table holds 6 entries, the mouth
// table 5 and the glass table 7. The FromVer3 helpers take a u8 from a StoreData field or
// the guest's SetRegisterInfoPrivate data. An index past a table must fall back to the
// first entry instead of reading past the array.

TEST_CASE("Mii: Ver3 color lookups clamp an index past the table", "[core][mii]") {
    using namespace Service::Mii::RawData;

    // Indices within a table still resolve to that entry.
    REQUIRE(GetEyeColorFromVer3(0) == GetEyeColorFromVer3(0));
    REQUIRE(GetEyeColorFromVer3(5) == static_cast<Service::Mii::CommonColor>(0xD));

    // The eye table holds 6 entries, so 6 and 7 fall back to the first entry.
    REQUIRE(GetEyeColorFromVer3(6) == GetEyeColorFromVer3(0));
    REQUIRE(GetEyeColorFromVer3(7) == GetEyeColorFromVer3(0));

    // The mouth table holds 5 entries.
    REQUIRE(GetMouthColorFromVer3(5) == GetMouthColorFromVer3(0));
    REQUIRE(GetMouthColorFromVer3(7) == GetMouthColorFromVer3(0));

    // The glass table holds 7 entries.
    REQUIRE(GetGlassColorFromVer3(7) == GetGlassColorFromVer3(0));

    // A 3-bit field cannot exceed 7, but a wider corrupted value must clamp too.
    REQUIRE(GetFacelineColorFromVer3(0xFF) == GetFacelineColorFromVer3(0));
    REQUIRE(GetHairColorFromVer3(0xFF) == GetHairColorFromVer3(0));
}

TEST_CASE("Mii: FromVer3 u8 lookups clamp a value past the enum", "[core][mii]") {
    using namespace Service::Mii::RawData;

    // These take a u8 cast from a StoreData field, so any value 0-255 can arrive.
    REQUIRE(FromVer3GetFacelineColor(0xFF) == FromVer3GetFacelineColor(0));
    REQUIRE(FromVer3GetHairColor(0xFF) == FromVer3GetHairColor(0));
    REQUIRE(FromVer3GetEyeColor(0xFF) == FromVer3GetEyeColor(0));
    REQUIRE(FromVer3GetMouthlineColor(0xFF) == FromVer3GetMouthlineColor(0));
    REQUIRE(FromVer3GetGlassColor(0xFF) == FromVer3GetGlassColor(0));
    REQUIRE(FromVer3GetGlassType(0xFF) == FromVer3GetGlassType(0));
}
