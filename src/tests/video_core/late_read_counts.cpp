// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "video_core/late_read_counts.h"

TEST_CASE("Writes over what an unplayed draw reads are counted", "[video_core][late_read_counts]") {
    VideoCommon::LateReadCounts counts;
    u64 played = 0;
    const auto hit = [&](DAddr begin, u64 size) {
        const u64 before = counts.hits;
        counts.Write(begin, size, [&] { return played; });
        return counts.hits != before;
    };
    CHECK_FALSE(hit(0x1000, 4));
    counts.Read(0x10ff0, 0x20, 1); // across a page
    CHECK(hit(0x10ffc, 4));
    CHECK(hit(0x1100c, 4));
    CHECK(hit(0x10000, 0x2000));
    // Beside it, on the same pages.
    CHECK_FALSE(hit(0x10fec, 4));
    CHECK_FALSE(hit(0x11010, 4));

    // A range over many pages, read again by a later draw.
    counts.Read(0x100000, 0x20000, 2);
    counts.Read(0x100000, 0x20000, 3);
    CHECK(hit(0x11fffc, 4));
    CHECK_FALSE(hit(0x120000, 4));

    played = 2;
    CHECK(hit(0x100000, 4));
    CHECK_FALSE(hit(0x10ffc, 4));
    played = 3;
    CHECK_FALSE(hit(0x100000, 4));
    CHECK(counts.writes == 11);
    CHECK(counts.ranges_lost == 0);

    for (u32 i = 0; i <= VideoCommon::LateReadCounts::NumLarge; ++i) {
        counts.Read(0x1000000 + i * 0x100000, 0x10000, 4);
    }
    CHECK(counts.ranges_lost == 1);
}
