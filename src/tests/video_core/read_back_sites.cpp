// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <string>

#include <catch2/catch_test_macros.hpp>

#include "video_core/read_back_sites.h"

using namespace VideoCore::ReadBackSites;

TEST_CASE("Read-back sites: reads alike count as one, most time first", "[video_core]") {
    Sites sites;
    const Write dispatch{.program = 0x4200, .size = 64, .writer = Writer::Dispatch};
    for (u64 i = 0; i < 3; ++i) {
        sites.Note({.address = 0x12000 + i * 0x1000,
                    .size = 8,
                    .ns = 2'000'000,
                    .thread = 80,
                    .write = dispatch,
                    .split = {100'000, 200'000, 500'000, 1'000'000, 4},
                    .foretold = i != 0});
    }
    sites.Note({.address = 0x50000, .size = 4, .ns = 7'000'000, .write = {.writer = Writer::Draw}});
    // Another thread is another site.
    sites.Note({.address = 0x12000, .size = 8, .ns = 1'000, .thread = 81, .write = dispatch});
    const auto lines = sites.Take();
    REQUIRE(lines.size() == 3);
    REQUIRE(lines[0].starts_with("draw 0x0 read by a host thread: 1 reads"));
    REQUIRE(lines[1] ==
            "dispatch 0x4200 read by t80: 3 reads (2 foretold) of 24 bytes, 6.0 ms (longest 2.00): "
            "0.3 until recorded, 0.6 until flushed, 1.5 in the submit thread, 3.0 on the GPU with "
            "4.0 submissions to finish, 0.6 other | 3 pages in [0x12000, 0x14008), written up to 64 "
            "bytes at once");
    REQUIRE(lines[2].find("t81") != std::string::npos);
    REQUIRE(sites.Take().empty());
}

TEST_CASE("Read-back sites stay bounded and lose no read", "[video_core]") {
    Sites sites;
    for (u64 i = 0; i < 1000; ++i) {
        sites.Note({.address = i << 12, .size = 4, .ns = 1'000'000, .thread = i + 1});
    }
    const auto lines = sites.Take();
    REQUIRE(lines.size() == Sites::Shown + 1);
    // The last slot holds everything past the bound.
    REQUIRE(lines[0].starts_with("more sites, first"));
    REQUIRE(lines[0].find("937 reads") != std::string::npos);
    REQUIRE(lines.back() == "54 more sites: 54 reads, 54.0 ms");
}
