// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <string>

#include <catch2/catch_test_macros.hpp>

#include "video_core/nx2_list_reads.h"

using Tegra::Nx2ListIndirect::ListReadPath;
using Tegra::Nx2ListIndirect::ListReads;
using Tegra::Nx2ListIndirect::ListReadTimer;

TEST_CASE("List reads are counted by what their words fed", "[video_core]") {
    ListReads reads;
    REQUIRE(reads.Take(8) == "none");

    reads.Note({"new", 0, 0, 0}, ListReadPath::AtOnce, 1'000'000, 0x20010000);
    reads.Note({"3D", 0xe62, 2, 2}, ListReadPath::Waited, 2'500'000, 7);
    reads.Note({"3D", 0xe62, 2, 2}, ListReadPath::AtOnce, 0, 0);
    reads.Note({"3D", 0xe62, 2, 2}, ListReadPath::Flushed, 500'000, 3);
    CHECK(reads.Take(8) ==
          "3D 0xe62 (2 of 2 words due): 1 at once (0.0 ms), 1 waited for the copy (2.5 ms), 1 "
          "after a flush (0.5 ms), first word 0 in 1, at most 0x7 | new commands: 1 at once (1.0 "
          "ms), 0 waited for the copy (0.0 ms), 0 after a flush (0.0 ms)");
    CHECK(reads.Take(8) == "none");

    reads.Note({"3D", 0xe62, 2, 2}, ListReadPath::AtOnce, 0, 1);
    reads.Note({"3D", 0xe62, 2, 2}, ListReadPath::AtOnce, 0, 1);
    reads.Note({"compute", 0xe62, 2, 2}, ListReadPath::Waited, 3'000'000, 1);
    reads.Note({"3D", 0xe62, 3, 2}, ListReadPath::Waited, 1'000'000, 1);
    const std::string text = reads.Take(1);
    CHECK(text.starts_with("3D 0xe62 (2 of 2 words due): 2 at once"));
    CHECK(text.ends_with(" | 2 other kinds: 0 at once (0.0 ms), 2 waited for the copy (4.0 ms), 0 "
                         "after a flush (0.0 ms)"));
}

TEST_CASE("A list read is timed from its first try", "[video_core]") {
    ListReadTimer timer;
    CHECK_FALSE(timer.Finish(0x1000, 5));

    timer.Start(0x1000, 10);
    timer.Suspended();
    timer.Start(0x1000, 50); // Parsed again after the copy
    const auto waited = timer.Finish(0x1000, 60);
    REQUIRE(waited);
    CHECK(waited->first == 50);
    CHECK(waited->second);
    CHECK_FALSE(timer.Finish(0x1000, 70));

    // One left behind does not count for the next entry.
    timer.Start(0x1000, 10);
    timer.Suspended();
    timer.Start(0x2000, 80);
    const auto at_once = timer.Finish(0x2000, 81);
    REQUIRE(at_once);
    CHECK(at_once->first == 1);
    CHECK_FALSE(at_once->second);

    timer.Start(0x3000, 90);
    timer.Cancel();
    CHECK_FALSE(timer.Finish(0x3000, 95));
}
