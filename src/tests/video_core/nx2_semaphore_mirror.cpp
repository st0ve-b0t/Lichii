// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>

#include <catch2/catch_test_macros.hpp>

#include "video_core/nx2.h"

TEST_CASE("Nx2SemaphoreMirror maps second-page releases to the first page", "[video_core][nx2]") {
    constexpr u64 region = 0x2106027000;
    constexpr u64 other = 0x2106100000;
    Tegra::Nx2ClearSemaphoreRegions();
    CHECK(Tegra::Nx2SemaphoreMirror(region + 0x1010) == 0);

    Tegra::Nx2AddSemaphoreRegion(region);
    CHECK(Tegra::Nx2SemaphoreMirror(region + 0x1000) == region);
    CHECK(Tegra::Nx2SemaphoreMirror(region + 0x1010) == region + 0x10);
    CHECK(Tegra::Nx2SemaphoreMirror(region + 0x1ffc) == region + 0xffc);
    CHECK(Tegra::Nx2SemaphoreMirror(region) == 0);
    CHECK(Tegra::Nx2SemaphoreMirror(region + 0xffc) == 0);
    CHECK(Tegra::Nx2SemaphoreMirror(region + 0x2000) == 0);
    CHECK(Tegra::Nx2SemaphoreMirror(other + 0x1010) == 0);

    Tegra::Nx2AddSemaphoreRegion(other);
    Tegra::Nx2AddSemaphoreRegion(region);
    CHECK(Tegra::Nx2SemaphoreMirror(other + 0x1010) == other + 0x10);
    CHECK(Tegra::Nx2SemaphoreMirror(region + 0x1010) == region + 0x10);

    Tegra::Nx2RemoveSemaphoreRegion(region);
    CHECK(Tegra::Nx2SemaphoreMirror(region + 0x1010) == 0);
    CHECK(Tegra::Nx2SemaphoreMirror(other + 0x1010) == other + 0x10);

    Tegra::Nx2ClearSemaphoreRegions();
    CHECK(Tegra::Nx2SemaphoreMirror(other + 0x1010) == 0);
}


TEST_CASE("Nx2DirectReleaseWords holds the first-page words with direct releases", "[video_core][nx2]") {
    constexpr u64 region = 0x2106027000;
    constexpr u64 other = 0x2106040000;
    auto& words = Tegra::Nx2DirectReleaseWords::Get();
    Tegra::Nx2ClearSemaphoreRegions();
    Tegra::Nx2AddSemaphoreRegion(region);
    Tegra::Nx2AddSemaphoreRegion(other);

    CHECK_FALSE(words.Contains(region));
    // Releases into a second page are the mirror's source.
    words.Note(region + 0x1010);
    CHECK_FALSE(words.Contains(region + 0x10));
    CHECK_FALSE(words.Contains(region + 0x1010));

    words.Note(region);
    words.Note(other + 8);
    CHECK(words.Contains(region));
    CHECK(words.Contains(region + 2));
    CHECK_FALSE(words.Contains(region + 4));

    // A queue made where a destroyed one was gets mirrored releases until it has its own.
    Tegra::Nx2RemoveSemaphoreRegion(region);
    words.Note(region);
    Tegra::Nx2AddSemaphoreRegion(region);
    CHECK_FALSE(words.Contains(region));
    CHECK(words.Contains(other + 8));

    Tegra::Nx2ClearSemaphoreRegions();
    CHECK_FALSE(words.Contains(other + 8));
}

TEST_CASE("Nx2SemaphoreMirror finds every region, past the first 32", "[video_core][nx2]") {
    constexpr u64 base = 0x2106000000;
    constexpr u64 count = 140;
    const auto start = [](u64 index) { return base + index * 0x3000; };
    Tegra::Nx2ClearSemaphoreRegions();
    for (u64 index = 0; index < count; ++index) {
        Tegra::Nx2AddSemaphoreRegion(start(index));
    }
    Tegra::Nx2AddSemaphoreRegion(start(0));
    CHECK(Tegra::g_nx2_semaphore_regions.size() == count);
    for (u64 index = 0; index < count; ++index) {
        CAPTURE(index);
        CHECK(Tegra::Nx2SemaphoreMirror(start(index) + 0x1010) == start(index) + 0x10);
        CHECK(Tegra::Nx2InSemaphoreFirstPage(start(index) + 0x10));
        CHECK(Tegra::Nx2SemaphoreMirror(start(index) + 0x2000) == 0);
        CHECK_FALSE(Tegra::Nx2InSemaphoreFirstPage(start(index) + 0x2000));
    }

    Tegra::Nx2RemoveSemaphoreRegion(start(count - 1));
    CHECK(Tegra::Nx2SemaphoreMirror(start(count - 1) + 0x1010) == 0);
    CHECK(Tegra::Nx2SemaphoreMirror(start(count - 2) + 0x1010) == start(count - 2) + 0x10);
    Tegra::Nx2ClearSemaphoreRegions();
    CHECK(Tegra::Nx2SemaphoreMirror(start(40) + 0x1010) == 0);
}
