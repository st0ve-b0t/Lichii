// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "audio_core/renderer/memory/memory_pool_info.h"

// MemoryPoolInfo::Contains checks a guest address and size against the pool. The sums must
// not wrap: a huge guest size used to pass the check and map a transfer the pool cannot hold.

TEST_CASE("Audio renderer pool Contains bounds a range in the pool", "[audio_core]") {
    AudioCore::Renderer::MemoryPoolInfo pool{};
    pool.SetCpuAddress(0x1000, 0x100);

    REQUIRE(pool.Contains(0x1000, 0x100));
    REQUIRE(pool.Contains(0x1000, 1));
    REQUIRE(pool.Contains(0x10FF, 1));
    REQUIRE_FALSE(pool.Contains(0x1000, 0x101));
    REQUIRE_FALSE(pool.Contains(0x0FFF, 1));
    REQUIRE_FALSE(pool.Contains(0x1100, 1));
}

TEST_CASE("Audio renderer pool Contains does not wrap", "[audio_core]") {
    AudioCore::Renderer::MemoryPoolInfo pool{};
    pool.SetCpuAddress(0x1000, 0x100);

    // address + size wraps to 0xF00, below the pool end: the old sum-based check accepted it.
    REQUIRE_FALSE(pool.Contains(0x1000, 0xFFFFFFFFFFFFFF00ULL));
    // The address itself is far past the pool, and the sum wraps into it.
    REQUIRE_FALSE(pool.Contains(0xFFFFFFFFFFFFFF80ULL, 0x1000));
    // Zero size at the pool base is in bounds; one past the end is not.
    REQUIRE(pool.Contains(0x1000, 0));
    REQUIRE_FALSE(pool.Contains(0x1100, 0xFFFFFFFFFFFFFFF0ULL));
}
