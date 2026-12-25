// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>

#include "audio_core/renderer/nodes/edge_matrix.h"

// EdgeMatrix::Connect/Disconnect/Connected index the matrix as count*id + destination_id.
// The ids come from the guest, so out-of-range ids must not read or write past the matrix.

TEST_CASE("Audio renderer edge matrix connects in-range ids", "[audio_core]") {
    std::array<u8, 4> backing{};
    AudioCore::Renderer::EdgeMatrix matrix{};
    matrix.Initialize(backing, backing.size(), 2);

    REQUIRE_FALSE(matrix.Connected(0, 1));
    matrix.Connect(0, 1);
    REQUIRE(matrix.Connected(0, 1));
    REQUIRE_FALSE(matrix.Connected(1, 0));
    matrix.Disconnect(0, 1);
    REQUIRE_FALSE(matrix.Connected(0, 1));
}

TEST_CASE("Audio renderer edge matrix rejects out-of-range ids", "[audio_core]") {
    std::array<u8, 4> backing{};
    AudioCore::Renderer::EdgeMatrix matrix{};
    matrix.Initialize(backing, backing.size(), 2);

    matrix.Connect(2, 0);
    matrix.Connect(0, 2);
    matrix.Connect(0xFFFFFFFF, 1);
    matrix.Disconnect(2, 1);
    matrix.Disconnect(1, 2);

    REQUIRE_FALSE(matrix.Connected(2, 0));
    REQUIRE_FALSE(matrix.Connected(0, 2));
    REQUIRE_FALSE(matrix.Connected(0xFFFFFFFF, 1));
    // The in-range cells are untouched.
    REQUIRE(std::all_of(backing.begin(), backing.end(), [](u8 v) { return v == 0; }));
}
