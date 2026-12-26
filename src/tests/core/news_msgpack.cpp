// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/hle/service/bcat/news/msgpack.h"

// The News service skips over game-supplied msgpack data. A container nests one level per
// input byte, so the skip path must cap its recursion instead of overflowing the stack.

TEST_CASE("News MsgPack skips a shallow message", "[core][news]") {
    // [[['hello']]] followed by the map {1: 2}.
    std::vector<u8> data{0x91, 0x91, 0x91, 0xA5, 'h', 'e', 'l', 'l', 'o', 0x81, 0x01, 0x02};
    Service::News::MsgPack::Reader reader{data};
    REQUIRE(reader.SkipAll());
}

TEST_CASE("News MsgPack rejects a deeply nested message", "[core][news]") {
    // 300 levels of one-element arrays around nil.
    std::vector<u8> data(300, 0x91);
    data.push_back(0xC0);
    Service::News::MsgPack::Reader reader{data};
    REQUIRE_FALSE(reader.SkipAll());
}
