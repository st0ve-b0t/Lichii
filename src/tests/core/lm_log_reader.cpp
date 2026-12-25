// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include "core/hle/service/lm/lm_log_reader.h"

namespace LogReader = Service::LM::LogReader;

TEST_CASE("lm LEB128 reads stop at the end of the data", "[core][lm]") {
    const std::vector<u8> data{0x05, 0x80, 0x01, 0x80};
    std::size_t offset = 0;
    CHECK(LogReader::ReadLeb128(data, offset) == 5);
    CHECK(offset == 1);
    CHECK(LogReader::ReadLeb128(data, offset) == 0x80);
    CHECK(offset == 3);
    // A number whose last byte asks for another one, then nothing at all.
    CHECK_FALSE(LogReader::ReadLeb128(data, offset).has_value());
    CHECK_FALSE(LogReader::ReadLeb128(data, offset).has_value());
    CHECK(offset == data.size());

    std::size_t at_end = data.size();
    CHECK_FALSE(LogReader::ReadLeb128(data, at_end).has_value());
    std::size_t past_end = data.size() + 10;
    CHECK_FALSE(LogReader::ReadLeb128(data, past_end).has_value());
}

TEST_CASE("lm string reads are cut at the end of the data", "[core][lm]") {
    const std::vector<u8> data{'a', 'b', 'c', 'd'};
    std::size_t offset = 1;
    CHECK(LogReader::ReadString(data, offset, 2) == "bc");
    CHECK(offset == 3);

    // A length far past the data gives what is left, not a huge allocation.
    CHECK(LogReader::ReadString(data, offset, ~0ULL) == "d");
    CHECK(offset == data.size());
    CHECK(LogReader::ReadString(data, offset, ~0ULL) == "");
    CHECK(offset == data.size());

    std::size_t past_end = data.size() + 5;
    CHECK(LogReader::ReadString(data, past_end, 3) == "");
    CHECK_FALSE(LogReader::ReadString(data, offset, 0).has_value());
}

TEST_CASE("lm integer reads need a chunk of the right size inside the data", "[core][lm]") {
    const std::array<u8, 6> data{1, 0, 0, 0, 9, 9};
    std::size_t offset = 0;
    CHECK(LogReader::ReadInteger<u32>(data, offset, 4) == 1u);
    CHECK(offset == 4);

    // Two bytes left, a u32 does not fit.
    CHECK_FALSE(LogReader::ReadInteger<u32>(data, offset, 4).has_value());
    CHECK(offset == 4);

    // Wrong declared size, even with room.
    offset = 0;
    CHECK_FALSE(LogReader::ReadInteger<u32>(data, offset, 8).has_value());
    CHECK_FALSE(LogReader::ReadInteger<u64>(data, offset, 4).has_value());

    std::size_t past_end = data.size() + 1;
    CHECK_FALSE(LogReader::ReadInteger<u32>(data, past_end, 4).has_value());
}
