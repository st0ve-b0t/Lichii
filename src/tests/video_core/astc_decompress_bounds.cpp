// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/common_types.h"
#include "video_core/textures/astc.h"

namespace {

constexpr u8 Sentinel = 0xA5;

// A void-extent block: decodes to one constant colour (transparent black here) without reading
// anything but its 16 bytes.
constexpr std::array<u8, 16> VoidExtentBlock{0xFC, 0xFD, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF,
                                             0,    0,    0,    0,    0,    0,    0,    0};

std::vector<u8> Blocks(size_t count) {
    std::vector<u8> data;
    for (size_t i = 0; i < count; ++i) {
        data.insert(data.end(), VoidExtentBlock.begin(), VoidExtentBlock.end());
    }
    return data;
}

bool Untouched(const std::vector<u8>& buffer) {
    return std::all_of(buffer.begin(), buffer.end(), [](u8 byte) { return byte == Sentinel; });
}

} // namespace

TEST_CASE("ASTC Decompress fills the output for a matching grid", "[video_core]") {
    // 8x8 texels in 4x4 blocks is 4 blocks and 256 output bytes.
    const std::vector<u8> data = Blocks(4);
    std::vector<u8> output(8 * 8 * 4, Sentinel);
    Tegra::Texture::ASTC::Decompress(data, 8, 8, 1, 4, 4, output);
    REQUIRE(std::none_of(output.begin(), output.end(), [](u8 byte) { return byte == Sentinel; }));
}

TEST_CASE("ASTC Decompress rejects grids the buffers cannot hold", "[video_core]") {
    using Tegra::Texture::ASTC::Decompress;

    SECTION("input shorter than the block grid") {
        const std::vector<u8> data = Blocks(1);
        std::vector<u8> output(8 * 8 * 4, Sentinel);
        Decompress(data, 8, 8, 1, 4, 4, output);
        REQUIRE(Untouched(output));
    }
    SECTION("output shorter than the texture") {
        const std::vector<u8> data = Blocks(4);
        std::vector<u8> output(8 * 8 * 4 - 4, Sentinel);
        Decompress(data, 8, 8, 1, 4, 4, output);
        REQUIRE(Untouched(output));
    }
    SECTION("depth larger than the buffers cover") {
        const std::vector<u8> data = Blocks(4);
        std::vector<u8> output(8 * 8 * 4, Sentinel);
        Decompress(data, 8, 8, 64, 4, 4, output);
        REQUIRE(Untouched(output));
    }
    SECTION("block sizes of zero and above 12") {
        const std::vector<u8> data = Blocks(4);
        std::vector<u8> output(8 * 8 * 4, Sentinel);
        Decompress(data, 8, 8, 1, 0, 4, output);
        Decompress(data, 8, 8, 1, 4, 0, output);
        Decompress(data, 8, 8, 1, 13, 4, output);
        Decompress(data, 8, 8, 1, 4, 200, output);
        REQUIRE(Untouched(output));
    }
    SECTION("dimensions whose products wrap 32 bits") {
        const std::vector<u8> data = Blocks(4);
        std::vector<u8> output(8 * 8 * 4, Sentinel);
        Decompress(data, 0x10000, 0x10000, 1, 4, 4, output);
        Decompress(data, 0xFFFFFFF0u, 0xFFFFFFF0u, 1, 12, 12, output);
        REQUIRE(Untouched(output));
    }
}
