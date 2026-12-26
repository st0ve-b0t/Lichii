// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cstring>
#include <random>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>

#include "common/alignment.h"
#include "common/common_types.h"
#include "common/div_ceil.h"
#include "video_core/surface.h"
#include "video_core/texture_cache/decode_bc.h"
#include "video_core/texture_cache/decode_etc.h"
#include "video_core/texture_cache/image_info.h"
#include "video_core/texture_cache/util.h"

namespace {

using VideoCommon::BufferImageCopy;
using VideoCommon::ImageInfo;
using VideoCommon::ImageType;
using VideoCore::Surface::BytesPerBlock;
using VideoCore::Surface::PixelFormat;

struct KnownBlock {
    std::string_view name;
    PixelFormat format;
    std::array<u8, 16> block;
    std::array<u32, 16> texels; ///< Little endian, by rows.
};

// Decoded with detex (https://github.com/hglm/detex), a decoder of its own.
constexpr std::array KNOWN_BLOCKS{
    KnownBlock{"individual",
               PixelFormat::ETC2_RGB_UNORM,
               {0xbf, 0xc4, 0x0e, 0x39, 0x34, 0x26, 0x76, 0xb7},
               {0xff11ddcc, 0xff11ddcc, 0xff05d1c0, 0xff00bbaa, 0xff00bbaa, 0xff00bbaa, 0xff11ddcc,
                0xff00bbaa, 0xff840095, 0xffff65ff, 0xff840095, 0xffffaeff, 0xffff65ff, 0xffffaeff,
                0xffff65ff, 0xffff65ff}},
    KnownBlock{"differential",
               PixelFormat::ETC2_RGB_UNORM,
               {0x4b, 0x93, 0x18, 0xb2, 0x2e, 0x52, 0x50, 0xcb},
               {0xff68e49a, 0xff007c32, 0xff2abf75, 0xff54e99f, 0xff004400, 0xff30ac62, 0xff069b51,
                0xff069b51, 0xff30ac62, 0xff004400, 0xff069b51, 0xff54e99f, 0xff68e49a, 0xff68e49a,
                0xff069b51, 0xff2abf75}},
    KnownBlock{"T",
               PixelFormat::ETC2_RGB_UNORM,
               {0x0c, 0xf2, 0xb2, 0x2f, 0x17, 0x52, 0xb0, 0x2a},
               {0xff22ff44, 0xff2222bb, 0xff2222bb, 0xff00007b, 0xff00007b, 0xff6262fb, 0xff2222bb,
                0xff6262fb, 0xff22ff44, 0xff2222bb, 0xff2222bb, 0xff22ff44, 0xff6262fb, 0xff22ff44,
                0xff22ff44, 0xff6262fb}},
    KnownBlock{"H",
               PixelFormat::ETC2_RGB_UNORM,
               {0x1e, 0x14, 0x9c, 0x42, 0x83, 0x2a, 0x37, 0x3d},
               {0xff0bd72d, 0xff0bd72d, 0xff82822d, 0xff0bd72d, 0xff8e8e39, 0xff82822d, 0xff82822d,
                0xff0bd72d, 0xff0bd72d, 0xff17e339, 0xff0bd72d, 0xff17e339, 0xff82822d, 0xff17e339,
                0xff17e339, 0xff8e8e39}},
    KnownBlock{"planar",
               PixelFormat::ETC2_RGB_SRGB,
               {0x4f, 0x73, 0x14, 0x7f, 0xea, 0x6e, 0x8c, 0x41},
               {0xffc3f39e, 0xff9ff1b6, 0xff7cefcf, 0xff58ede7, 0xff93cfab, 0xff70cdc4, 0xff4ccbdc,
                0xff28c9f4, 0xff64abb9, 0xff40a9d1, 0xff1ca7e9, 0xff00a5ff, 0xff3486c6, 0xff1084de,
                0xff0082f6, 0xff0080ff}},
    KnownBlock{"differential with holes",
               PixelFormat::ETC2_RGB_PTA_SRGB,
               {0x76, 0x08, 0x1a, 0x44, 0x9a, 0x9d, 0xba, 0xed},
               {0xff000056, 0x00000000, 0xff290863, 0xff180052, 0xff180873, 0xff352590, 0xff180052,
                0xff3a1974, 0xff000056, 0xff352590, 0xff290863, 0xff290863, 0xff000056, 0xff000056,
                0xff180052, 0xff180052}},
    KnownBlock{"T with holes",
               PixelFormat::ETC2_RGB_PTA_UNORM,
               {0x07, 0xa9, 0xaf, 0x78, 0xbb, 0xba, 0x5b, 0x41},
               {0xff8effc1, 0x00000000, 0xff60e893, 0xff60e893, 0x00000000, 0x00000000, 0xff60e893,
                0x00000000, 0xff99aa33, 0xff8effc1, 0xff99aa33, 0xff8effc1, 0x00000000, 0x00000000,
                0xff60e893, 0x00000000}},
    KnownBlock{"H with holes",
               PixelFormat::ETC2_RGB_PTA_UNORM,
               {0xcd, 0x07, 0x95, 0x29, 0x39, 0xfc, 0xce, 0x36},
               {0xff87baa9, 0xff459a12, 0x00000000, 0x00000000, 0xff679a89, 0xff459a12, 0xff679a89,
                0x00000000, 0xff459a12, 0x00000000, 0xff679a89, 0xff679a89, 0x00000000, 0x00000000,
                0xff459a12, 0xff679a89}},
    KnownBlock{"color and alpha",
               PixelFormat::ETC2_RGBA_UNORM,
               {0xdd, 0x58, 0x15, 0xdd, 0xf7, 0x5e, 0x1a, 0x7b, 0xaa, 0x32, 0x0a, 0xab, 0x44, 0x9b,
                0xe8, 0x2d},
               {0xd300005d, 0xff001995, 0xb52049c5, 0xf62049c5, 0xf6001995, 0xff5881fd, 0xff2049c5,
                0xbf5881fd, 0xab355fda, 0xff214bc6, 0xe20f39b4, 0xff0025a0, 0xf60025a0, 0xff0f39b4,
                0xbf355fda, 0xab355fda}},
    KnownBlock{"alpha multiplier 0",
               PixelFormat::ETC2_RGBA_SRGB,
               {0x0a, 0x03, 0xa9, 0x8a, 0xea, 0x18, 0x19, 0xb7, 0x20, 0xaf, 0xe0, 0x59, 0xab, 0xaf,
                0x90, 0x89},
               {0x0ad18d05, 0x0af7b32b, 0x0ae5a119, 0x0affc73f, 0x0ae5a119, 0x0ae5a119, 0x0ae5a119,
                0x0ae5a119, 0x0a00de00, 0x0a21ff21, 0x0a21ff21, 0x0a21ff21, 0x0a009500, 0x0a009500,
                0x0a00de00, 0x0a009500}},
    KnownBlock{"red",
               PixelFormat::EAC_R11_UNORM,
               {0x07, 0xa5, 0x67, 0xff, 0x04, 0x81, 0x7a, 0xae},
               {0x0000, 0x6b8d, 0x1b83, 0x4388, 0x0000, 0x1b83, 0x0000, 0x0000, 0x6b8d, 0x0000,
                0x0000, 0x4388, 0x6b8d, 0x1b83, 0x6b8d, 0x578a}},
    KnownBlock{"multiplier 0",
               PixelFormat::EAC_R11_UNORM,
               {0xb3, 0x04, 0x59, 0xf8, 0x1f, 0x42, 0x26, 0x2a},
               {0xb296, 0xb3d6, 0xb296, 0xb216, 0xb476, 0xb336, 0xb336, 0xb336, 0xb216, 0xb216,
                0xb3d6, 0xb436, 0xb4f6, 0xb4f6, 0xb296, 0xb296}},
    KnownBlock{"negative red",
               PixelFormat::EAC_R11_SNORM,
               {0xb2, 0xcf, 0xb4, 0x50, 0xe8, 0xcd, 0x07, 0x08},
               {0xe1f9, 0x8de4, 0xf9ff, 0x8001, 0xe1f9, 0x8001, 0x8001, 0xc9f3, 0x8de4, 0xe1f9,
                0x8001, 0x8001, 0xe1f9, 0x8de4, 0x8de4, 0x8de4}},
    KnownBlock{"red and green",
               PixelFormat::EAC_R11G11_UNORM,
               {0x7d, 0xe8, 0x62, 0x29, 0x98, 0xf2, 0xb3, 0xa0, 0x97, 0x1a, 0x9f, 0x9c, 0x9c, 0x19,
                0x4a, 0x4f},
               {0x98930000, 0x9e938b91, 0x9592fb9f, 0x9a932985, 0xa094618c, 0x8f91df9b, 0x9e938b91,
                0x9392df9b, 0xa0948b91, 0x8d910000, 0x8f91c398, 0x93928b91, 0x93920d81, 0x9893618c,
                0x98930000, 0xa094618c}},
    KnownBlock{"signed red and green",
               PixelFormat::EAC_R11G11_SNORM,
               {0x9e, 0xa4, 0x48, 0xbe, 0xe7, 0x6e, 0xe8, 0x4c, 0x3e, 0x9c, 0x9c, 0x26, 0x6a, 0xa4,
                0x2e, 0xe8},
               {0x50148001, 0xe3f90c03, 0x59168001, 0x7fffb1ed, 0x7fff8001, 0x1a068001, 0x1a068001,
                0xe3f98001, 0x23088001, 0x5916b1ed, 0x2308cff4, 0x59168001, 0xff008001, 0xff000c03,
                0xff00e3f9, 0x2308b1ed}},
};

constexpr std::array FORMATS{
    PixelFormat::ETC2_RGB_UNORM,    PixelFormat::ETC2_RGB_SRGB,   PixelFormat::ETC2_RGB_PTA_UNORM,
    PixelFormat::ETC2_RGB_PTA_SRGB, PixelFormat::ETC2_RGBA_UNORM, PixelFormat::ETC2_RGBA_SRGB,
    PixelFormat::EAC_R11_UNORM,     PixelFormat::EAC_R11_SNORM,   PixelFormat::EAC_R11G11_UNORM,
    PixelFormat::EAC_R11G11_SNORM,
};

constexpr u8 GUARD = 0xA5;

ImageInfo MakeInfo(PixelFormat format, ImageType type, VideoCommon::Extent3D size, s32 levels,
                   s32 layers) {
    ImageInfo info;
    info.format = format;
    info.type = type;
    info.size = size;
    info.resources = {levels, layers};
    return info;
}

/// The levels as UnswizzleImage leaves them: whole blocks, one level after the other.
std::vector<BufferImageCopy> BlockCopies(const ImageInfo& info) {
    std::vector<BufferImageCopy> copies;
    size_t offset = 0;
    for (s32 level = 0; level < info.resources.levels; ++level) {
        const VideoCommon::Extent3D size = VideoCommon::MipSize(info.size, level);
        BufferImageCopy& copy = copies.emplace_back();
        copy.buffer_offset = offset;
        copy.buffer_row_length = Common::AlignUp(size.width, 4U);
        copy.buffer_image_height = Common::AlignUp(size.height, 4U);
        copy.image_subresource = {level, 0, info.resources.layers};
        copy.image_extent = size;
        copy.buffer_size = size_t{copy.buffer_row_length / 4} * (copy.buffer_image_height / 4) *
                           size.depth * info.resources.layers * BytesPerBlock(info.format);
        offset += copy.buffer_size;
    }
    return copies;
}

std::vector<u8> RandomBlocks(const std::vector<BufferImageCopy>& copies) {
    std::vector<u8> blocks(copies.back().buffer_offset + copies.back().buffer_size);
    std::mt19937 rng{1};
    std::ranges::generate(blocks, [&] { return static_cast<u8>(rng()); });
    return blocks;
}

/// One block on its own, in a buffer it fills.
std::array<u8, 64> DecodeBlock(std::span<const u8> block, PixelFormat format) {
    BufferImageCopy copy{};
    copy.buffer_row_length = 4;
    copy.buffer_image_height = 4;
    copy.image_extent = {4, 4, 1};
    std::array<u8, 64> texels{};
    VideoCommon::DecompressEtc2(
        block, std::span(texels).first(16 * VideoCommon::ConvertedBytesPerBlock(format)), copy,
        format);
    return texels;
}

} // Anonymous namespace

TEST_CASE("ETC2 and EAC blocks decode to their known texels", "[video_core][decode_etc]") {
    for (const KnownBlock& known : KNOWN_BLOCKS) {
        CAPTURE(known.name);
        const ImageInfo info = MakeInfo(known.format, ImageType::e2D, {4, 4, 1}, 1, 1);
        const u32 texel_bytes = VideoCommon::ConvertedBytesPerBlock(known.format);
        std::vector<u8> output(VideoCommon::CalculateConvertedSizeBytes(info));
        REQUIRE(output.size() == 16 * texel_bytes);
        auto copies = BlockCopies(info);
        VideoCommon::ConvertImage(std::span(known.block).first(BytesPerBlock(known.format)), info,
                                  output, copies);
        for (size_t texel = 0; texel < 16; ++texel) {
            u32 value = 0;
            std::memcpy(&value, output.data() + texel * texel_bytes, texel_bytes);
            CAPTURE(texel);
            CHECK(value == known.texels[texel]);
        }
    }
}

TEST_CASE("ETC2 and EAC levels with partial blocks, layers and slices decode in place",
          "[video_core][decode_etc]") {
    const PixelFormat format = GENERATE(from_range(FORMATS));
    const bool volume = GENERATE(false, true);
    CAPTURE(format, volume);
    const ImageInfo info = volume ? MakeInfo(format, ImageType::e3D, {21, 13, 5}, 3, 1)
                                  : MakeInfo(format, ImageType::e2D, {21, 13, 1}, 5, 3);
    auto copies = BlockCopies(info);
    const auto blocks_of = copies;
    const std::vector<u8> input = RandomBlocks(copies);
    const u32 texel_bytes = VideoCommon::ConvertedBytesPerBlock(format);
    const size_t size = VideoCommon::CalculateConvertedSizeBytes(info);
    std::vector<u8> output(size + 256, GUARD);

    VideoCommon::ConvertImage(input, info, std::span(output).first(size), copies);

    size_t offset = 0;
    size_t wrong = 0;
    for (size_t level = 0; level < copies.size(); ++level) {
        const VideoCommon::Extent3D extent = copies[level].image_extent;
        CHECK(copies[level].buffer_offset == offset);
        CHECK(copies[level].buffer_row_length == extent.width);
        CHECK(copies[level].buffer_image_height == extent.height);
        const u32 columns = Common::DivCeil(extent.width, 4U);
        const u32 rows = Common::DivCeil(extent.height, 4U);
        for (u32 z = 0; z < extent.depth * info.resources.layers; ++z) {
            for (u32 y = 0; y < extent.height; ++y) {
                for (u32 x = 0; x < extent.width; ++x) {
                    const size_t block = (size_t{z} * rows + y / 4) * columns + x / 4;
                    const auto texels =
                        DecodeBlock(std::span(input).subspan(blocks_of[level].buffer_offset +
                                                                 block * BytesPerBlock(format),
                                                             BytesPerBlock(format)),
                                    format);
                    wrong += std::memcmp(output.data() + offset,
                                         texels.data() + (y % 4 * 4 + x % 4) * texel_bytes,
                                         texel_bytes) != 0;
                    offset += texel_bytes;
                }
            }
        }
    }
    CHECK(wrong == 0);
    CHECK(offset == size);
    CHECK(std::ranges::count(std::span(output).subspan(size), GUARD) == 256);
}

TEST_CASE("An ETC2 pitch image decodes past the padding of its rows", "[video_core][decode_etc]") {
    // Two rows of two blocks, 64 bytes apart.
    ImageInfo info = MakeInfo(PixelFormat::ETC2_RGBA_UNORM, ImageType::Linear, {6, 7, 1}, 1, 1);
    info.pitch = 64;
    std::vector<u8> input(VideoCommon::CalculateUnswizzledSizeBytes(info), GUARD);
    REQUIRE(input.size() == 128);
    // Black, with alpha 10, 20, 30 and 40.
    constexpr std::array<size_t, 4> offsets{0, 16, 64, 80};
    for (size_t i = 0; i < offsets.size(); ++i) {
        std::ranges::fill(std::span(input).subspan(offsets[i], 16), u8{0});
        input[offsets[i]] = static_cast<u8>(10 * (i + 1));
    }
    BufferImageCopy copy{};
    copy.buffer_size = input.size();
    copy.buffer_row_length = 16;
    copy.buffer_image_height = 7;
    copy.image_extent = info.size;
    std::vector<u8> output(VideoCommon::CalculateConvertedSizeBytes(info));
    VideoCommon::ConvertImage(input, info, output, std::span(&copy, 1));
    CHECK(copy.buffer_row_length == 6);
    CHECK(output[3] == 10);
    CHECK(output[5 * 4 + 3] == 20);
    CHECK(output[(6 * 6 + 0) * 4 + 3] == 30);
    CHECK(output[(6 * 6 + 5) * 4 + 3] == 40);
}

TEST_CASE("A large ETC2 level decodes the same on several threads", "[video_core][decode_etc]") {
    const ImageInfo info =
        MakeInfo(PixelFormat::ETC2_RGBA_SRGB, ImageType::e2D, {515, 509, 1}, 1, 2);
    auto copies = BlockCopies(info);
    const std::vector<u8> input = RandomBlocks(copies);
    std::vector<u8> output(VideoCommon::CalculateConvertedSizeBytes(info));
    VideoCommon::ConvertImage(input, info, output, copies);
    size_t wrong = 0;
    for (u32 layer = 0; layer < 2; ++layer) {
        for (u32 row = 0; row < 128; ++row) {
            for (u32 column = 0; column < 129; ++column) {
                const size_t block = (size_t{layer} * 128 + row) * 129 + column;
                const auto texels =
                    DecodeBlock(std::span(input).subspan(block * 16, 16), info.format);
                const size_t texel = (size_t{layer} * 509 + row * 4) * 515 + column * 4;
                wrong += std::memcmp(output.data() + texel * 4, texels.data(),
                                     (std::min)(4U, 515 - column * 4) * 4) != 0;
            }
        }
    }
    CHECK(wrong == 0);
}

TEST_CASE("An ETC2 level that does not fit its buffers writes nothing outside them",
          "[video_core][decode_etc]") {
    const PixelFormat format = GENERATE(from_range(FORMATS));
    CAPTURE(format);
    const ImageInfo info = MakeInfo(format, ImageType::e2D, {9, 6, 1}, 1, 2);
    const auto copies = BlockCopies(info);
    const std::vector<u8> input = RandomBlocks(copies);
    const size_t size = VideoCommon::CalculateConvertedSizeBytes(info);
    std::vector<u8> output(size + 64, GUARD);
    const auto decode = [&](size_t input_size, size_t output_size, BufferImageCopy copy) {
        std::ranges::fill(output, GUARD);
        VideoCommon::DecompressEtc2(std::span(input).first(input_size),
                                    std::span(output).first(output_size), copy, format);
        const auto written = std::span(output).first(output_size);
        return std::ranges::count(written, u8{0}) == static_cast<std::ptrdiff_t>(output_size) &&
               std::ranges::count(std::span(output).subspan(output_size), GUARD) ==
                   static_cast<std::ptrdiff_t>(output.size() - output_size);
    };
    CHECK(decode(input.size(), size - 1, copies[0]));
    CHECK(decode(input.size(), 0, copies[0]));
    CHECK(decode(input.size() - 1, size, copies[0]));
    CHECK(decode(0, size, copies[0]));
    BufferImageCopy wide = copies[0];
    wide.buffer_row_length = 1U << 20;
    CHECK(decode(input.size(), size, wide));
    BufferImageCopy huge = copies[0];
    huge.image_extent = {16384, 16384, 1};
    huge.image_subresource.num_layers = 2048;
    CHECK(decode(input.size(), size, huge));
}

TEST_CASE("A decoded size past 32 bits is noticed", "[video_core][decode_etc]") {
    const auto fits = [](PixelFormat format, u32 size, s32 levels, s32 layers) {
        return VideoCommon::ConvertedSizeFits(
            MakeInfo(format, ImageType::e2D, {size, size, 1}, levels, layers));
    };
    CHECK(fits(PixelFormat::ETC2_RGBA_UNORM, 16384, 1, 1));
    CHECK(fits(PixelFormat::ETC2_RGBA_UNORM, 16384, 1, 3));
    // 4 GiB, which 32 bits count as nothing.
    CHECK_FALSE(fits(PixelFormat::ETC2_RGBA_UNORM, 16384, 1, 4));
    // Four bytes less.
    CHECK(fits(PixelFormat::ETC2_RGB_SRGB, 16384, 15, 3));
    CHECK(fits(PixelFormat::EAC_R11_UNORM, 16384, 1, 4));
    CHECK_FALSE(fits(PixelFormat::EAC_R11_UNORM, 16384, 1, 8));
    CHECK_FALSE(fits(PixelFormat::BC7_UNORM, 16384, 1, 4));
}
