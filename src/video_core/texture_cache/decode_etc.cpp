// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <latch>

#include "common/div_ceil.h"
#include "common/logging.h"
#include "common/scope_exit.h"
#include "video_core/texture_cache/decode_bc.h"
#include "video_core/texture_cache/decode_etc.h"
#include "video_core/texture_cache/formatter.h"
#include "video_core/textures/workers.h"

namespace VideoCommon {
namespace {

using VideoCore::Surface::PixelFormat;
using Color = std::array<int, 3>;
using Block = std::array<u8, 64>;

/// Smaller levels decode faster on the calling thread than it takes to wake the workers.
constexpr size_t MIN_PARALLEL_BLOCKS = 2048;

// The bit layouts and modifier tables are defined in the Khronos Data Format Specification.
constexpr int COLOR_MODIFIER[8][4] = {
    {2, 8, -2, -8},     {5, 17, -5, -17},   {9, 29, -9, -29},     {13, 42, -13, -42},
    {18, 60, -18, -60}, {24, 80, -24, -80}, {33, 106, -33, -106}, {47, 183, -47, -183},
};
constexpr int DISTANCE[8] = {3, 6, 11, 16, 23, 32, 41, 64};
constexpr int EAC_MODIFIER[16][8] = {
    {-3, -6, -9, -15, 2, 5, 8, 14}, {-3, -7, -10, -13, 2, 6, 9, 12}, {-2, -5, -8, -13, 1, 4, 7, 12},
    {-2, -4, -6, -13, 1, 3, 5, 12}, {-3, -6, -8, -12, 2, 5, 7, 11},  {-3, -7, -9, -11, 2, 6, 8, 10},
    {-4, -7, -8, -11, 3, 6, 7, 10}, {-3, -5, -8, -11, 2, 4, 7, 10},  {-2, -6, -8, -10, 1, 5, 7, 9},
    {-2, -5, -8, -10, 1, 4, 7, 9},  {-2, -4, -8, -10, 1, 3, 7, 9},   {-2, -5, -7, -10, 1, 4, 6, 9},
    {-3, -4, -7, -10, 2, 3, 6, 9},  {-1, -2, -3, -10, 0, 1, 2, 9},   {-4, -6, -8, -9, 3, 5, 7, 8},
    {-3, -5, -7, -9, 2, 4, 6, 8},
};

Color ExpandColor(Color color, int red_blue_bits, int green_bits) {
    const std::array widths{red_blue_bits, green_bits, red_blue_bits};
    for (size_t i = 0; i < color.size(); ++i) {
        color[i] = (color[i] << (8 - widths[i])) | (color[i] >> (2 * widths[i] - 8));
    }
    return color;
}

Color OffsetColor(Color color, int distance) {
    for (int& component : color) {
        component = std::clamp(component + distance, 0, 255);
    }
    return color;
}

void WriteColor(Block& block, int x, int y, const Color& color, u8 alpha = 255) {
    const int offset = (y * 4 + x) * 4;
    for (int channel = 0; channel < 3; ++channel) {
        block[offset + channel] = static_cast<u8>(color[channel]);
    }
    block[offset + 3] = alpha;
}

void DecodePlanar(const u8* data, Block& block) {
    const auto origin =
        ExpandColor({(data[0] >> 1) & 63, ((data[0] & 1) << 6) | ((data[1] >> 1) & 63),
                     ((data[1] & 1) << 5) | (data[2] & 24) | ((data[2] & 3) << 1) | (data[3] >> 7)},
                    6, 7);
    const auto horizontal = ExpandColor({((data[3] & 124) >> 1) | (data[3] & 1), data[4] >> 1,
                                         ((data[4] & 1) << 5) | (data[5] >> 3)},
                                        6, 7);
    const auto vertical = ExpandColor({((data[5] & 7) << 3) | (data[6] >> 5),
                                       ((data[6] & 31) << 2) | (data[7] >> 6), data[7] & 63},
                                      6, 7);
    for (int y = 0; y < 4; ++y) {
        for (int x = 0; x < 4; ++x) {
            Color color;
            for (int c = 0; c < 3; ++c) {
                const int interpolated =
                    (4 - x - y) * origin[c] + x * horizontal[c] + y * vertical[c] + 2;
                color[c] = std::clamp(interpolated >> 2, 0, 255);
            }
            WriteColor(block, x, y, color);
        }
    }
}

void DecodeColor(const u8* data, Block& block, bool punchthrough) {
    const bool opaque = (data[3] & 2) != 0;
    const bool differential = punchthrough || opaque;
    Color first, second;
    for (int c = 0; c < 3; ++c) {
        if (differential) {
            first[c] = data[c] >> 3;
            const int delta = data[c] & 7;
            second[c] = first[c] + (delta < 4 ? delta : delta - 8);
        } else {
            first[c] = data[c] >> 4;
            second[c] = data[c] & 15;
        }
    }

    std::array<std::array<Color, 4>, 2> palette;
    if (differential && (second[0] < 0 || second[0] > 31)) {
        // T mode stores its first red component in two fields.
        first =
            ExpandColor({((data[0] & 24) >> 1) | (data[0] & 3), data[1] >> 4, data[1] & 15}, 4, 4);
        second = ExpandColor({data[2] >> 4, data[2] & 15, data[3] >> 4}, 4, 4);
        const int distance = DISTANCE[((data[3] & 12) >> 1) | (data[3] & 1)];
        palette[0] = {first, OffsetColor(second, distance), second, OffsetColor(second, -distance)};
        palette[1] = palette[0];
    } else if (differential && (second[1] < 0 || second[1] > 31)) {
        // H mode takes the low bit of the distance index from the color order.
        first = ExpandColor({(data[0] >> 3) & 15, ((data[0] & 7) << 1) | ((data[1] >> 4) & 1),
                             (data[1] & 8) | ((data[1] & 3) << 1) | (data[2] >> 7)},
                            4, 4);
        second = ExpandColor(
            {(data[2] >> 3) & 15, ((data[2] & 7) << 1) | (data[3] >> 7), (data[3] >> 3) & 15}, 4,
            4);
        const int distance = DISTANCE[(data[3] & 4) | ((data[3] & 1) << 1) | int(first >= second)];
        palette[0] = {OffsetColor(first, distance), OffsetColor(first, -distance),
                      OffsetColor(second, distance), OffsetColor(second, -distance)};
        palette[1] = palette[0];
    } else if (differential && (second[2] < 0 || second[2] > 31)) {
        DecodePlanar(data, block);
        return;
    } else {
        const int bits = differential ? 5 : 4;
        const std::array bases{ExpandColor(first, bits, bits), ExpandColor(second, bits, bits)};
        const std::array tables{data[3] >> 5, (data[3] >> 2) & 7};
        for (int subblock = 0; subblock < 2; ++subblock) {
            for (int i = 0; i < 4; ++i) {
                const int modifier =
                    punchthrough && !opaque && i == 0 ? 0 : COLOR_MODIFIER[tables[subblock]][i];
                palette[subblock][i] = OffsetColor(bases[subblock], modifier);
            }
        }
    }

    u32 selectors = 0;
    for (int byte = 4; byte < 8; ++byte) {
        selectors = (selectors << 8) | data[byte];
    }
    for (int i = 0; i < 16; ++i) {
        const int x = i / 4;
        const int y = i % 4;
        const int selector = ((selectors >> i) & 1) | ((selectors >> (i + 15)) & 2);
        const int subblock = ((data[3] & 1) != 0 ? y : x) / 2;
        if (punchthrough && !opaque && selector == 2) {
            WriteColor(block, x, y, {}, 0);
        } else {
            WriteColor(block, x, y, palette[subblock][selector]);
        }
    }
}

void DecodeChannel(const u8* data, Block& block, u32 texel_bytes, u32 offset, bool alpha,
                   bool is_signed) {
    const int base = is_signed ? (std::max)(-127, int(static_cast<s8>(data[0]))) : data[0];
    const int multiplier = data[1] >> 4;
    const auto& table = EAC_MODIFIER[data[1] & 15];
    u64 selectors = 0;
    for (int byte = 2; byte < 8; ++byte) {
        selectors = (selectors << 8) | data[byte];
    }
    for (int i = 0; i < 16; ++i) {
        const int modifier = table[(selectors >> (45 - i * 3)) & 7];
        const u32 dst = ((i % 4) * 4 + (i / 4)) * texel_bytes + offset;
        if (alpha) {
            block[dst] = static_cast<u8>(std::clamp(base + modifier * multiplier, 0, 255));
            continue;
        }
        const int scaled =
            base * 8 + (is_signed ? 0 : 4) + modifier * (std::max)(1, multiplier * 8);
        int value;
        if (is_signed) {
            const int magnitude = (std::min)(std::abs(scaled), 1023);
            value = (magnitude << 5) | (magnitude >> 5);
            if (scaled < 0) {
                value = -value;
            }
        } else {
            const int clamped = std::clamp(scaled, 0, 2047);
            value = (clamped << 5) | (clamped >> 6);
        }
        block[dst] = static_cast<u8>(value);
        block[dst + 1] = static_cast<u8>(static_cast<u16>(value) >> 8);
    }
}

} // namespace

void DecompressEtc2(std::span<const u8> input, std::span<u8> output, BufferImageCopy& copy,
                    PixelFormat format) {
    const bool single =
        format == PixelFormat::EAC_R11_UNORM || format == PixelFormat::EAC_R11_SNORM;
    const bool dual =
        format == PixelFormat::EAC_R11G11_UNORM || format == PixelFormat::EAC_R11G11_SNORM;
    const bool is_signed =
        format == PixelFormat::EAC_R11_SNORM || format == PixelFormat::EAC_R11G11_SNORM;
    const bool alpha =
        format == PixelFormat::ETC2_RGBA_UNORM || format == PixelFormat::ETC2_RGBA_SRGB;
    const bool punchthrough =
        format == PixelFormat::ETC2_RGB_PTA_UNORM || format == PixelFormat::ETC2_RGB_PTA_SRGB;
    const size_t block_bytes = VideoCore::Surface::BytesPerBlock(format);
    const u32 texel_bytes = ConvertedBytesPerBlock(format);
    const auto [width, height, depth] = copy.image_extent;
    const u32 columns = Common::DivCeil(width, 4U);
    const u32 rows = Common::DivCeil(height, 4U);
    const size_t block_row = Common::DivCeil(copy.buffer_row_length, 4U);
    const size_t block_slice = block_row * Common::DivCeil(copy.buffer_image_height, 4U);
    const size_t texel_row = size_t{width} * texel_bytes;
    const size_t texel_slice = texel_row * height;
    const size_t slices = size_t{depth} * copy.image_subresource.num_layers;
    copy.buffer_size = slices * texel_slice;
    if (copy.buffer_size == 0) {
        return;
    }
    const size_t input_blocks = (slices - 1) * block_slice + (rows - 1) * block_row + columns;
    if (copy.buffer_size > output.size() || input_blocks > input.size() / block_bytes) {
        LOG_ERROR(HW_GPU,
                  "{} level of {}x{}x{} does not fit its buffers: {} of {} blocks, {} of {} bytes",
                  format, width, height, slices, input_blocks, input.size() / block_bytes,
                  copy.buffer_size, output.size());
        std::ranges::fill(output.first((std::min)(copy.buffer_size, output.size())), u8{0});
        return;
    }

    const auto decode_row = [&](size_t index) {
        const size_t z = index / rows;
        const u32 y = static_cast<u32>(index % rows) * 4;
        const u8* data = input.data() + (z * block_slice + (y / 4) * block_row) * block_bytes;
        u8* destination = output.data() + z * texel_slice + y * texel_row;
        const u32 lines = (std::min)(4U, height - y);
        for (u32 x = 0; x < width; x += 4) {
            Block decoded;
            if (single || dual) {
                DecodeChannel(data, decoded, texel_bytes, 0, false, is_signed);
                if (dual) {
                    DecodeChannel(data + 8, decoded, texel_bytes, 2, false, is_signed);
                }
            } else {
                DecodeColor(data + (alpha ? 8 : 0), decoded, punchthrough);
                if (alpha) {
                    DecodeChannel(data, decoded, 4, 3, true, false);
                }
            }
            const size_t line_bytes = size_t{(std::min)(4U, width - x)} * texel_bytes;
            for (u32 line = 0; line < lines; ++line) {
                std::memcpy(destination + line * texel_row,
                            decoded.data() + size_t{line} * 4 * texel_bytes, line_bytes);
            }
            data += block_bytes;
            destination += 4 * texel_bytes;
        }
    };

    const size_t block_rows = slices * rows;
    std::atomic<size_t> next_row{0};
    const auto decode_rows = [&] {
        for (size_t row = next_row++; row < block_rows; row = next_row++) {
            decode_row(row);
        }
    };
    if (block_rows * columns < MIN_PARALLEL_BLOCKS) {
        decode_rows();
        return;
    }
    constexpr std::ptrdiff_t max_helpers = 7;
    std::latch helpers{max_helpers};
    std::ptrdiff_t queued = 0;
    // Also when queueing a helper throws: the helpers already queued use the caller's buffers.
    SCOPE_EXIT {
        helpers.count_down(max_helpers - queued);
        decode_rows();
        helpers.wait();
    };
    auto& workers = Tegra::Texture::GetThreadWorkers();
    while (queued < max_helpers && workers.TryQueueWork([&] {
        decode_rows();
        helpers.count_down();
    })) {
        ++queued;
    }
}

} // namespace VideoCommon
