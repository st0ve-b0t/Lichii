// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <optional>
#include <span>
#include <string>

#include "common/common_types.h"

// Readers for the chunks of a lm log packet. The packet is the guest's, so every read stays inside
// the bytes it sent and says so when it ran out, instead of reading past them.
namespace Service::LM::LogReader {

// A LEB128 number of up to eight bytes. Empty when the data ends before the number does.
inline std::optional<u64> ReadLeb128(std::span<const u8> data, std::size_t& offset) {
    u64 result{};
    u32 shift{};
    for (std::size_t i = 0; i < sizeof(u64); i++) {
        if (offset >= data.size()) {
            return std::nullopt;
        }
        const u8 v = data[offset++];
        result |= static_cast<u64>(v & 0x7f) << shift;
        shift += 7;
        if ((v & 0x80) == 0) {
            break;
        }
    }
    return result;
}

// Up to length bytes of text, cut short where the data ends. Empty for a zero length.
inline std::optional<std::string> ReadString(std::span<const u8> data, std::size_t& offset,
                                             u64 length) {
    if (length == 0) {
        return std::nullopt;
    }
    const std::size_t remaining = offset <= data.size() ? data.size() - offset : 0;
    const auto length_to_read = static_cast<std::size_t>(std::min<u64>(length, remaining));
    std::string output(length_to_read, '\0');
    if (length_to_read != 0) {
        std::memcpy(output.data(), data.data() + offset, length_to_read);
    }
    offset += length_to_read;
    return output;
}

// A little endian integer of T's size. Empty when the chunk is not that size or the data ends
// first.
template <typename T>
inline std::optional<T> ReadInteger(std::span<const u8> data, std::size_t& offset, u64 length) {
    if (length != sizeof(T) || offset > data.size() || data.size() - offset < sizeof(T)) {
        return std::nullopt;
    }
    T output{};
    std::memcpy(&output, data.data() + offset, sizeof(T));
    offset += sizeof(T);
    return output;
}

} // namespace Service::LM::LogReader
