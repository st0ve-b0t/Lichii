// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <bit>
#include <climits>
#include <cstddef>
#include <limits>
#include <type_traits>

#include "common/common_types.h"

namespace Common {

/// Gets the size of a specified type T in bits.
template <typename T>
    requires std::is_integral_v<T>
[[nodiscard]] constexpr std::size_t BitSize() {
    return std::size_t(sizeof(T) * CHAR_BIT);
}

template<typename T>
    requires std::is_integral_v<T>
[[nodiscard]] constexpr u32 MostSignificantBit(const T value) {
    return u32(sizeof(T) * CHAR_BIT - 1 - std::countl_zero(value));
}

template<typename T>
    requires std::is_integral_v<T>
[[nodiscard]] constexpr T Log2Floor(const T value) {
    return T(MostSignificantBit<T>(value));
}

/// The exponent of the smallest power of two that is at least value. 0 for 0: a zero-size
/// request fits the smallest bucket, where Log2Floor(0) would wrap and index far out of range.
template<typename T>
    requires std::is_integral_v<T>
[[nodiscard]] constexpr T Log2Ceil(const T value) {
    if (value == T(0)) {
        return T(0);
    }
    const T log2_f = Log2Floor<T>(value);
    return T(log2_f + T((value ^ (T(1ULL) << log2_f)) != T(0ULL)));
}

template <typename T>
    requires std::is_integral_v<T>
[[nodiscard]] T NextPow2(T value) {
    // 0 would shift the 1 out of the type below (value - 1 wraps, countl_zero is 0 and the
    // shift exponent is the full width). The smallest power of two that fits a zero-size
    // request is 1.
    if (value == T(0)) {
        return T(1);
    }
    // A value above the highest representable power of two has no representable result;
    // its shift exponent below would be the full width of the type, which is UB. Wrap to 0.
    if (value > T(T(1) << (std::numeric_limits<T>::digits - 1))) {
        return T(0);
    }
    return T(1ULL << (sizeof(T) * CHAR_BIT - std::countl_zero(value - 1U)));
}

template <size_t bit_index, typename T>
    requires std::is_integral_v<T>
[[nodiscard]] constexpr bool Bit(const T value) {
    static_assert(bit_index < BitSize<T>(), "bit_index must be smaller than size of T");
    return ((value >> bit_index) & T(1)) == T(1);
}

} // namespace Common
