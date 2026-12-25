// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "common/fixed_point.h"

namespace {

template <size_t I, size_t F>
constexpr bool MultipliesSigned() {
    using Fixed = Common::FixedPoint<I, F>;
    return Fixed{-1} * Fixed{-1} == Fixed{1} && Fixed{-2} * Fixed{3} == Fixed{-6} &&
           Fixed{2.5} * Fixed{-0.5} == Fixed{-1.25};
}

} // namespace

// Evaluated by the compiler, which refuses an overflow.
TEST_CASE("Fixed point products of negative values are exact in every size", "[common]") {
    STATIC_REQUIRE(MultipliesSigned<4, 4>());
    STATIC_REQUIRE(MultipliesSigned<8, 8>());
    STATIC_REQUIRE(MultipliesSigned<18, 14>());
    STATIC_REQUIRE(MultipliesSigned<50, 14>());
}
