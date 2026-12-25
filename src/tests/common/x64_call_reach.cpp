// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Which host functions generated x64 code calls directly (call rel32) and which through a register.

#ifndef _M_ARM64EC

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include <catch2/catch_test_macros.hpp>

// dynarmic's Xbyak settings: the linker keeps one copy of Xbyak's inline functions, and the JIT
// tests in this program must not get stricter ones from this file.
#define XBYAK_STRICT_CHECK_MEM_REG_SIZE 0
#define XBYAK_OLD_DISP_CHECK 1
#include "common/common_types.h"
#include "common/x64/xbyak.h"

namespace {

constexpr s64 MiB = s64{1} << 20;
constexpr s64 GiB = s64{1} << 30;

struct Case {
    s64 distance; ///< from the first byte of the call to its target
    bool direct;
};

constexpr std::array Cases{
    Case{0, true},
    Case{4096, true},
    Case{-4096, true},
    // Forward, Xbyak's check from the start of the instruction is the tighter one.
    Case{2 * GiB - 2, true},
    Case{2 * GiB - 1, true},
    Case{2 * GiB, false},
    Case{2 * GiB + 4, false}, // rel32 0x7fffffff, but Xbyak refuses it
    Case{2 * GiB + 5, false},
    // Backward, the displacement from the end of the instruction is the tighter one.
    Case{-2 * GiB + 6, true},
    Case{-2 * GiB + 5, true},  // rel32 -0x80000000
    Case{-2 * GiB + 4, false}, // Xbyak accepts it, but the displacement wraps around
    Case{-2 * GiB, false},
    Case{-2 * GiB - 1, false},
    // An unsigned 32-bit check takes these for reachable.
    Case{3 * GiB, false},
    Case{4 * GiB - 1, false},
    Case{4 * GiB, false},
    Case{4 * GiB + 4, false},
    Case{4 * GiB + 5, false},
    Case{-4 * GiB, false},
    // A function 4608 MiB above a 1 GiB code cache, called from its start and from 700 MiB in.
    Case{4608 * MiB, false},
    Case{(4608 - 700) * MiB, false},
};

} // Anonymous namespace

TEST_CASE("x64 call reach is signed 32 bits in both directions", "[common][x64]") {
    constexpr uintptr_t Ref = 0x200'0000'0000;
    for (const Case& c : Cases) {
        CAPTURE(c.distance);
        CHECK(Common::X64::IsWithin2G(Ref, Ref + static_cast<uintptr_t>(c.distance)) == c.direct);
    }
}

// The calls are written into a plain buffer and never run.
TEST_CASE("CallFarFunction reaches its target at every distance", "[common][x64]") {
    for (const Case& c : Cases) {
        CAPTURE(c.distance);
        std::array<u8, 64> buffer{};
        Xbyak::CodeGenerator code(buffer.size(), buffer.data());
        const auto start = reinterpret_cast<uintptr_t>(buffer.data());
        const uintptr_t target = start + static_cast<uintptr_t>(c.distance);
        REQUIRE_NOTHROW(Common::X64::CallFarFunction(code, reinterpret_cast<void (*)()>(target)));
        if (c.direct) {
            REQUIRE(code.getSize() == 5);
            CHECK(buffer[0] == 0xE8);
            s32 displacement;
            std::memcpy(&displacement, buffer.data() + 1, sizeof(displacement));
            CHECK(start + 5 + static_cast<uintptr_t>(s64{displacement}) == target);
        } else {
            std::array<u8, 64> expected{};
            Xbyak::CodeGenerator indirect(expected.size(), expected.data());
            indirect.mov(Common::X64::ABI_RETURN, target);
            indirect.call(Common::X64::ABI_RETURN);
            CHECK(code.getSize() == indirect.getSize());
            CHECK(buffer == expected);
        }
    }
}

TEST_CASE("Xbyak refuses direct calls 2 GiB or more ahead", "[common][x64]") {
    for (const s64 distance : {2 * GiB, 3 * GiB, (4608 - 700) * MiB, 4 * GiB + 4}) {
        CAPTURE(distance);
        std::array<u8, 64> buffer{};
        Xbyak::CodeGenerator code(buffer.size(), buffer.data());
        const uintptr_t target =
            reinterpret_cast<uintptr_t>(buffer.data()) + static_cast<uintptr_t>(distance);
        CHECK_THROWS_AS(code.call(reinterpret_cast<const void*>(target)), Xbyak::Error);
    }
}

#endif
