// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#if defined(ARCHITECTURE_x86_64) && !defined(_M_ARM64EC)

#include <catch2/catch_test_macros.hpp>

#include "jit_codegen_test_env.h"

namespace {

using namespace Dynarmic;
using namespace JitTest;

TEST_CASE("JIT inserts scalar vector elements without changing adjacent lanes", "[jit_codegen_options][jit_ins]") {
    for (const bool optimized : {false, true}) {
        BlockEnv env;
        ExclusiveMonitor monitor{1};
        A64::UserConfig config{};
        config.callbacks = &env;
        config.global_monitor = &monitor;
        config.enable_cycle_counting = false;
        if (optimized) {
            EnableCodegenOptions(config);
        }
        A64::Jit jit{config};
        env.jit = &jit;

        constexpr Vector source{0xFFFF'0000'8000'0001, 0x1234'5678'9ABC'DEF0};
        constexpr Vector dest{0x1122'3344'5566'7788, 0x99AA'BBCC'DDEE'FF00};
        // INS V0.S[d], V1.S[s] and INS V0.D[d], V1.D[s].
        for (const u32 size : {2U, 3U}) {
            const u32 bits = 8U << size;
            const u32 lanes = 128 / bits;
            const u64 mask = ~u64{0} >> (64 - bits);
            for (u32 d = 0; d < lanes; ++d) {
                for (u32 s = 0; s < lanes; ++s) {
                    CAPTURE(optimized, bits, d, s);
                    const u32 imm5 = (2 * d + 1) << size;
                    env.code = {0x6E000420U | (imm5 << 16) | (s << (size + 11)), Svc0};
                    jit.SetPC(env.code_start);
                    jit.SetVector(0, dest);
                    jit.SetVector(1, source);
                    jit.Run();
                    auto expected = dest;
                    const u64 value = (source[s * bits / 64] >> (s * bits % 64)) & mask;
                    const u32 shift = d * bits % 64;
                    auto& word = expected[d * bits / 64];
                    word = (word & ~(mask << shift)) | (value << shift);
                    REQUIRE(jit.GetVector(0) == expected);
                    REQUIRE(jit.GetVector(1) == source);
                    env.code_start += 16;
                }
            }
        }
    }
}

} // namespace

#endif
