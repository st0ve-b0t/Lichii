// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#if defined(ARCHITECTURE_x86_64) && !defined(_M_ARM64EC)

#include <catch2/catch_test_macros.hpp>

#include "jit_codegen_test_env.h"

namespace {

using namespace Dynarmic;
using namespace JitTest;

TEST_CASE("FDIV 2S only raises exceptions from the two active lanes",
          "[jit_codegen_options][fdiv_2s]") {
    BlockEnv env;
    ExclusiveMonitor monitor{1};
    A64::UserConfig cfg{};
    cfg.callbacks = &env;
    cfg.global_monitor = &monitor;
    cfg.enable_cycle_counting = false;
    A64::Jit jit{cfg};
    env.jit = &jit;

    constexpr u64 one = 0x3f800000;
    constexpr u64 two = 0x40000000;
    constexpr u64 inf = 0x7f800000;
    constexpr u64 snans = 0x7f8000017f800001ULL;
    for (const u32 dest : {0U, 1U, 2U}) {
        // FDIV Vd.2S, V1.2S, V2.2S
        env.code_start += 0x100;
        env.code = {0x2e22fc20U | dest, Svc0};
        for (const u32 fpcr : {0U, 1U << 24, 1U << 25, 3U << 24}) {
            CAPTURE(dest, fpcr);
            const auto check = [&](u64 a, u64 b, u64 expected, u32 exceptions) {
                jit.SetPC(env.code_start);
                jit.SetFpcr(fpcr);
                jit.SetFpsr(0x10);
                jit.SetVector(1, {a, snans});
                jit.SetVector(2, {b, snans});
                jit.Run();
                CHECK(jit.GetVector(dest) == Vector{expected, 0});
                CHECK((jit.GetFpsr() & 0x9F) == (0x10U | exceptions));
            };
            check(two | (one << 32), one | (two << 32), two | (0x3f000000ULL << 32), 0);
            check(one, one | (one << 32), one, 0);
            check(one | (two << 32), one, one | (inf << 32), 2);
            check(one << 32, one << 32, 0x7fc00000ULL | (one << 32), 1);
        }
    }
}

} // namespace

#endif
