// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#if defined(ARCHITECTURE_x86_64) && !defined(_M_ARM64EC)

#include <catch2/catch_test_macros.hpp>

#include "jit_codegen_test_env.h"

namespace {

using namespace Dynarmic;
using namespace JitTest;

TEST_CASE("A64 AND immediate clears the high half for unsigned word masks",
          "[jit_codegen_options][and_mask]") {
    BlockEnv env;
    ExclusiveMonitor monitor{1};
    A64::UserConfig cfg{};
    cfg.callbacks = &env;
    cfg.global_monitor = &monitor;
    cfg.enable_cycle_counting = false;
    A64::Jit jit{cfg};
    env.jit = &jit;

    const auto check = [&](u32 encoding, u64 mask) {
        for (const u32 dest : {1U, 2U}) {
            for (const bool flags : {false, true}) {
                env.code_start += 0x100;
                env.code = {encoding | (flags ? 0x60000000U : 0U) | dest, Svc0};
                for (const u64 input : {0ULL, ~0ULL, 0xffffffff00000000ULL, 0x8000000080000010ULL}) {
                    CAPTURE(mask, input, dest, flags);
                    jit.SetPC(env.code_start);
                    jit.SetRegister(1, input);
                    jit.SetPstate(0xf0000000);
                    jit.Run();
                    const u64 result = input & mask;
                    CHECK(jit.GetRegister(dest) == result);
                    const u32 nz = result == 0 ? 0x40000000U : u32(result >> 63) << 31;
                    CHECK((jit.GetPstate() & 0xf0000000) == (flags ? nz : 0xf0000000U));
                }
            }
        }
    };
    // AND{S} Xd, X1, #mask with bit 31 set, then signed and wider controls.
    check(0x92610020, 0x80000000);
    check(0x92703c20, 0xffff0000);
    check(0x92407c20, 0xffffffff);
    check(0x92407820, 0x7fffffff);
    check(0x92408020, 0x1ffffffffULL);
    check(0x92618020, 0xffffffff80000000ULL);
}

} // namespace

#endif
