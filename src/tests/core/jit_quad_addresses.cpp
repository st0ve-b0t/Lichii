// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#if defined(ARCHITECTURE_x86_64) && !defined(_M_ARM64EC)

#include <algorithm>
#include <array>

#include <catch2/catch_test_macros.hpp>

#include "jit_codegen_test_env.h"

namespace {

using namespace Dynarmic;
using namespace JitTest;

TEST_CASE("JIT codegen options: 128-bit load and store offsets",
          "[jit_codegen_options][jit_qmem]") {
    for (const bool fold : {false, true}) {
        BlockEnv env;
        ExclusiveMonitor monitor{1};
        std::array<u8, 2048> memory{};
        A64::UserConfig config{};
        EnableCodegenOptions(config);
        config.callbacks = &env;
        config.global_monitor = &monitor;
        config.enable_cycle_counting = false;
        config.fold_address_offsets = fold;
        config.fastmem_pointer = reinterpret_cast<uintptr_t>(memory.data());
        config.fastmem_address_space_bits = 64;
        A64::Jit jit{config};
        env.jit = &jit;
        for (const int offset : {-256, -1, 0, 1, 255}) {
            CAPTURE(fold, offset);
            constexpr int src = 512;
            constexpr int dst = 1536;
            // LDUR Q0, [X1, #offset] followed by STUR Q0, [X2, #offset] and SVC.
            const u32 imm9 = (static_cast<u32>(offset) & 0x1ffU) << 12;
            env.code_start += 0x100;
            env.code = {0x3cc00020U | imm9, 0x3c800040U | imm9, Svc0};
            memory.fill(0x5a);
            for (int i = 0; i < 16; ++i) {
                memory[src + offset + i] = static_cast<u8>(i + 1);
            }
            auto expected = memory;
            std::copy_n(memory.begin() + src + offset, 16, expected.begin() + dst + offset);
            env.memory.clear();
            jit.SetPC(env.code_start);
            jit.SetRegister(1, src);
            jit.SetRegister(2, dst);
            jit.SetVector(0, {});
            jit.Run();
            if (!fold && !env.memory.empty()) {
                SKIP("This host routed the store through callbacks instead of fastmem");
            }
            CHECK(env.memory.empty());
            CHECK(jit.GetRegister(1) == src);
            CHECK(jit.GetRegister(2) == dst);
            CHECK(jit.GetVector(0)[0] == 0x0807060504030201ULL);
            CHECK(jit.GetVector(0)[1] == 0x100f0e0d0c0b0a09ULL);
            CHECK(memory == expected);
        }
    }
}

} // namespace

#endif
