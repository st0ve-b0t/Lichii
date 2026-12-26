// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Run the tests executable with "[jit_vector_bench]" in a Release build.
// Compare matching rows on the same CPU. Times include loop control and exclude warmup.
// Bytes include alignment, exit code and the deferred NaN paths.

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <optional>

#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>

#include "common/common_types.h"

#ifndef _M_ARM64EC
#ifdef __GNUC__
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wshadow"
#endif
#include "dynarmic/interface/A64/a64.h"
#include "dynarmic/interface/exclusive_monitor.h"
#ifdef __GNUC__
#pragma GCC diagnostic pop
#endif

namespace {

using namespace Dynarmic;
using Clock = std::chrono::steady_clock;
constexpr u32 Ops = 16;
constexpr u32 Iterations = 50'000;
constexpr u32 FZ = 1U << 24;
constexpr u32 DN = 1U << 25;
constexpr u64 Base = 0x10000;

class VectorLoop final : public A64::UserCallbacks {
public:
    explicit VectorLoop(u32 opcode) {
        // Hand-encoded A64. V0..V7 and V8..V15 feed independent results in V16..V31.
        for (u32 i = 0; i < Ops; ++i) {
            words[i] = opcode | ((8 + i % 8) << 16) | ((i % 8) << 5) | (16 + i);
        }
        words[Ops] = 0x71000400; // SUBS W0, W0, #1
        words[Ops + 1] = 0x54000001 | ((0x80000 - (Ops + 1)) << 5); // B.NE Base
        words[Ops + 2] = 0xD4000001; // SVC #0
    }

    std::optional<u32> MemoryReadCode(u64 address) override {
        if (address - Base >= words.size() * sizeof(u32)) {
            return std::nullopt;
        }
        return words[(address - Base) / sizeof(u32)];
    }
    u64 MemoryRead(u64, size_t) override { return 0; }
    A64::Vector MemoryRead128(u64) override { return {}; }
    void MemoryWrite(u64, u64, size_t) override {}
    void MemoryWrite128(u64, A64::Vector) override {}
    void CallSVC(u32) override {
        finished = true;
        jit->HaltExecution();
    }
    void ExceptionRaised(u64, A64::Exception) override { jit->HaltExecution(); }
    void AddTicks(u64) override {}
    u64 GetTicksRemaining() override { return 0; }
    u64 GetCNTPCT() override { return 0; }

    A64::Jit* jit{};
    bool finished{};

private:
    std::array<u32, Ops + 3> words{};
};

enum class Input { Finite, Subnormal, QuietNaN };

struct Pattern {
    const char* name;
    u32 opcode;
    u32 fpcr;
    enum Result { Zero, Mask, One, Two, Three, NaN, DefaultNaN } expected;
    Input input = Input::Finite;
};

// Use identical operands in each pair so only the FPCR setting changes.
constexpr Pattern Patterns[] = {
    {"fcmeq", 0x4E20E400, FZ, Pattern::Zero},
    {"fcmeq_subnormal", 0x4E20E400, 0, Pattern::Zero, Input::Subnormal},
    {"fcmeq_subnormal", 0x4E20E400, FZ, Pattern::Mask, Input::Subnormal},
    {"fcmgt", 0x6EA0E400, FZ, Pattern::Mask},
    {"fcmge", 0x6E20E400, FZ, Pattern::Mask},
    {"fcmge", 0x6E20E400, 0, Pattern::Mask},
    {"fmax", 0x4E20F400, FZ, Pattern::Two},
    {"fmin", 0x4EA0F400, FZ, Pattern::One},
    {"fmax", 0x4E20F400, FZ | DN, Pattern::Two},
    {"fmax_nan", 0x4E20F400, FZ, Pattern::NaN, Input::QuietNaN},
    {"fmax_nan", 0x4E20F400, FZ | DN, Pattern::DefaultNaN, Input::QuietNaN},
    {"fadd", 0x4E20D400, FZ, Pattern::Three},
    {"fsub", 0x4EA0D400, FZ, Pattern::One},
    {"fmul", 0x6E20DC00, FZ, Pattern::Two},
    {"fdiv", 0x6E20FC00, FZ, Pattern::Two},
    {"fadd_nan", 0x4E20D400, FZ, Pattern::NaN, Input::QuietNaN},
    {"fadd_nan", 0x4E20D400, FZ | DN, Pattern::DefaultNaN, Input::QuietNaN},
};

void Measure(const Pattern& pattern, bool wide) {
    CAPTURE(pattern.name, pattern.fpcr, wide);
    VectorLoop env{pattern.opcode | (wide ? 1U << 22 : 0U)};
    ExclusiveMonitor monitor{1};
    A64::UserConfig config{};
    A64::UserConfig::Counters counters{};
    config.callbacks = &env;
    config.global_monitor = &monitor;
    config.enable_cycle_counting = false;
    config.counters = &counters;
    // Keep deferred code in the measured region on versions that only count near code.
    config.far_code = false;
    config.fold_address_offsets = true;
    config.fast_dispatch_table_bits = 16;
    config.fast_dispatch_set_associative = true;
    config.rsb_size = 32;
    config.host_call_return = true;
    config.omit_block_frame = true;
    config.elide_redundant_zext = true;
    config.reuse_host_flags = true;
    config.compact_block_exits = true;
    config.halt_check_on_back_edges = true;
    config.spill_to_free_gpr = true;
    config.scratch_copy_to_free_reg = true;
    A64::Jit jit{config};
    env.jit = &jit;

    const auto broadcast = [wide](double value) -> u64 {
        return wide ? std::bit_cast<u64>(value)
                    : std::bit_cast<u32>(static_cast<float>(value)) * 0x100000001ULL;
    };
    const u64 nan = wide ? 0x7FF8000000001234ULL : 0x7FC000217FC00021ULL;
    const u64 default_nan = wide ? 0x7FF8000000000000ULL : 0x7FC000007FC00000ULL;
    const u64 expected[] = {0, ~u64{0}, broadcast(1), broadcast(2), broadcast(3), nan, default_nan};
    const u64 result = expected[pattern.expected];
    u64 lhs = broadcast(2);
    u64 rhs = broadcast(1);
    if (pattern.input == Input::Subnormal) {
        // Compare the smallest positive subnormal in each lane with +0.0.
        lhs = wide ? 1ULL : 0x0000000100000001ULL;
        rhs = 0;
    } else if (pattern.input == Input::QuietNaN) {
        rhs = nan;
    }

    const auto run = [&](u32 rounds) {
        env.finished = false;
        jit.SetPC(Base);
        jit.SetRegister(0, rounds);
        jit.SetFpcr(pattern.fpcr);
        jit.SetFpsr(0);
        for (u32 i = 0; i < 32; ++i) {
            const u64 bits = i < 8 ? lhs : i < 16 ? rhs : ~result;
            jit.SetVector(i, {bits, bits});
        }
        const auto start = Clock::now();
        jit.Run();
        const auto elapsed = Clock::now() - start;
        REQUIRE(env.finished);
        REQUIRE(jit.GetRegister(0) == 0);
        for (u32 i = 16; i < 32; ++i) {
            REQUIRE(jit.GetVector(i) == A64::Vector{result, result});
        }
        return std::chrono::duration<double, std::nano>(elapsed).count() / (rounds * Ops);
    };

    run(2'000);
    const auto warm = counters;
    REQUIRE(warm.code_bytes > 0);
    std::array<double, 7> samples{};
    for (double& sample : samples) {
        sample = run(Iterations);
    }
    REQUIRE(counters.blocks_compiled == warm.blocks_compiled);
    REQUIRE(counters.code_bytes == warm.code_bytes);
    std::sort(samples.begin(), samples.end());
    fmt::print("jit_vector op={} shape={} fpcr={:#x} bytes={} ns_per_op={:.5f}\n", pattern.name,
               wide ? "2D" : "4S", pattern.fpcr, warm.code_bytes, samples[samples.size() / 2]);
}

} // Anonymous namespace

TEST_CASE("A64 vector execution microbenchmarks", "[.benchmark][jit_vector_bench]") {
    for (const auto& pattern : Patterns) {
        for (const bool wide : {false, true}) {
            Measure(pattern, wide);
        }
    }
}
#endif
