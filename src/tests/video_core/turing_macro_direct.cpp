// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#ifdef ARCHITECTURE_x86_64

#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <memory>
#include <random>
#include <span>
#include <string_view>
#include <utility>
#include <vector>
#include <catch2/catch_test_macros.hpp>

#include "common/common_types.h"
#include "video_core/macro_turing.h"
#include "video_core/macro_turing_direct.h"
#include "video_core/macro_turing_jit.h"

namespace {

using Tegra::TuringMacroDirect;
using Writes = std::vector<std::pair<u32, u32>>;

/// A Turing MME instruction from its fields (TuringMacroInterpreter::Decode); a lane left alone
/// adds the zero register to itself.
struct Mme {
    bool end{};
    u32 pred_mode{};
    u32 pred_reg{};
    std::array<u32, 2> op{}, dst{24, 24}, src_a{24, 24}, src_b{24, 24}, imm{};
    std::array<u32, 2> out_method{}, out_emit{};
};

std::vector<u32> Code(std::span<const Mme> instructions) {
    std::vector<u32> code;
    for (const Mme& f : instructions) {
        std::array<u32, 3> bits{};
        const auto field = [&bits](u32 offset, u32 count, u32 value) {
            for (u32 bit = 0; bit < count; ++bit) {
                bits[(offset + bit) / 32] |= ((value >> bit) & 1) << ((offset + bit) % 32);
            }
        };
        field(0, 1, f.end ? 1 : 0);
        field(1, 4, f.pred_mode);
        field(5, 5, f.pred_reg);
        for (u32 lane = 0; lane < 2; ++lane) {
            field(10 + lane * 36, 5, f.op[lane]);
            field(15 + lane * 36, 5, f.dst[lane]);
            field(20 + lane * 36, 5, f.src_a[lane]);
            field(25 + lane * 36, 5, f.src_b[lane]);
            field(30 + lane * 36, 16, f.imm[lane]);
            field(82 + lane * 7, 3, f.out_method[lane]);
            field(85 + lane * 7, 4, f.out_emit[lane]);
        }
        code.insert(code.end(), {bits[2], bits[1], bits[0]});
    }
    return code;
}

/// Sends the next parameter to `method` (an immediate with its increment in bits 12-15).
Mme Fifo(u32 method, bool end = false) {
    return Mme{.end = end, .imm = {method, 0}, .out_method = {5, 0}, .out_emit = {3, 0}};
}

constexpr u32 NumRegs = 0xe00;
constexpr u32 ControlMethod = 0x49;

/// The registers a front keeps, and the writes compiled code hands over.
struct Machine {
    std::array<u32, NumRegs> regs{};
    std::array<u32, NumRegs> shadow{};
    std::array<u8, NumRegs> skip_mask{};
    std::array<u8, NumRegs> read_mask{};
    std::array<u32, 0xc00> dram{};

    bool operator==(const Machine&) const = default;
};

struct Harness {
    Machine machine;
    Writes calls;
    std::unique_ptr<TuringMacroDirect> direct;
    u64 generation{};
    std::string_view reason; ///< Why the last macro was turned down

    static u32 Read(TuringMacroDirect::Context* context, u32 address) {
        return static_cast<Harness*>(context->user)->machine.regs[address];
    }
    static bool Emit(TuringMacroDirect::Context* context, u32 method, u32 value) {
        if (method >= NumRegs) {
            return false;
        }
        auto& harness = *static_cast<Harness*>(context->user);
        harness.calls.emplace_back(method, value);
        harness.machine.regs[method] = harness.machine.shadow[method] = value;
        if (method == ControlMethod) {
            context->careful = 1;
        }
        // What a compiled function may not keep over a call.
#if defined(__GNUC__) && !defined(_WIN32)
        asm volatile("" ::: "rax", "rcx", "rdx", "rsi", "rdi", "r8", "r9", "r10", "r11");
#endif
        return true;
    }

    Harness() {
        MakeDirect();
    }

    void MakeDirect() {
        const auto offset = [this](const auto& array) {
            return static_cast<s32>(reinterpret_cast<const u8*>(array.data()) -
                                    reinterpret_cast<const u8*>(machine.regs.data()));
        };
        direct = std::make_unique<TuringMacroDirect>(TuringMacroDirect::Layout{
            .shadow = offset(machine.shadow),
            .skip_mask = offset(machine.skip_mask),
            .read_mask = offset(machine.read_mask),
            .num_regs = NumRegs,
            .control_method = ControlMethod,
            // Every fifth register has effects of its own (Fill never sets its skip mask).
            .skippable = [](u32 method) { return method % 5 != 0; },
            .emitter = [](u32) { return &Harness::Emit; },
        });
    }

    void Fill(std::mt19937& rng) {
        for (u32 i = 0; i < NumRegs; ++i) {
            machine.regs[i] = rng() % 4;
            machine.shadow[i] = rng() % 8 == 0 ? rng() % 4 : machine.regs[i];
            machine.skip_mask[i] = i % 5 != 0 && rng() % 8 != 0;
            machine.read_mask[i] = rng() % 8 != 0;
        }
        for (u32& word : machine.dram) {
            word = rng() % 4;
        }
    }

    const TuringMacroDirect::Program& Compile(std::span<const u32> code) {
        reason = {};
        return direct->Get(code, generation, 0, [this](const auto&, const auto& report) {
            reason = report.reason;
        });
    }

    bool Run(const TuringMacroDirect::Program& program, std::span<const u32> parameters) {
        TuringMacroDirect::Context context{
            .user = this,
            .params = parameters.data(),
            .regs = machine.regs.data(),
            .dram = machine.dram.data(),
            .read = &Harness::Read,
        };
        calls.clear();
        return program.entry(&context) == 0;
    }
};

/// Runs `code` both ways from the same registers. Returns whether it was compiled directly.
bool Same(Harness& harness, Tegra::TuringMacroJit& jit, std::span<const u32> code,
          std::vector<u32> parameters) {
    ++harness.generation;
    if (harness.generation % TuringMacroDirect::MaxDiscards == 0) {
        harness.MakeDirect(); // It would give up
    }
    const auto& program = harness.Compile(code);
    if (program.entry == nullptr || parameters.size() < program.parameters) {
        return false;
    }
    const auto expected = std::make_unique<Machine>(harness.machine);
    Writes calls;
    jit.Prepare(code, harness.generation);
    const std::vector<u32> passed = parameters;
    const auto result = jit.Execute(
        0, parameters, expected->dram, [&](u32 address) {
            return address < NumRegs ? expected->regs[address] : 0;
        },
        [&](u32 method, u32 value) {
            if (method >= NumRegs) {
                return false;
            }
            if (expected->skip_mask[method] == 0 || expected->regs[method] != value ||
                expected->shadow[method] != value) {
                calls.emplace_back(method, value);
            }
            expected->regs[method] = expected->shadow[method] = value;
            return true;
        });
    const bool success = harness.Run(program, passed);
    REQUIRE(success == result.success);
    REQUIRE(harness.calls == calls);
    REQUIRE(harness.machine == *expected);
    return true;
}

Mme RandomInstruction(std::mt19937& rng, u32 pc, u32 count) {
    const auto random = [&rng](u32 range) { return static_cast<u32>(rng() % range); };
    Mme mme;
    mme.end = random(12) == 0;
    if (random(4) == 0) {
        mme.pred_mode = random(16);
        mme.pred_reg = random(3) == 0 ? 28 + random(2) : random(5);
    }
    for (u32 lane = 0; lane < 2; ++lane) {
        if (random(3) == 0) {
            mme.imm[lane] = random(2) == 0 ? random(4) : static_cast<u32>(rng() & 0xffff);
            continue;
        }
        const auto source = [&] {
            const u32 kind = random(10);
            return kind < 5 ? random(5) : kind < 6 ? 24 : kind < 8 ? 25 + random(3) : 28 + random(2);
        };
        u32 op = random(32);
        if (op == 7 || (op >= 23 && op <= 29 && random(3) != 0)) {
            op = random(23);
        }
        op = op == 7 ? 0 : op;
        mme.op[lane] = op;
        mme.dst[lane] = random(4) == 0 ? 24 : random(5);
        mme.src_a[lane] = source();
        mme.src_b[lane] = source();
        mme.imm[lane] = random(2) == 0 ? random(4) : static_cast<u32>(rng() & 0xffff);
        if (op == 16) {
            mme.imm[lane] &= 0x7fff;
        } else if (op == 23) { // A loop of a counted few instructions
            mme.imm[lane] = 2 + random(3);
            mme.src_a[lane] = random(3) == 0 ? random(5) : 26;
            mme.imm[1 - lane] = random(4);
        } else if (op == 24) {
            mme.imm[lane] = 1 + random(count - pc);
        } else if (op >= 25 && op <= 29) { // Mostly forward, now and then back or out
            const u32 offset = random(10) == 0   ? 0x1000
                               : random(10) == 0 ? static_cast<u32>(-1) & 0x1fff
                                                 : 1 + random(3);
            mme.imm[lane] = offset | (random(2) << 15) | (random(4) == 0 ? 0x4000 : 0);
        } else if (op == 30 || op == 31) {
            mme.src_a[lane] = random(4) == 0 ? random(5) : 25;
            mme.src_b[lane] = op == 30 ? 24 : mme.src_b[lane];
            mme.imm[lane] = random(16);
        }
    }
    for (u32 out = 0; out < 2; ++out) {
        constexpr std::array<u32, 9> values{1, 2, 3, 4, 5, 6, 8, 9, 10};
        if (random(2) == 0) {
            mme.out_method[out] = random(6) == 0 ? 1 + random(4) : 5 + random(2);
            if (mme.out_method[out] >= 5 && mme.op[mme.out_method[out] - 5] == 0) {
                // A method of a few, with an increment
                mme.imm[mme.out_method[out] - 5] = (random(3) << 12) | (0x200 + random(24));
            }
        }
        if (random(2) == 0) {
            mme.out_emit[out] = values[random(static_cast<u32>(values.size()))];
        }
    }
    return mme;
}

} // Anonymous namespace

TEST_CASE("Direct macro: random code does what the other compiler's does", "[video_core][macro]") {
    const auto harness = std::make_unique<Harness>();
    Tegra::TuringMacroJit jit;
    std::mt19937 rng{1};
    u32 compiled = 0;
    constexpr u32 rounds = 6000;
    for (u32 round = 0; round < rounds; ++round) {
        CAPTURE(round);
        const u32 count = 2 + rng() % 12;
        std::vector<Mme> instructions;
        for (u32 pc = 0; pc < count; ++pc) {
            instructions.push_back(RandomInstruction(rng, pc, count));
        }
        // An end every path that falls through comes to
        instructions.push_back(Mme{.end = true});
        instructions.push_back(Mme{});
        instructions.push_back(Mme{.end = true});
        instructions.push_back(Mme{});
        const auto code = Code(instructions);
        harness->Fill(rng);
        for (u32 call = 0; call < 4; ++call) {
            std::vector<u32> parameters(40);
            for (u32& parameter : parameters) {
                parameter = rng() % 4 == 0 ? static_cast<u32>(rng()) : rng() % 4;
            }
            compiled += Same(*harness, jit, code, parameters);
        }
    }
    // Most of it: the test means little if the compiler turns the code down.
    CHECK(compiled > rounds * 4 * 3 / 4);
}

TEST_CASE("Direct macro: only writes that change something leave the code", "[video_core][macro]") {
    const auto harness = std::make_unique<Harness>();
    auto& machine = harness->machine;
    machine.skip_mask[0x201] = machine.skip_mask[0x202] = machine.skip_mask[0x204] = 1;
    const auto code = Code(std::vector<Mme>{Fifo(0x201), Fifo(0x202, true), Fifo(0x204)});
    const auto& program = harness->Compile(code);
    REQUIRE(program.entry != nullptr);
    CHECK(program.parameters == 3);
    CHECK_FALSE(program.reads_dram);
    REQUIRE(harness->Run(program, std::array<u32, 3>{1, 2, 3}));
    CHECK(harness->calls == Writes{{0x201, 1}, {0x202, 2}, {0x204, 3}});
    REQUIRE(harness->Run(program, std::array<u32, 3>{1, 7, 3}));
    CHECK(harness->calls == Writes{{0x202, 7}});
    machine.shadow[0x201] = 9;    // Only the shadow RAM differs
    machine.skip_mask[0x204] = 0; // The back may hold another value
    REQUIRE(harness->Run(program, std::array<u32, 3>{1, 7, 3}));
    CHECK(harness->calls == Writes{{0x201, 1}, {0x204, 3}});
}

TEST_CASE("Direct macro: once a computed method set the shadow RAM's mode, every write leaves",
          "[video_core][macro]") {
    const auto harness = std::make_unique<Harness>();
    harness->machine.skip_mask[0x201] = harness->machine.skip_mask[0x202] = 1;
    // The first parameter names the method of the second.
    const Mme computed{.out_method = {3, 0}, .out_emit = {4, 0}};
    const auto code = Code(std::vector<Mme>{computed, Fifo(0x201), computed, Mme{.end = true}, {}});
    const auto& program = harness->Compile(code);
    REQUIRE(program.entry != nullptr);
    REQUIRE(harness->Run(program, std::array<u32, 5>{0x203, 1, 0, 0x202, 0}));
    CHECK(harness->calls == Writes{{0x203, 1}});
    REQUIRE(harness->Run(program, std::array<u32, 5>{ControlMethod, 1, 0, 0x202, 0}));
    CHECK(harness->calls == Writes{{ControlMethod, 1}, {0x201, 0}, {0x202, 0}});
    CHECK_FALSE(harness->Run(program, std::array<u32, 5>{0xe00, 1, 0, 0x202, 0}));
}

TEST_CASE("Direct macro: an emit of a computed method may move the parameters",
          "[video_core][macro]") {
    const auto harness = std::make_unique<Harness>();
    const Mme computed{.out_method = {3, 0}, .out_emit = {4, 0}};
    const auto code = Code(std::vector<Mme>{computed, Fifo(0x201), Fifo(0x202, true), Fifo(0x204)});
    // As an MME DMA into the FIFO: the vector grows into other memory.
    struct Moving {
        std::vector<u32> fifo;
        Writes calls;
    } moving{.fifo = {0x158, 1, 11, 12, 13}, .calls = {}};
    TuringMacroDirect direct{TuringMacroDirect::Layout{
        .num_regs = NumRegs,
        .control_method = ControlMethod,
        .skippable = [](u32) { return false; },
        .emitter = [](u32) -> TuringMacroDirect::EmitFn {
            return [](TuringMacroDirect::Context* context, u32 method, u32 value) {
                auto& self = *static_cast<Moving*>(context->user);
                self.calls.emplace_back(method, value);
                if (method == 0x158) {
                    std::vector<u32> moved = self.fifo;
                    moved.push_back(99);
                    std::ranges::fill(self.fifo, 0xdeadU);
                    self.fifo.swap(moved);
                    context->params = self.fifo.data();
                }
                return true;
            };
        },
    }};
    const auto& moves = direct.Get(code, 1, 0, [](const auto&, const auto&) {});
    REQUIRE(moves.entry != nullptr);
    TuringMacroDirect::Context context{
        .user = &moving,
        .params = moving.fifo.data(),
        .regs = harness->machine.regs.data(),
    };
    CHECK(moves.entry(&context) == 0);
    CHECK(moving.calls == Writes{{0x158, 1}, {0x201, 11}, {0x202, 12}, {0x204, 13}});
}

TEST_CASE("Direct macro: gives up when macros are uploaded over and over", "[video_core][macro]") {
    const auto harness = std::make_unique<Harness>();
    const auto code = Code(std::vector<Mme>{Fifo(0x201, true), Fifo(0x202)});
    for (u32 upload = 0; upload < TuringMacroDirect::MaxDiscards; ++upload) {
        ++harness->generation;
        REQUIRE(harness->Compile(code).entry != nullptr);
    }
    CHECK_FALSE(harness->direct->GaveUp());
    ++harness->generation;
    CHECK(harness->Compile(code).entry == nullptr);
    CHECK(harness->direct->GaveUp());
}

TEST_CASE("Direct macro: what it leaves to the other compiler", "[video_core][macro]") {
    const auto harness = std::make_unique<Harness>();
    const auto reason = [&](std::initializer_list<Mme> instructions) -> std::string_view {
        ++harness->generation;
        const auto& program =
            harness->Compile(Code(std::span<const Mme>{instructions.begin(), instructions.size()}));
        CHECK((program.entry != nullptr) == harness->reason.empty());
        return harness->reason;
    };
    const Mme load{.dst = {0, 24}, .src_a = {28, 24}};
    const Mme loop{.op = {23, 0}, .src_a = {0, 24}, .imm = {2, 0}};
    const Mme again{.op = {29, 0}, .src_a = {0, 24}, .imm = {0x1fff, 0}};
    CHECK(reason({Fifo(0x200, true), Fifo(0x201)}).empty());
    // A loop as often as a parameter says, and one until a register is 0.
    CHECK_FALSE(reason({load, loop, Fifo(0x200), Fifo(0x201, true), Fifo(0x202)}).empty());
    const Mme read{.op = {22, 0}, .dst = {0, 24}, .src_a = {25, 24}, .imm = {0x100, 0}};
    CHECK_FALSE(reason({read, again, Fifo(0x201, true), Fifo(0x202)}).empty());
    // An MME DMA, the shadow RAM's mode, a macro method, and code that isn't there.
    CHECK_FALSE(reason({Fifo(0x158, true), Fifo(0x200)}).empty());
    CHECK_FALSE(reason({Fifo(ControlMethod, true), Fifo(0x200)}).empty());
    CHECK_FALSE(reason({Fifo(0xe00, true), Fifo(0x200)}).empty());
    CHECK_FALSE(reason({Fifo(0x200), Fifo(0x201)}).empty());
}

#endif
