// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Calls the recompiler can't inline are refused, as a program it cannot handle, instead of running
// out of stack or memory or escaping the caches: a call cycle, calls nested past the limit, calls
// whose inlining copies the program past its budget, and a return from the entry function. The
// programs are written by hand from the instruction encodings.

#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/environment.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/frontend/maxwell/structured_control_flow.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/object_pool.h"

namespace {

constexpr u64 Sched = 0x001F8000FC0007E0ULL;
constexpr u64 Exit = 0xE30000000007000FULL;
constexpr u64 Ret = 0xE32000000007000FULL;

/// A call to `target` from the instruction at `pc` (relative to the next instruction).
constexpr u64 Call(u32 pc, u32 target) {
    const u64 offset{static_cast<u64>(static_cast<s64>(target) - static_cast<s64>(pc) - 8) &
                     0xFFFFFF};
    return 0xE260000000070000ULL | (offset << 20) | 0xF;
}
// A call to the next instruction, and one to itself, as an assembler encodes them.
static_assert(Call(0x8, 0x10) == 0xE26000000007000FULL);
static_assert(Call(0x8, 0x8) == 0xE2600FFFFF87000FULL);

/// A compute program from instructions that know their own address and the addresses of the
/// others: `make(addresses, index)` encodes instruction `index`.
class Program {
public:
    template <typename Make>
    Program(std::size_t count, Make&& make) {
        // Where each instruction goes, around the scheduling words.
        std::vector<u32> addresses;
        for (u32 address = 0; addresses.size() < count; address += 8) {
            if (address % 32 != 0) {
                addresses.push_back(address);
            }
        }
        words.assign(addresses.back() / 8 + 1, Sched);
        for (std::size_t index = 0; index < count; ++index) {
            words[addresses[index] / 8] = make(addresses, index);
        }
    }
    std::vector<u64> words;
};

class HandWrittenEnvironment final : public Shader::Environment {
public:
    explicit HandWrittenEnvironment(std::vector<u64> code_) : code{std::move(code_)} {
        stage = Shader::Stage::Compute;
        start_address = 0;
    }

    u64 ReadInstruction(u32 address) override {
        const std::size_t index = address / sizeof(u64);
        return index < code.size() ? code[index] : 0;
    }
    u32 ReadCbufValue(u32, u32) override {
        return 0;
    }
    Shader::TextureType ReadTextureType(u32) override {
        return Shader::TextureType::Color2D;
    }
    Shader::TexturePixelFormat ReadTexturePixelFormat(u32) override {
        return {};
    }
    bool IsTexturePixelFormatInteger(u32) override {
        return false;
    }
    u32 ReadViewportTransformState() override {
        return 0;
    }
    u32 TextureBoundBuffer() const override {
        return 0;
    }
    u32 LocalMemorySize() const override {
        return 0;
    }
    u32 SharedMemorySize() const override {
        return 0;
    }
    std::array<u32, 3> WorkgroupSize() const override {
        return {32, 1, 1};
    }
    bool HasHLEMacroState() const override {
        return false;
    }
    std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32, u32) override {
        return std::nullopt;
    }
    void Dump(u64, u64) override {}

private:
    std::vector<u64> code;
};

/// Translates the program: the message of the NotImplementedException it throws, or "".
std::string Translate(const Program& program) {
    HandWrittenEnvironment env{program.words};
    Shader::ObjectPool<Shader::IR::Inst> inst_pool{8192};
    Shader::ObjectPool<Shader::IR::Block> block_pool{32};
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_pool{32};
    try {
        Shader::Maxwell::Flow::CFG cfg{env, flow_pool, 0};
        (void)Shader::Maxwell::TranslateProgram(inst_pool, block_pool, env, cfg,
                                                Shader::HostTranslateInfo{});
    } catch (const Shader::NotImplementedException& exception) {
        return exception.what();
    }
    return {};
}

/// The entry calls function 0; function i calls function i + 1 and returns; the last returns.
Program CallChain(std::size_t functions) {
    // The entry is a call and an exit; each function a call and a return, the last a return.
    const std::size_t count{2 + functions * 2 - 1};
    return Program{count, [&](const std::vector<u32>& at, std::size_t index) -> u64 {
        const auto function_start = [&](std::size_t function) { return at[2 + function * 2]; };
        if (index == 0) {
            return Call(at[0], function_start(0));
        }
        if (index == 1) {
            return Exit;
        }
        const std::size_t function{(index - 2) / 2};
        const bool is_call{(index - 2) % 2 == 0 && function + 1 < functions};
        return is_call ? Call(at[index], function_start(function + 1)) : Ret;
    }};
}

/// Each of `calls` instructions calls the next one, then an exit. Function i is the program from
/// instruction i on, so its copies double with each call before it: 2^(calls + 1) - 1 blocks in
/// all, from (calls + 1) * (calls + 2) / 2.
Program CallsToNext(std::size_t calls) {
    return Program{calls + 1, [&](const std::vector<u32>& at, std::size_t index) -> u64 {
        return index < calls ? Call(at[index], at[index + 1]) : Exit;
    }};
}

/// The entry calls a helper from `sites` places; helper i calls helper i + 1 and returns, the last
/// of `depth` helpers returns.
Program HelperFromSites(std::size_t sites, std::size_t depth) {
    const std::size_t count{sites + 1 + depth * 2 - 1};
    return Program{count, [&](const std::vector<u32>& at, std::size_t index) -> u64 {
        const auto helper_start = [&](std::size_t helper) { return at[sites + 1 + helper * 2]; };
        if (index < sites) {
            return Call(at[index], helper_start(0));
        }
        if (index == sites) {
            return Exit;
        }
        const std::size_t helper{(index - sites - 1) / 2};
        const bool is_call{(index - sites - 1) % 2 == 0 && helper + 1 < depth};
        return is_call ? Call(at[index], helper_start(helper + 1)) : Ret;
    }};
}

/// The entry calls a leaf, then a chain of `functions` whose last calls the leaf again,
/// `functions` + 1 calls deep. The leaf is a chain of `leaf_calls` + 1 functions, each calling the
/// next, so calls nest `leaf_calls` deeper in it.
Program LeafCalledShallowThenDeep(std::size_t functions, std::size_t leaf_calls) {
    // Entry: call the leaf, call the chain, exit. Each function but the leaf's last: call, return.
    const std::size_t leaf_start{3 + functions * 2};
    const std::size_t count{leaf_start + leaf_calls * 2 + 1};
    return Program{count, [&](const std::vector<u32>& at, std::size_t index) -> u64 {
        switch (index) {
        case 0:
            return Call(at[0], at[leaf_start]);
        case 1:
            return Call(at[1], at[3]);
        case 2:
            return Exit;
        default:
            break;
        }
        if (index == count - 1 || (index - 3) % 2 == 1) {
            return Ret;
        }
        // The chain's last calls the leaf; every other function calls the one after it.
        return Call(at[index], index + 2 == leaf_start ? at[leaf_start] : at[index + 2]);
    }};
}

/// Translates the program and checks that the blocks counted before inlining are those inlined.
bool TranslatesAsCounted(const Program& program) {
    if (!Translate(program).empty()) {
        return false;
    }
    const auto [checked, built] = Shader::Maxwell::LastStructuredBlocks();
    return checked == built && built > 0;
}

} // Anonymous namespace

TEST_CASE("A chain of calls translates", "[shader][recursion]") {
    CHECK(Translate(CallChain(3)).empty());
}

TEST_CASE("A program that calls itself is refused", "[shader][recursion]") {
    // The entry calls its own first instruction.
    const Program program{2, [](const std::vector<u32>& at, std::size_t index) -> u64 {
        return index == 0 ? Call(at[0], at[0]) : Exit;
    }};
    CHECK(Translate(program).find("Recursive call") != std::string::npos);
}

TEST_CASE("Two functions that call each other are refused", "[shader][recursion]") {
    // Entry: call A, exit. A: call B, return. B: call A, return.
    const Program program{6, [](const std::vector<u32>& at, std::size_t index) -> u64 {
        switch (index) {
        case 0:
            return Call(at[0], at[2]);
        case 2:
            return Call(at[2], at[4]);
        case 4:
            return Call(at[4], at[2]);
        case 1:
            return Exit;
        default:
            return Ret;
        }
    }};
    CHECK(Translate(program).find("Recursive call") != std::string::npos);
}

TEST_CASE("Calls nested past the limit are refused", "[shader][recursion]") {
    CHECK(Translate(CallChain(64)).empty());
    CHECK(Translate(CallChain(65)).find("A call nested deeper than 64") != std::string::npos);
}

TEST_CASE("A return from the entry function is refused", "[shader][recursion]") {
    const Program program{1, [](const std::vector<u32>&, std::size_t) -> u64 { return Ret; }};
    CHECK(Translate(program).find("A return outside a called function") != std::string::npos);
}

TEST_CASE("A program refused while its tree is built counts no blocks", "[shader][recursion]") {
    // The return is refused after the calls were checked and the entry's blocks were counted.
    REQUIRE(TranslatesAsCounted(CallChain(3)));
    const Program program{1, [](const std::vector<u32>&, std::size_t) -> u64 { return Ret; }};
    REQUIRE(Translate(program).find("A return outside a called function") != std::string::npos);
    const auto [checked, built] = Shader::Maxwell::LastStructuredBlocks();
    CHECK(checked == 0);
    CHECK(built == 0);
}

TEST_CASE("A function called shallow, then past the limit, is refused", "[shader][recursion]") {
    // Inlining builds each function's copies separately, so a function seen once must still be
    // checked where it is called deeper, with the calls nested in it.
    CHECK(TranslatesAsCounted(LeafCalledShallowThenDeep(63, 0)));
    CHECK(Translate(LeafCalledShallowThenDeep(64, 0)).find("A call nested deeper than 64") !=
          std::string::npos);
    CHECK(TranslatesAsCounted(LeafCalledShallowThenDeep(61, 2)));
    CHECK(Translate(LeafCalledShallowThenDeep(62, 2)).find("A call nested deeper than 64") !=
          std::string::npos);
}

TEST_CASE("Calls that copy the program past the budget are refused before inlining",
          "[shader][recursion]") {
    // 17 calls nest only 17 deep, but inlining them copies 2^18 - 1 blocks from a program of 171:
    // over the budget of 2^17. None is inlined.
    REQUIRE(TranslatesAsCounted(CallsToNext(11)));
    CHECK(Shader::Maxwell::LastStructuredBlocks().built == 4095);
    CHECK(Translate(CallsToNext(17)).find("Inlining the calls into more than 131072 blocks") !=
          std::string::npos);
    const auto [checked, built] = Shader::Maxwell::LastStructuredBlocks();
    CHECK(checked == 0);
    CHECK(built == 0);
}

TEST_CASE("A helper called from many places translates up to the budget",
          "[shader][recursion]") {
    // Calls to a chain of 32 helpers: the entry's blocks (one per call and the exit) and 63 per
    // call. 2,000 calls: 2,001 + 2,000 * 63 = 128,001 blocks, under 2^17. 2,100 calls: 134,401.
    CHECK(TranslatesAsCounted(HelperFromSites(2000, 32)));
    CHECK(Shader::Maxwell::LastStructuredBlocks().built == 2001 + 2000 * 63);
    CHECK(Translate(HelperFromSites(2100, 32)).find("Inlining the calls into more than 131072") !=
          std::string::npos);
}
