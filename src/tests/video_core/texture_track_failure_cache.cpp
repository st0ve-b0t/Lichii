// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// The bindless handle search recursed into a new search for each operand of every 32-bit Or,
// shift by an immediate and And it met, and kept only what it found, so each level searched all
// the levels below it again: twice the work per level (a fuzzed program's 33 levels had not
// finished after 10 minutes), and a stack overflow for a long chain. It now keeps what it did not
// find too, and gives up a search nested past a fixed depth as it gives up one that comes back to a
// value it is resolving. What it finds is unchanged. The programs are written by hand from the
// instruction encodings.

#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <process.h>
#include <windows.h>
#else
#include <pthread.h>
#endif

#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/object_pool.h"
#include "shader_recompiler/shader_info.h"

namespace {

constexpr u64 Sched = 0x001F8000FC0007E0ULL;
constexpr u64 Exit = 0xE30000000007000FULL;
constexpr u64 PredicateTrue = 0x7ULL << 16;

constexpr u64 Mov32i(u32 reg, u32 value) {
    return (0x010ULL << 52) | (u64{value} << 20) | (0xFULL << 12) | PredicateTrue | reg;
}
/// MOV dest, c[binding][word_offset * 4], all components.
constexpr u64 MovCbuf(u32 dest, u32 binding, u32 word_offset) {
    return (0x4C98ULL << 48) | (0xFULL << 39) | (u64{binding} << 34) | (u64{word_offset} << 20) |
           PredicateTrue | dest;
}
/// SHL dest, src, imm.
constexpr u64 ShlImm(u32 dest, u32 src, u32 imm) {
    return (0x3848ULL << 48) | (u64{imm} << 20) | PredicateTrue | (u64{src} << 8) | dest;
}
/// TEX.B 2D dest, coord (two registers), handle in `handle`, all components, no residency.
constexpr u64 TexBindless(u32 dest, u32 coord, u32 handle) {
    return (0x37AULL << 54) | (0x7ULL << 51) | (0xFULL << 31) | (2ULL << 28) | (u64{handle} << 20) |
           PredicateTrue | (u64{coord} << 8) | dest;
}
/// LOP.OR dest, a, b (registers): opcode 0101 1100 0100 0, the operation (OR = 1) in bits 41..42.
constexpr u64 LopOr(u32 dest, u32 a, u32 b) {
    return (0x5C40ULL << 48) | (1ULL << 41) | (u64{b} << 20) | PredicateTrue | (u64{a} << 8) | dest;
}
/// POPC dest, src (register): opcode 0101 1100 0000 1. The handle builder does not take it.
constexpr u64 PopcReg(u32 dest, u32 src) {
    return (0x5C08ULL << 48) | (u64{src} << 20) | PredicateTrue | dest;
}
// Words decoded and checked independently.
static_assert(MovCbuf(0, 1, 0x10) == 0x4C98078401070000ULL);
static_assert(ShlImm(0, 0, 1) == 0x3848000000170000ULL);
static_assert(TexBindless(4, 2, 0) == 0xDEB80007A0070204ULL);

/// @P0 BRA by `offset` bytes from the next instruction.
constexpr u64 BranchIfP0(s32 offset) {
    return (0xE24ULL << 52) | ((static_cast<u64>(offset) & 0xFFFFFF) << 20) | 0xF;
}

/// A compute program: the instructions laid out around the scheduling words; `branch_back` maps
/// the index of a @P0 BRA to the index of the instruction it goes back to.
std::vector<u64> Layout(const std::vector<u64>& instructions,
                        const std::vector<std::pair<std::size_t, std::size_t>>& branch_back = {}) {
    std::vector<u32> addresses;
    for (u32 address = 0; addresses.size() < instructions.size(); address += 8) {
        if (address % 32 != 0) {
            addresses.push_back(address);
        }
    }
    std::vector<u64> words(addresses.back() / 8 + 1, Sched);
    for (std::size_t index = 0; index < instructions.size(); ++index) {
        words[addresses[index] / 8] = instructions[index];
    }
    for (const auto& [branch, target] : branch_back) {
        const s32 offset{static_cast<s32>(addresses[target]) - static_cast<s32>(addresses[branch]) -
                         8};
        words[addresses[branch] / 8] = BranchIfP0(offset);
    }
    return words;
}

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

struct Texture {
    u32 cbuf_index{};
    u32 cbuf_offset{};
    bool has_program{};
    std::vector<u32> program;
};

struct Translated {
    std::vector<u64> words;
    bool finished{};
    std::string failure;
    std::vector<Texture> textures;
    u64 track_calls{};
};

void Translate(Translated& translated) {
    HandWrittenEnvironment env{translated.words};
    Shader::ObjectPool<Shader::IR::Inst> inst_pool{8192};
    Shader::ObjectPool<Shader::IR::Block> block_pool{32};
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_pool{32};
    try {
        Shader::Maxwell::Flow::CFG cfg{env, flow_pool, 0};
        const u64 calls_before{Shader::Optimization::TrackCalls()};
        const Shader::IR::Program program{Shader::Maxwell::TranslateProgram(
            inst_pool, block_pool, env, cfg, Shader::HostTranslateInfo{})};
        translated.track_calls = Shader::Optimization::TrackCalls() - calls_before;
        for (const auto& descriptor : program.info.texture_descriptors) {
            const bool has_program{descriptor.handle_program < program.info.handle_programs.size()};
            translated.textures.push_back(
                {descriptor.cbuf_index, descriptor.cbuf_offset, has_program,
                 has_program ? program.info.handle_programs[descriptor.handle_program]
                             : std::vector<u32>{}});
        }
    } catch (const std::exception& e) {
        translated.failure = e.what();
    } catch (...) {
        translated.failure = "an exception that is not a std::exception";
    }
    translated.finished = true;
}

// A search nested as deep as a 3000-link chain needed more than this stack.
constexpr std::size_t StackSize = std::size_t{1} << 20;

#ifdef _WIN32
unsigned __stdcall TranslateOnThread(void* argument) {
    Translate(*static_cast<Translated*>(argument));
    return 0;
}
#else
void* TranslateOnThread(void* argument) {
    Translate(*static_cast<Translated*>(argument));
    return nullptr;
}
#endif

/// Translates on a thread with a 1 MiB stack (TrackCalls counts per thread).
Translated TranslateWithSmallStack(
    const std::vector<u64>& instructions,
    const std::vector<std::pair<std::size_t, std::size_t>>& branch_back = {}) {
    Translated translated{.words = Layout(instructions, branch_back)};
#ifdef _WIN32
    const uintptr_t thread{_beginthreadex(nullptr, static_cast<unsigned>(StackSize),
                                          &TranslateOnThread, &translated,
                                          STACK_SIZE_PARAM_IS_A_RESERVATION, nullptr)};
    REQUIRE(thread != 0);
    const HANDLE handle{reinterpret_cast<HANDLE>(thread)};
    REQUIRE(WaitForSingleObject(handle, INFINITE) == WAIT_OBJECT_0);
    CloseHandle(handle);
#else
    pthread_attr_t attr;
    REQUIRE(pthread_attr_init(&attr) == 0);
    REQUIRE(pthread_attr_setstacksize(&attr, StackSize) == 0);
    pthread_t thread;
    REQUIRE(pthread_create(&thread, &attr, &TranslateOnThread, &translated) == 0);
    pthread_attr_destroy(&attr);
    REQUIRE(pthread_join(thread, nullptr) == 0);
#endif
    REQUIRE(translated.finished);
    return translated;
}

// Handle program words: an immediate, a constant buffer word, an or, a shift, a slot.
constexpr u32 OpImmediate{static_cast<u32>(Shader::HandleOp::Immediate)};
constexpr u32 OpCbuf{static_cast<u32>(Shader::HandleOp::Cbuf)};
constexpr u32 OpOr{static_cast<u32>(Shader::HandleOp::Or)};
constexpr u32 OpShl{static_cast<u32>(Shader::HandleOp::Shl)};
constexpr u32 OpTee{static_cast<u32>(Shader::HandleOp::Tee)};
static_assert(OpImmediate == 0 && OpCbuf == 1 && OpOr == 8 && OpShl == 10 && OpTee == 34);

constexpr u64 CoordX = Mov32i(2, 0x3F000000);
constexpr u64 CoordY = Mov32i(3, 0x3F000000);

/// R0 = R10 | R11, then `links` times R0 = R0 | R12 (R10 to R12 are never written): no constant
/// buffer word anywhere.
std::vector<u64> OrChain(std::size_t links) {
    std::vector<u64> instructions{LopOr(0, 10, 11)};
    instructions.insert(instructions.end(), links, LopOr(0, 0, 12));
    return instructions;
}

/// R0 = c[1][0x40], then `links` times R0 <<= 1, sampled with R0.
std::vector<u64> ShiftChain(std::size_t links) {
    std::vector<u64> instructions{MovCbuf(0, 1, 0x10), CoordX, CoordY};
    instructions.insert(instructions.end(), links, ShlImm(0, 0, 1));
    instructions.insert(instructions.end(), {TexBindless(4, 2, 0), Exit});
    return instructions;
}

} // Anonymous namespace

TEST_CASE("Nested Ors that reach no constant buffer word are searched in linear time",
          "[shader][texture_track_failure_cache]") {
    // 28 nested Ors: the search made 2^30 Track calls when only found words were kept (minutes).
    constexpr std::size_t Links{28};
    std::vector<u64> instructions{OrChain(Links)};
    instructions.insert(instructions.end(), {CoordX, CoordY, TexBindless(4, 2, 0), Exit});
    const Translated translated{TranslateWithSmallStack(instructions)};
    REQUIRE(translated.failure.empty());
    CHECK(translated.track_calls <= 4 * (Links + 2));
    // Not tracked to a word, the handle is built per draw from the Ors, as before.
    REQUIRE(translated.textures.size() == 1);
    CHECK(translated.textures[0].has_program);
}

// A guard, not a reproduction: this passes without the change too.
TEST_CASE("A word found beside a value not found is still found",
          "[shader][texture_track_failure_cache]") {
    // R1 = c[1][0x40]; R5 = R10 | R11; sample with R1 | R5, then with R5 | R1. The first search
    // keeps that it found nothing for R5; the second takes that from the cache for its first
    // operand and still finds the word through the second, as before.
    const Translated translated{TranslateWithSmallStack(
        {MovCbuf(1, 1, 0x10), LopOr(5, 10, 11), LopOr(0, 1, 5), LopOr(6, 5, 1), CoordX, CoordY,
         TexBindless(4, 2, 0), TexBindless(8, 2, 6), Exit})};
    REQUIRE(translated.failure.empty());
    // Both are bound to the word, so they share one descriptor.
    REQUIRE(translated.textures.size() == 1);
    CHECK(!translated.textures[0].has_program);
    CHECK(translated.textures[0].cbuf_index == 1);
    CHECK(translated.textures[0].cbuf_offset == 0x40);
}

TEST_CASE("A search nests 64 levels deep and no deeper", "[shader][texture_track_failure_cache]") {
    // Each shift nests a search; the word is one level below the last shift.
    const Translated within{TranslateWithSmallStack(ShiftChain(63))};
    REQUIRE(within.failure.empty());
    REQUIRE(within.textures.size() == 1);
    CHECK(!within.textures[0].has_program);
    CHECK(within.textures[0].cbuf_index == 1);
    CHECK(within.textures[0].cbuf_offset == 0x40);
    // One level more is given up like a search that comes back to a value: built per draw.
    const Translated past{TranslateWithSmallStack(ShiftChain(64))};
    REQUIRE(past.failure.empty());
    REQUIRE(past.textures.size() == 1);
    CHECK(past.textures[0].has_program);
}

TEST_CASE("A chain of 3000 Ors is searched without overflowing the stack",
          "[shader][texture_track_failure_cache]") {
    // POPC on top: the per-draw handle build gives up at once, so only the search goes deep.
    std::vector<u64> instructions{OrChain(3000)};
    instructions.insert(instructions.end(),
                        {PopcReg(4, 0), CoordX, CoordY, TexBindless(8, 2, 4), Exit});
    const Translated translated{TranslateWithSmallStack(instructions)};
    // Nothing tracks the handle, so the texture pass refuses the program, as it did a short chain.
    CHECK(translated.failure.find("Failed to track bindless texture") != std::string::npos);
}

TEST_CASE("A miss kept by a search that is then cut is not kept",
          "[shader][texture_track_failure_cache]") {
    // R0 = c[1][0x40]; do { R0 <<= 1; } while (P0); R6 = R10 | R11; sample with R6 | R0. The
    // search keeps its miss for R6, then comes back to the loop's shift and is cut, which drops
    // that miss with the rest: the handle is built per draw exactly as without the miss cache.
    const Translated translated{
        TranslateWithSmallStack({MovCbuf(0, 1, 0x10), CoordX, CoordY, ShlImm(0, 0, 1), 0,
                                 LopOr(6, 10, 11), LopOr(7, 6, 0), TexBindless(4, 2, 7), Exit},
                                {{4, 3}})};
    REQUIRE(translated.failure.empty());
    REQUIRE(translated.textures.size() == 1);
    REQUIRE(translated.textures[0].has_program);
    // As #3018 builds it: (R10 | R11), read as zeros, kept in slot 0; c[1][0x40], kept in slot 1,
    // shifted once (the phi rule's guess); the two or'ed.
    CHECK(translated.textures[0].program == std::vector<u32>{OpImmediate, 0, OpImmediate, 0, OpOr,
                                                             OpTee, 0, OpCbuf, 1, 0x40, OpTee, 1,
                                                             OpImmediate, 1, OpShl, OpOr});
}
