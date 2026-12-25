// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <functional>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "common/common_types.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/frontend/maxwell/decode.h"
#include "shader_recompiler/frontend/maxwell/opcodes.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/object_pool.h"
#include "shader_recompiler/profile.h"
#include "video_core/shader_environment.h"
#include "video_core/stage_cache.h"

namespace {

using Shader::MAX_PROGRAM_SIZE;
using Shader::Maxwell::Opcode;

constexpr u64 Nop = 0x50B0000000070F00ULL;  // NOP: neither branches nor exits
constexpr u64 Exit = 0xE30000000007000FULL; // EXIT, unconditional

/// BRA, unconditional, to `target` from an instruction at `pc` (the offset counts from the next
/// instruction).
constexpr u64 Branch(u32 pc, u32 target) {
    const u32 offset = target - (pc + 8);
    return 0xE24000000007000FULL | (u64{offset & 0xFFFFFF} << 20);
}

constexpr u64 Return = 0xE32000000007000FULL; // RET, unconditional

/// JMP, to `target` whatever the distance.
constexpr u64 AbsoluteJump(u32 target) {
    return 0xE21000000007000FULL | (u64{target} << 20);
}

/// JMX on R1, flow test T.
constexpr u64 IndirectJump = 0xE20000000007000FULL | (1ULL << 8);

/// BRX on R1, relative to the next instruction, flow test T.
constexpr u64 IndirectBranch = 0xE25000000007000FULL | (1ULL << 8);

/// JCAL, to `target` whatever the distance.
constexpr u64 AbsoluteCall(u32 target) {
    return 0xE220000000000040ULL | (u64{target} << 20);
}

/// CAL, to `target` from an instruction at `pc`.
constexpr u64 Call(u32 pc, u32 target) {
    const u32 offset = target - (pc + 8);
    return 0xE260000000000040ULL | (u64{offset & 0xFFFFFF} << 20);
}

/// Instruction slots control flow analysis reads in a window of `bytes`: every fourth 8-byte slot
/// of a 32-byte group is a scheduling word, which it skips.
constexpr u64 InstructionReads(u64 bytes) {
    return bytes / sizeof(u64) / 4 * 3;
}

// More reads than any bounded analysis makes: past it the analysis is running away, and the test
// fails at once instead of walking the address space.
constexpr u64 ReadCap = MAX_PROGRAM_SIZE / sizeof(u64) + 4096;

// Guest memory filled with NOPs, with optional instructions at given addresses.
class NopMemory final : public Shader::Environment {
public:
    NopMemory() {
        stage = Shader::Stage::Compute;
    }
    u64 ReadInstruction(u32 address) override {
        if (++reads > read_cap) {
            throw std::runtime_error("analysis ran past every bound");
        }
        for (const auto& [at, word] : words) {
            if (at && *at == address) {
                return word;
            }
        }
        return code ? code(address).value_or(Nop) : Nop;
    }
    u32 ProgramSizeLimit() const override {
        return limit;
    }
    u32 ReadCbufValue(u32, u32 offset) override {
        return cbuf ? cbuf(offset) : 0;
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
        return {1, 1, 1};
    }
    bool HasHLEMacroState() const override {
        return false;
    }
    std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32, u32) override {
        return std::nullopt;
    }
    void Dump(u64, u64) override {}

    std::array<std::pair<std::optional<u32>, u64>, 2> words{};
    std::function<std::optional<u64>(u32 address)> code; // where words has none
    std::function<u32(u32 offset)> cbuf;
    u32 limit{MAX_PROGRAM_SIZE};
    u64 read_cap{ReadCap};
    u64 reads{};
};

/// The shader cache's environment over a program it holds whole, as for a lowered native
/// program: `bytes` of NOPs from address 0 with an EXIT in the last instruction slot. Reads past
/// the held code would go to guest memory, which this environment has none of, so the program
/// is longer than every read the analysis makes.
class HeldProgram final : public VideoCommon::GenericEnvironment {
public:
    HeldProgram(u32 bytes, bool native) {
        stage = Shader::Stage::Compute;
        code.assign(bytes / sizeof(u64) + 4, Nop);
        exit_address = bytes - static_cast<u32>(sizeof(u64));
        code[exit_address / sizeof(u64)] = Exit;
        cached_lowest = 0;
        cached_highest = static_cast<u32>((code.size() - 1) * sizeof(u64));
        workgroup_size = {1, 1, 1};
        // A lowered native program records how much native code it came from.
        native_source_size = native ? bytes : 0;
    }

    u32 exit_address{};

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
    std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32, u32) override {
        return std::nullopt;
    }
};

/// The same program as a disk cache record replays it.
VideoCommon::FileEnvironment Recorded(const HeldProgram& program) {
    std::ostringstream out{std::ios::binary};
    program.Serialize(out, 0);
    const std::string bytes = out.str();
    std::istringstream in{bytes, std::ios::binary};
    VideoCommon::FileEnvironment file;
    file.Deserialize(in, static_cast<std::streamoff>(bytes.size()));
    return file;
}

void Analyze(Shader::Environment& env, u32 start) {
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> blocks{32};
    Shader::Maxwell::Flow::CFG cfg{env, blocks, start};
}

/// The SPIR-V of a program, which TranslateProgram and the backend walk again block by block.
std::vector<u32> Translate(Shader::Environment& env, u32 start) {
    Shader::ObjectPool<Shader::IR::Inst> inst_pool{8192};
    Shader::ObjectPool<Shader::IR::Block> block_pool{32};
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_pool{32};
    Shader::Maxwell::Flow::CFG cfg{env, flow_pool, start};
    Shader::IR::Program program{
        Shader::Maxwell::TranslateProgram(inst_pool, block_pool, env, cfg, {})};
    Shader::Profile profile{};
    profile.supported_spirv = 0x00010300;
    return Shader::Backend::SPIRV::EmitSPIRV(profile, program);
}

// A window past 1 MiB: its EXIT is beyond a guest memory program's limit.
constexpr u32 LongProgram = MAX_PROGRAM_SIZE + 0x1000;

} // namespace

TEST_CASE("The test programs' instruction words decode as intended", "[shader][control_flow]") {
    CHECK(Shader::Maxwell::Decode(Nop) == Opcode::NOP);
    CHECK(Shader::Maxwell::Decode(Exit) == Opcode::EXIT);
    CHECK(Shader::Maxwell::Decode(Branch(0x108, 0x8)) == Opcode::BRA);
    CHECK(Shader::Maxwell::Decode(Return) == Opcode::RET);
    CHECK(Shader::Maxwell::Decode(AbsoluteCall(0x700008)) == Opcode::JCAL);
    CHECK(Shader::Maxwell::Decode(Call(0x8, 0x108)) == Opcode::CAL);
    CHECK(Shader::Maxwell::Decode(AbsoluteJump(0x700008)) == Opcode::JMP);
    CHECK(Shader::Maxwell::Decode(IndirectJump) == Opcode::JMX);
    CHECK(Shader::Maxwell::Decode(IndirectBranch) == Opcode::BRX);
}

TEST_CASE("Control flow analysis of a program with no exit stops at the program size limit",
          "[shader][control_flow]") {
    for (const u32 start : {0u, 0x50u, 0x7fff'0000u}) {
        NopMemory env;
        CHECK_THROWS_AS(Analyze(env, start), Shader::RuntimeError);
        // Exactly the instruction slots of the window from the start, and not one more.
        CHECK(env.reads == InstructionReads(MAX_PROGRAM_SIZE));
    }
}

TEST_CASE("Control flow analysis accepts a program that ends at the size limit",
          "[shader][control_flow]") {
    for (const u32 start : {0u, 0x50u}) {
        // The last instruction slot inside the limit (offset 24 of its 32-byte group).
        NopMemory env;
        env.words[0] = {start + MAX_PROGRAM_SIZE - static_cast<u32>(sizeof(u64)), Exit};
        CHECK_NOTHROW(Analyze(env, start));
    }
}

TEST_CASE("Control flow analysis refuses a program whose exit is the first slot past the limit",
          "[shader][control_flow]") {
    // From 0x50 the slot at start + limit is an instruction, not a scheduling word: the first
    // address outside the window is read only if the bound lets it through.
    NopMemory env;
    env.words[0] = {0x50u + MAX_PROGRAM_SIZE, Exit};
    CHECK_THROWS_AS(Analyze(env, 0x50), Shader::RuntimeError);
    CHECK(env.reads == InstructionReads(MAX_PROGRAM_SIZE));
}

TEST_CASE("Control flow analysis follows a branch to before the program's start",
          "[shader][control_flow]") {
    // The program's first instruction branches 0x100 bytes back, below its start. This only checks
    // that the analysis follows it and ends: the structurizer lays the blocks out by address and
    // runs the lowest first, so the translation of such a program is wrong.
    NopMemory env;
    env.words[0] = {0x108u, Branch(0x108, 0x8)};
    env.words[1] = {0x10u, Exit};
    CHECK_NOTHROW(Analyze(env, 0x100));
    CHECK(env.reads == 3);
}

TEST_CASE("Control flow analysis that wraps past address 0 stops at the size limit",
          "[shader][control_flow]") {
    // The branch goes below address 0, to the top of the address space, and the NOPs there lead
    // back to the program.
    for (const u32 limit : {MAX_PROGRAM_SIZE, ~0U}) {
        NopMemory env;
        env.limit = limit;
        env.words[0] = {0x108u, Branch(0x108, 0xFFFFFF08)};
        CHECK_NOTHROW(Analyze(env, 0x100));
        CHECK(env.reads < 256);
    }
    // An EXIT in the last slot below the wrap ends a program there: it is translated too.
    NopMemory env;
    env.words[0] = {0x8u, Branch(0x8, 0xFFFFFF08)};
    env.code = [](u32 address) -> std::optional<u64> {
        return address == 0xFFFFFFF8 ? std::optional{Exit} : std::nullopt;
    };
    CHECK_NOTHROW(Translate(env, 0));
    CHECK(env.reads < 512);
}

TEST_CASE("A program that calls a library more than its size limit away is translated",
          "[shader][control_flow]") {
    // Mesa's nouveau compiler divides integers by a variable with an absolute call to a library at
    // the top of the code heap, which grows to 8 MiB with the programs below it. A library below
    // its programs is the same.
    constexpr u32 Quotient = 0x1234567;
    const auto place = GENERATE(std::pair{0U, 0x7FF008U}, std::pair{0x700000U, 0x8U});
    const u32 start{place.first};
    const u32 library{place.second};
    CAPTURE(start, library);
    NopMemory env;
    env.code = [start, library](u32 address) -> std::optional<u64> {
        if (address == library) { // MOV32I R0, Quotient
            return 0x0100000000000000ULL | (u64{Quotient} << 20) | (7ULL << 16) | (0xFULL << 12);
        }
        if (address == library + 8) {
            return Return;
        }
        switch (address - start) {
        case 0x8: // LDC.64 R2, c[0x0][0x110]: a storage buffer address
            return 0xEF90000000000000ULL | (5ULL << 48) | (0x110ULL << 20) | (0xFFULL << 8) | 2;
        case 0x10:
            return AbsoluteCall(library);
        case 0x18: // STG.E [R2], R0
            return 0xEED8000000000000ULL | (4ULL << 48) | (1ULL << 45) | (7ULL << 16) | (2ULL << 8);
        case 0x28:
            return Exit;
        default:
            return std::nullopt;
        }
    };
    const std::vector<u32> spirv{Translate(env, start)};
    CHECK(std::ranges::find(spirv, Quotient) != spirv.end());
}

TEST_CASE("Calls through garbage share one analysis limit", "[shader][control_flow]") {
    // Each function calls another 64 KiB on and returns after 32 KiB of NOPs, without end: no
    // function is near the limit, and neither is the main program.
    NopMemory env;
    env.code = [](u32 address) -> std::optional<u64> {
        switch (address % 0x10000) {
        case 0x8:
            return AbsoluteCall(address + 0x10000);
        case 0x8000 - 8:
            return address < 0x10000 ? Exit : Return;
        default:
            return std::nullopt;
        }
    };
    CHECK_THROWS_AS(Analyze(env, 0), Shader::RuntimeError);
    CHECK(env.reads == InstructionReads(MAX_PROGRAM_SIZE));
}

TEST_CASE("Functions that overlap share one analysis limit", "[shader][control_flow]") {
    // 5,000 calls of the next instruction, then an EXIT: 53 KiB of code, but every function runs
    // to the EXIT, 12.5 million instructions in all.
    NopMemory env;
    env.code = [](u32 address) -> std::optional<u64> {
        const u32 slot = InstructionReads(address / 32 * 32) + address % 32 / 8 - 1;
        const u32 next = address % 32 == 24 ? address + 16 : address + 8;
        return slot < 5000 ? AbsoluteCall(next) : Exit;
    };
    CHECK_THROWS_AS(Analyze(env, 0), Shader::RuntimeError);
    CHECK(env.reads == InstructionReads(MAX_PROGRAM_SIZE));
}

TEST_CASE("The searches for a program's indirect branch tables share a limit",
          "[shader][control_flow]") {
    constexpr u64 MaxTableReads = 4 * InstructionReads(MAX_PROGRAM_SIZE);
    NopMemory env;
    env.read_cap = 2 * MaxTableReads;
    SECTION("a distant branch with no table") {
        env.words[0] = {0x8u, AbsoluteJump(0x7000'0008)};
        env.words[1] = {0x7000'0008u, IndirectJump};
        CHECK_THROWS_AS(Analyze(env, 0), Shader::RuntimeError);
        // The jump and the branch, which the search reads once more before it counts.
        CHECK(env.reads == MaxTableReads + 3);
    }
    SECTION("branches that share a distant table") {
        // The first instructions load the table, then a jump leads to 63 branches at the given
        // distance. Each goes to the next one, 32 bytes on, or to an EXIT after them all.
        const auto distance = GENERATE(0x10000u, 0x40000u);
        CAPTURE(distance);
        env.code = [distance](u32 address) -> std::optional<u64> {
            constexpr u64 PT = 7ULL << 16;
            switch (address) {
            case 0x8: // IMNMX R3, R4, 1
                return 0x3820000000000000ULL | PT | (1ULL << 20) | (4ULL << 8) | 3;
            case 0x10: // SHL R2, R3, 2
                return 0x3848000000000000ULL | PT | (2ULL << 20) | (3ULL << 8) | 2;
            case 0x18: // LDC R1, c[0x0][R2]
                return 0xEF90000000000000ULL | PT | (4ULL << 48) | (2ULL << 8) | 1;
            case 0x28:
                return AbsoluteJump(distance + 8);
            default:
                if (address < distance) {
                    return std::nullopt;
                }
                return address < distance + 63 * 32 ? IndirectBranch : Exit;
            }
        };
        env.cbuf = [](u32 offset) { return (offset == 0 ? 32U : 64U * 32) - 8; }; // BRX adds 8
        // 63 searches of 6,144 instructions fit the limit; of 24,576 they don't.
        if (distance == 0x10000) {
            CHECK_FALSE(Translate(env, 0).empty());
            CHECK(env.reads > 3 * InstructionReads(MAX_PROGRAM_SIZE));
        } else {
            CHECK_THROWS_AS(Analyze(env, 0), Shader::RuntimeError);
            CHECK(env.reads <= MaxTableReads + 256);
        }
    }
}

TEST_CASE("Predicated instructions count once towards the analysis limit",
          "[shader][control_flow]") {
    // The analysis reads each twice: it ends the block before it, then starts one with it.
    static constexpr u64 PredicatedNop = Nop & ~0xF0000ULL; // @P0
    NopMemory env;
    env.read_cap = 2 * ReadCap;
    env.code = [](u32 address) -> std::optional<u64> {
        if (address == MAX_PROGRAM_SIZE - 8) {
            return Exit;
        }
        return address % 64 == 8 ? std::optional{PredicatedNop} : std::nullopt;
    };
    CHECK_NOTHROW(Analyze(env, 0));
    CHECK(env.reads > InstructionReads(MAX_PROGRAM_SIZE));
}

TEST_CASE("An environment that bounds its own reads can raise the analysis limit",
          "[shader][control_flow]") {
    NopMemory env;
    env.limit = 2 * MAX_PROGRAM_SIZE;
    env.words[0] = {MAX_PROGRAM_SIZE + 0x18u, Exit};
    CHECK_NOTHROW(Analyze(env, 0));
}

TEST_CASE("A lowered native program is analyzed past a guest memory program's limit",
          "[shader][control_flow]") {
    HeldProgram native{LongProgram, true};
    REQUIRE(native.exit_address >= MAX_PROGRAM_SIZE);
    CHECK_NOTHROW(Analyze(native, 0));

    // The same code, held but not lowered, is a guest memory program: refused at the limit.
    HeldProgram guest{LongProgram, false};
    CHECK_THROWS_AS(Analyze(guest, 0), Shader::RuntimeError);
}

TEST_CASE("A disk cache record is analyzed past a guest memory program's limit",
          "[shader][control_flow]") {
    // A record of the lowered program above, as the pipeline cache replays it at boot.
    HeldProgram native{LongProgram, true};
    VideoCommon::FileEnvironment record = Recorded(native);
    CHECK_NOTHROW(Analyze(record, 0));
}

TEST_CASE("A stage cache Recorder reports its environment's program size limit",
          "[shader][control_flow][stage_cache]") {
    NopMemory env;
    VideoCommon::StageCache::Recorder recorder{env};
    for (const u32 limit : {MAX_PROGRAM_SIZE, 2 * MAX_PROGRAM_SIZE, ~0U}) {
        env.limit = limit;
        CHECK(recorder.ProgramSizeLimit() == limit);
    }
    for (const bool native : {false, true}) {
        HeldProgram program{0x1000, native};
        VideoCommon::StageCache::Recorder held{program};
        CHECK(held.ProgramSizeLimit() == program.ProgramSizeLimit());
    }
}

TEST_CASE("A lowered native program recorded by the stage cache is analyzed past a guest memory "
          "program's limit",
          "[shader][control_flow][stage_cache]") {
    // The pipeline cache analyzes a stage through a Recorder when it records the stage for reuse,
    // over the shader cache's environment or, at boot, over the disk cache record.
    HeldProgram native{LongProgram, true};
    SECTION("the shader cache's environment") {
        VideoCommon::StageCache::Recorder recorder{native};
        CHECK_NOTHROW(Analyze(recorder, 0));
    }
    SECTION("its disk cache record") {
        VideoCommon::FileEnvironment record = Recorded(native);
        VideoCommon::StageCache::Recorder recorder{record};
        CHECK_NOTHROW(Analyze(recorder, 0));
    }
    SECTION("the same code, held but not lowered, is still refused at the limit") {
        HeldProgram guest{LongProgram, false};
        VideoCommon::StageCache::Recorder recorder{guest};
        CHECK_THROWS_AS(Analyze(recorder, 0), Shader::RuntimeError);
    }
}
