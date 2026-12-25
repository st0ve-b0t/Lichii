// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// Reads through bindless constant buffers that found no bound buffer and returned 0. Super Mario
// Galaxy 2 (Switch 2) has both kinds in the vertex shaders of its characters, which it drew black
// and without their skinned parts:
// - A guarded read (@P0 MOV R4, cx[UR4][0x24]), of a light's distance falloff. Lowering guarded
//   each step that decodes the buffer's address, which hid the descriptor behind phis.
// - A read through a descriptor table at a dynamic offset, of a bone matrix. No descriptor of the
//   table was bound.

#include <algorithm>
#include <array>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/object_pool.h"

namespace {

using Shader::Ampere::Instruction;
using Shader::Ampere::LowerToMaxwell;
namespace IR = Shader::IR;

constexpr u32 PointerOffset = 0x140;

// MOV R2, c[0x0][0x10]
constexpr Instruction LoadCondition{{0x00027a02, 0x00000400, 0x00000f00, 0}};
// ISETP.NE.AND P0, PT, R2, RZ, PT
constexpr Instruction SetP0{{0x0200720c, 0x000000ff, 0x03f05270, 0}};
// ULDC.64 UR4, c[0x0][0x140]
constexpr Instruction LoadPointer{{0x00047ab9, PointerOffset << 6, 0x00000a00, 0}};
// STS [R2+0x10], R4
constexpr Instruction StoreResult{{0x02007388, 0x00001004, 0x00000800, 0}};
constexpr Instruction Exit{{0x0000794d, 0, 0x03800000, 0}};

struct Read {
    const char* name;
    Instruction instruction;
};

// Reads of cx[UR4] under the guard given in bits 12-15.
constexpr std::array<Read, 5> Reads(u32 guard) {
    const u32 bits = guard << 12;
    return {{
        {"MOV R4, cx[UR4][0x24]", {{0x00040a02 | bits, 0x00000904, 0x08000f00, 0}}},
        {"FFMA R4, R2, R3, cx[UR4][0x20]", {{0x02040623 | bits, 0x00000804, 0x08010003, 0}}},
        {"FFMA R4, R2, cx[UR4][0x28], R3", {{0x02040a23 | bits, 0x00000a04, 0x08010003, 0}}},
        {"FMUL R4, R2, cx[UR4][0x14]", {{0x02040a20 | bits, 0x00000504, 0x08410000, 0}}},
        {"SHF.R.W.S32.HI R4, RZ, cx[UR4][0x12c], R2",
         {{0xff040a19 | bits, 0x00004b04, 0x08011c02, 0}}},
    }};
}

class NativeEnvironment final : public Shader::Environment {
public:
    explicit NativeEnvironment(const std::vector<u64>& instructions) {
        stage = Shader::Stage::Compute;
        start_address = 0;
        constexpr u64 Sched = 0x001F8000FC0007E0ULL;
        size_t next = 0;
        while (next < instructions.size()) {
            code.push_back(code.size() % 4 == 0 ? Sched : instructions[next++]);
        }
    }

    u64 ReadInstruction(u32 address) override {
        const size_t index = address / sizeof(u64);
        return index < code.size() ? code[index] : 0;
    }
    bool IsNativeProgram() const override {
        return true;
    }
    // The descriptor packs the address shifted, so it is not a pointer into mapped memory.
    bool IsCbufStorageBufferPointer(u32, u32) override {
        return false;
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
        return 0x1000;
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

size_t Count(const IR::Program& program, IR::Opcode opcode) {
    size_t count{};
    for (const IR::Block* const block : program.blocks) {
        count += std::ranges::count_if(block->Instructions(), [opcode](const IR::Inst& inst) {
            return inst.GetOpcode() == opcode;
        });
    }
    return count;
}

IR::Program Translate(const std::vector<u64>& instructions,
                      const Shader::HostTranslateInfo& host_info,
                      Shader::ObjectPool<IR::Inst>& inst_pool,
                      Shader::ObjectPool<IR::Block>& block_pool) {
    NativeEnvironment env{instructions};
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_pool{32};
    Shader::Maxwell::Flow::CFG cfg{env, flow_pool, 0};
    return Shader::Maxwell::TranslateProgram(inst_pool, block_pool, env, cfg, host_info);
}

// The value the program stores, with every bound constant buffer word reading `cbuf` and every
// bindless one `bindless`.
u64 Evaluate(const IR::Value& value, u32 cbuf, u32 bindless) {
    if (value.IsImmediate()) {
        return value.U32();
    }
    const IR::Inst& inst = *value.InstRecursive();
    const auto wide = [&](size_t index) { return Evaluate(inst.Arg(index), cbuf, bindless); };
    const auto arg = [&](size_t index) { return static_cast<u32>(wide(index)); };
    switch (inst.GetOpcode()) {
    case IR::Opcode::GetCbufU32:
        return cbuf;
    case IR::Opcode::LoadStorage32:
        return bindless;
    case IR::Opcode::BitwiseAnd32:
        return arg(0) & arg(1);
    case IR::Opcode::UMin32:
        return (std::min)(arg(0), arg(1));
    case IR::Opcode::ShiftRightArithmetic32:
        REQUIRE(arg(1) < 32);
        return static_cast<u32>(static_cast<s32>(arg(0)) >> arg(1));
    case IR::Opcode::ShiftRightLogical32:
        REQUIRE(arg(1) < 32);
        return arg(0) >> arg(1);
    case IR::Opcode::ShiftLeftLogical64:
        REQUIRE(arg(1) < 64);
        return wide(0) << arg(1);
    case IR::Opcode::ShiftRightLogical64:
        REQUIRE(arg(1) < 64);
        return wide(0) >> arg(1);
    case IR::Opcode::CompositeConstructU32x2:
        return wide(0) | (wide(1) << 32);
    case IR::Opcode::PackUint2x32:
    case IR::Opcode::UnpackUint2x32:
        return wide(0);
    case IR::Opcode::CompositeExtractU32x2:
        return static_cast<u32>(wide(0) >> (arg(1) * 32));
    case IR::Opcode::ULessThan:
        return arg(0) < arg(1);
    case IR::Opcode::SelectU32: {
        const IR::Value condition = inst.Arg(0);
        const bool taken = condition.IsImmediate() ? condition.U1() : arg(0) != 0;
        return arg(taken ? 1 : 2);
    }
    default:
        throw std::logic_error(std::string{IR::NameOf(inst.GetOpcode())});
    }
}

u32 Shift(const Instruction& shift, u32 source, u32 amount) {
    // MOV Rs, c[0x0][0x10] and ULDC.64 URn, c[0x0][0x140]
    const u32 low = shift.Bits(24, 8), high = shift.Bits(64, 8);
    Instruction load_source{LoadCondition};
    load_source.words[0] = 0x00007a02 | ((low == 255 ? high : low) << 16);
    Instruction load_pointer{LoadPointer};
    load_pointer.words[0] = 0x00007ab9 | (shift.Bits(32, 6) << 16);
    Instruction store{StoreResult};
    store.words[1] = 0x00001000 | shift.Bits(16, 8);
    // STS [RZ+0x10], Rd
    store.words[0] = 0xff007388;
    const auto lowered =
        LowerToMaxwell(std::array{load_source, load_pointer, shift, store, Exit});
    INFO(std::string{lowered.error});
    REQUIRE(static_cast<bool>(lowered));
    Shader::ObjectPool<IR::Inst> inst_pool{8192};
    Shader::ObjectPool<IR::Block> block_pool{32};
    const IR::Program program =
        Translate(lowered.instructions, {.min_ssbo_alignment = 16, .support_int64 = true},
                  inst_pool, block_pool);
    REQUIRE(Count(program, IR::Opcode::LoadStorage32) == 1);
    REQUIRE(Count(program, IR::Opcode::WriteSharedU32) == 1);
    for (const IR::Block* const block : program.blocks) {
        for (const IR::Inst& inst : block->Instructions()) {
            if (inst.GetOpcode() == IR::Opcode::WriteSharedU32) {
                return static_cast<u32>(Evaluate(inst.Arg(1), source, amount));
            }
        }
    }
    return 0;
}

// Loads the word at byte R8 of the constant buffer whose descriptor is entry R2 of the table at
// c[bank][offset]
std::array<Instruction, 11> TableRead(u32 bank, u32 offset) {
    return {{
        LoadCondition,
        {{0x00087a02, 0x00000500, 0x00000f00, 0}}, // MOV R8, c[0x0][0x14]
        {{0x02027819, 0x00000003, 0x000006ff, 0}}, // SHF.L.U32 R2, R2, 3, RZ
        {{0x02047b82, (bank << 22) | (offset << 6), 0x00000a00,
          0}},                                     // LDC.64 R4, c[bank][R2+offset]
        {{0x04067819, 0x00000004, 0x000006ff, 0}}, // SHF.L.U32 R6, R4, 4, RZ
        {{0x04077819, 0x00000004, 0x00010605, 0}}, // SHF.L.U64.HI R7, R4, 4, R5
        {{0x07077812, 0x0001ffff, 0x078ec0ff, 0}}, // LOP3.LUT R7, R7, 0x1ffff, RZ, 0xc0
        {{0x08067210, 0x00000006, 0x07f9e0ff, 0}}, // IADD3 R6, P4, R8, R6, RZ
        {{0x07077210, 0x000000ff, 0x027fe4ff, 0}}, // IADD3.X R7, R7, RZ, RZ, P4, !PT
        {{0x06047381, 0x00000000, 0x001e8900, 0}}, // LDG.E R4, [R6.64]
        StoreResult,
    }};
}

} // Anonymous namespace

TEST_CASE("Ampere guarded bindless constant buffer reads bind their buffer",
          "[video_core][ampere]") {
    // PT, P0 and !P0
    for (const u32 guard : {7U, 0U, 8U}) {
        for (const Read& read : Reads(guard)) {
            INFO(read.name << ", guard " << guard);
            const auto lowered = LowerToMaxwell(
                std::array{LoadCondition, SetP0, LoadPointer, read.instruction, StoreResult, Exit});
            INFO(std::string{lowered.error});
            REQUIRE(static_cast<bool>(lowered));

            // The read itself keeps the guard.
            const auto load = std::ranges::find_if(lowered.instructions,
                                                   [](u64 word) { return (word >> 52) == 0xeed; });
            REQUIRE(load != lowered.instructions.end());
            CHECK(((*load >> 16) & 0xf) == guard);

            Shader::ObjectPool<IR::Inst> inst_pool{8192};
            Shader::ObjectPool<IR::Block> block_pool{32};
            const IR::Program program =
                Translate(lowered.instructions, {.min_ssbo_alignment = 16, .support_int64 = true},
                          inst_pool, block_pool);

            CHECK(Count(program, IR::Opcode::LoadGlobal32) == 0);
            CHECK(Count(program, IR::Opcode::LoadStorage32) == 1);
            const auto& buffers = program.info.storage_buffers_descriptors;
            REQUIRE(buffers.size() == 1);
            CHECK(buffers[0].cbuf_index == 0);
            CHECK(buffers[0].cbuf_offset == PointerOffset);
            CHECK(buffers[0].is_bindless_cbuf);
        }
    }
}

TEST_CASE("Ampere SHF takes its amount from a bindless constant buffer", "[video_core][ampere]") {
    // SHF.R.W.S32.HI Rd, RZ, cx[URn][0x12c], Rs, as nvdisasm (SM86) prints them, from the fragment
    // programs that draw Mario in Super Mario Galaxy 2 (Switch 2).
    constexpr std::array<Instruction, 5> logged{{
        {{0xff097a19, 0x00004b06, 0x08011c05, 0x000fe400}},
        {{0xff0b7a19, 0x00004b06, 0x08011c0b, 0x000fc800}},
        {{0xff0a7a19, 0x00004b06, 0x08011c04, 0x000fe200}},
        {{0xff047a19, 0x00004b04, 0x08011c04, 0x000fe400}},
        {{0xff037a19, 0x00004b04, 0x08011c00, 0x001fe200}},
    }};
    constexpr std::array<u32, 5> sources{0U, 1U, 0x7FFFFFFFU, 0x80000000U, 0xFFFFFE00U};
    constexpr std::array<u32, 8> amounts{0U, 1U, 2U, 31U, 32U, 33U, 63U, 0xFFFFFFFFU};
    const auto arithmetic = [](u32 value, u32 amount) {
        return static_cast<u32>(static_cast<s32>(value) >> amount);
    };
    for (const Instruction& wrapped : logged) {
        INFO("word 0 " << std::hex << wrapped.words[0]);
        Instruction clamped{wrapped};
        clamped.words[2] &= ~0x800U;
        // SHF.R.W.U32.HI
        Instruction logical{wrapped};
        logical.words[2] |= 0x200U;
        for (const u32 source : sources) {
            for (const u32 amount : amounts) {
                INFO("source " << source << " amount " << amount);
                CHECK(Shift(wrapped, source, amount) == arithmetic(source, amount & 31));
                CHECK(Shift(clamped, source, amount) ==
                      arithmetic(source, (std::min)(amount, 31U)));
                CHECK(Shift(logical, source, amount) == source >> (amount & 31));
            }
        }
    }

    // SHF.R.U32 R9, R5, cx[UR6][0x12c], RZ, with and without .W
    constexpr Instruction low{{0x05097a19, 0x00004b06, 0x080016ff, 0}};
    Instruction low_wrapped{low};
    low_wrapped.words[2] |= 0x800U;
    // SHF.L.U32 R9, R5, cx[UR6][0x12c], RZ
    Instruction left{low};
    left.words[2] &= ~0x1000U;
    for (const u32 amount : amounts) {
        INFO("amount " << amount);
        CHECK(Shift(low, 0x80000001U, amount) == (amount < 32 ? 0x80000001U >> amount : 0U));
        CHECK(Shift(low_wrapped, 0x80000001U, amount) == 0x80000001U >> (amount & 31));
        CHECK(Shift(left, 0x80000001U, amount) == (amount < 32 ? 0x80000001U << amount : 0U));
    }

    const auto refused = [](Instruction instruction, u32 word, u32 bits) {
        instruction.words[word] ^= bits;
        return !LowerToMaxwell(std::array{LoadPointer, instruction, Exit});
    };
    CHECK_FALSE(refused(logged[0], 0, 0));
    CHECK(refused(logged[0], 0, 0x0a000000)); // a low word that is not RZ
    CHECK(refused(logged[0], 1, 0x00000001)); // an odd descriptor register
    CHECK(refused(logged[0], 1, 0x00400000)); // a bank next to the descriptor
    CHECK(refused(logged[0], 1, 0x80000000));
    CHECK(refused(logged[0], 2, 0x00000400)); // .S64
    CHECK(refused(logged[0], 2, 0x00000600)); // .U64
    CHECK(refused(logged[0], 2, 0x00001000)); // a left shift
    CHECK(refused(logged[0], 2, 0x00010000)); // the low word of a signed shift
    CHECK(refused(logged[0], 2, 0x04000000));
}

TEST_CASE("Ampere bindless constant buffer tables bind the slots an index can reach",
          "[video_core][ampere]") {
    struct Case {
        const char* name;
        u32 bank;
        u32 offset;
        Shader::HostTranslateInfo host_info;
        u32 first; ///< byte offset of slot 0 in the lowered bank
        size_t count;
    };
    const std::array<Case, 4> cases{{
        {"constant buffer",
         3,
         PointerOffset,
         {.min_ssbo_alignment = 16, .support_int64 = true},
         PointerOffset,
         16},
        // Bank 29 is root table 5, 256 bytes of bank 17: 12 slots are left past 0xa0.
        {"root table", 29, 0xa0, {.min_ssbo_alignment = 16, .support_int64 = true}, 0x5a0, 12},
        {"few bindings",
         3,
         PointerOffset,
         {.min_ssbo_alignment = 16,
          .max_per_stage_descriptor_storage_buffers = 8,
          .support_int64 = true},
         PointerOffset,
         8},
        // The backend cannot route the load without 64-bit integers.
        {"no 64-bit integers", 3, PointerOffset, {.min_ssbo_alignment = 16}, 0, 0},
    }};
    for (const Case& test : cases) {
        INFO(test.name);
        const auto read = TableRead(test.bank, test.offset);
        std::vector<Instruction> code(read.begin(), read.end());
        code.push_back(Exit);
        const auto lowered = LowerToMaxwell(code);
        INFO(std::string{lowered.error});
        REQUIRE(static_cast<bool>(lowered));

        Shader::ObjectPool<IR::Inst> inst_pool{8192};
        Shader::ObjectPool<IR::Block> block_pool{32};
        const IR::Program program =
            Translate(lowered.instructions, test.host_info, inst_pool, block_pool);

        // The load stays global: the backend picks the buffer that holds the address.
        CHECK(Count(program, IR::Opcode::LoadGlobal32) == 1);
        CHECK(program.info.native_global_bounds == (test.count != 0));
        const auto& buffers = program.info.storage_buffers_descriptors;
        REQUIRE(buffers.size() == test.count);
        for (size_t slot = 0; slot < buffers.size(); ++slot) {
            CHECK(buffers[slot].cbuf_index == (test.bank == 29 ? 17U : test.bank));
            CHECK(buffers[slot].cbuf_offset == test.first + slot * 8);
            CHECK(buffers[slot].is_bindless_cbuf);
            CHECK_FALSE(buffers[slot].is_written);
        }
    }
}

TEST_CASE("Ampere bindless constant buffer tables leave bindings to the NVN storage buffers",
          "[video_core][ampere]") {
    // A dynamic read of bank 0 binds the 16 NVN storage buffers as well.
    auto read = TableRead(3, PointerOffset);
    read[1] = Instruction{{0x02087b82, 0x00000500, 0x00000800, 0}}; // LDC R8, c[0x0][R2+0x14]
    std::vector<Instruction> code(read.begin(), read.end());
    code.push_back(Exit);
    const auto lowered = LowerToMaxwell(code);
    INFO(std::string{lowered.error});
    REQUIRE(static_cast<bool>(lowered));
    for (const u32 limit : {16U, 24U, 64U}) {
        INFO("limit " << limit);
        Shader::ObjectPool<IR::Inst> inst_pool{8192};
        Shader::ObjectPool<IR::Block> block_pool{32};
        const IR::Program program = Translate(lowered.instructions,
                                              {.min_ssbo_alignment = 16,
                                               .max_per_stage_descriptor_storage_buffers = limit,
                                               .support_int64 = true},
                                              inst_pool, block_pool);
        const auto& buffers = program.info.storage_buffers_descriptors;
        const auto tables = std::ranges::count_if(
            buffers, [](const auto& buffer) { return buffer.is_bindless_cbuf; });
        CHECK(tables == std::min(limit - 16, 16U));
        CHECK(buffers.size() - tables == 16);
    }
}
