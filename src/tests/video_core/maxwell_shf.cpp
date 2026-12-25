// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Maxwell SHF (funnel shift) by an immediate and by a register, evaluated on the translated IR and
// compared with the instruction's meaning: the 64-bit value hi:lo is shifted by n, SHF.R keeps the
// low word and SHF.L the high word. With .W, n is the amount masked to the mode's width (31 for
// .U32, 63 for .U64 and .S64); without it, n is the amount clamped to the width (32 or 64). A
// 64-bit shift by 64 leaves zero, or copies of the sign bit for SHF.R.S64. The immediate amount is
// the six bits at 20-25; bits 37-38 hold the mode. With .HI (bit 48), SHF.R keeps the high word of
// the shifted value, the logical shift for .U32 and .U64 (Mesa NAK's SM<70 fold, which its
// hardware tests exercise).

#include <algorithm>
#include <array>
#include <cstddef>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"
#include "shader_recompiler/ir_opt/passes.h"

namespace {
namespace IR = Shader::IR;
using IR::Opcode;

class ShfEnvironment final : public Shader::Environment {
public:
    u64 ReadInstruction(u32) override {
        throw std::logic_error("Unexpected instruction read");
    }
    u32 ReadCbufValue(u32, u32) override {
        throw std::logic_error("Unexpected cbuf read");
    }
    Shader::TextureType ReadTextureType(u32) override {
        return Shader::TextureType::Color2D;
    }
    Shader::TexturePixelFormat ReadTexturePixelFormat(u32) override {
        return Shader::TexturePixelFormat::A8B8G8R8_UNORM;
    }
    bool IsTexturePixelFormatInteger(u32) override {
        return false;
    }
    u32 ReadViewportTransformState() override {
        return 1;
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
};

enum class Mode : u64 { U32 = 0, U64 = 2, S64 = 3 };

constexpr u32 DEST{0};
constexpr u32 LOW{2};
constexpr u32 HIGH{3};
constexpr u32 AMOUNT{5};

/// An SHF word: Rd = R0, Ra (low) = R2, Rc (high) = R3, and the amount in bits 20-25 (immediate)
/// or R5 (register).
u64 Word(bool right, bool immediate, Mode mode, bool wrap, u32 amount, bool high = false) {
    const u64 base{immediate ? (right ? 0x38f8000000000000ULL : 0x36f8000000000000ULL)
                             : (right ? 0x5cf8000000000000ULL : 0x5bf8000000000000ULL)};
    return base | u64{DEST} | u64{LOW} << 8 | u64{immediate ? amount & 63 : AMOUNT} << 20 |
           static_cast<u64>(mode) << 37 | u64{HIGH} << 39 | u64{high} << 48 | u64{wrap} << 50;
}

/// What SHF leaves in Rd; with .HI, SHF.R keeps the high word of the shifted value instead
u32 Reference(bool right, Mode mode, bool wrap, u32 amount, u32 low, u32 high,
              bool high_word = false) {
    const u32 width{mode == Mode::U32 ? 32U : 64U};
    const u32 n{wrap ? amount & (width - 1) : std::min(amount, width)};
    const u64 value{u64{high} << 32 | low};
    if (!right) {
        return static_cast<u32>((n >= 64 ? 0 : value << n) >> 32);
    }
    const u64 shifted{mode == Mode::S64
                          ? static_cast<u64>(static_cast<s64>(value) >> std::min(n, 63U))
                          : (n >= 64 ? 0 : value >> n)};
    return static_cast<u32>(high_word ? shifted >> 32 : shifted);
}

struct ShfProgram {
    Shader::ObjectPool<IR::Inst> pool{64};
    IR::Block block{pool};
    ShfEnvironment env;
    Shader::Maxwell::TranslatorVisitor visitor{env, block};
    std::array<u32, IR::NUM_REGS> registers{};
    std::unordered_map<const IR::Inst*, u64> values;

    ShfProgram(bool right, bool immediate, u64 word) {
        if (immediate) {
            right ? visitor.SHF_r_imm(word) : visitor.SHF_l_imm(word);
        } else {
            right ? visitor.SHF_r_reg(word) : visitor.SHF_l_reg(word);
        }
    }

    void Lower() {
        IR::Program program;
        program.blocks = {&block};
        program.post_order_blocks = {&block};
        Shader::Optimization::LowerInt64ToInt32(program);
        REQUIRE(std::ranges::none_of(block.Instructions(), [](const IR::Inst& inst) {
            return inst.Type() == IR::Type::U64;
        }));
    }

    u64 Value(const IR::Value& value) const {
        if (!value.IsImmediate()) {
            return values.at(value.Inst());
        }
        switch (value.Type()) {
        case IR::Type::U1:
            return value.U1();
        case IR::Type::U32:
            return value.U32();
        case IR::Type::U64:
            return value.U64();
        default:
            throw std::logic_error("Unsupported immediate");
        }
    }

    /// The SPIR-V meaning of each operation; a shift by the width or more is undefined there, so
    /// a 64-bit one throws, and a 32-bit one (from the 64-bit lowering, which may select around it)
    /// gives a value that would show if it reached the result.
    u64 Evaluate(const IR::Inst& inst) const {
        const auto a = [&](std::size_t index) { return Value(inst.Arg(index)); };
        const auto shift64 = [&] {
            if (a(1) >= 64) {
                throw std::domain_error("64-bit shift by 64 or more");
            }
            return a(1);
        };
        constexpr u32 Undefined{0x5badf00dU};
        switch (inst.GetOpcode()) {
        case Opcode::Identity:
        case Opcode::PackUint2x32:
        case Opcode::UnpackUint2x32:
            return a(0);
        case Opcode::GetRegister:
            return registers.at(static_cast<std::size_t>(inst.Arg(0).Reg()));
        case Opcode::CompositeConstructU32x2:
            return static_cast<u32>(a(0)) | a(1) << 32;
        case Opcode::CompositeExtractU32x2:
            return static_cast<u32>(a(0) >> (a(1) * 32));
        case Opcode::SelectU1:
        case Opcode::SelectU32:
            return a(0) != 0 ? a(1) : a(2);
        case Opcode::IAdd32:
            return static_cast<u32>(a(0) + a(1));
        case Opcode::ISub32:
            return static_cast<u32>(a(0) - a(1));
        case Opcode::UMin32:
            return std::min(static_cast<u32>(a(0)), static_cast<u32>(a(1)));
        case Opcode::BitwiseAnd32:
            return a(0) & a(1);
        case Opcode::BitwiseOr32:
            return a(0) | a(1);
        case Opcode::ShiftLeftLogical32:
            return a(1) >= 32 ? Undefined : static_cast<u32>(a(0) << a(1));
        case Opcode::ShiftRightLogical32:
            return a(1) >= 32 ? Undefined : static_cast<u32>(a(0)) >> a(1);
        case Opcode::ShiftRightArithmetic32:
            return a(1) >= 32 ? Undefined
                              : static_cast<u32>(static_cast<s32>(static_cast<u32>(a(0))) >> a(1));
        case Opcode::ShiftLeftLogical64:
            return a(0) << shift64();
        case Opcode::ShiftRightLogical64:
            return a(0) >> shift64();
        case Opcode::ShiftRightArithmetic64:
            return static_cast<u64>(static_cast<s64>(a(0)) >> shift64());
        case Opcode::IEqual:
            return static_cast<u32>(a(0)) == static_cast<u32>(a(1));
        case Opcode::INotEqual:
            return static_cast<u32>(a(0)) != static_cast<u32>(a(1));
        case Opcode::ULessThan:
            return static_cast<u32>(a(0)) < static_cast<u32>(a(1));
        case Opcode::UGreaterThanEqual:
            return static_cast<u32>(a(0)) >= static_cast<u32>(a(1));
        case Opcode::SLessThan:
            return static_cast<s32>(a(0)) < static_cast<s32>(a(1));
        case Opcode::UGreaterThan:
            return static_cast<u32>(a(0)) > static_cast<u32>(a(1));
        case Opcode::SGreaterThan:
            return static_cast<s32>(a(0)) > static_cast<s32>(a(1));
        case Opcode::SGreaterThanEqual:
            return static_cast<s32>(a(0)) >= static_cast<s32>(a(1));
        case Opcode::BitwiseNot32:
            return static_cast<u32>(~a(0));
        case Opcode::BitFieldUExtract: {
            const u64 offset{a(1)};
            const u64 count{a(2)};
            if (offset + count > 32) {
                return Undefined;
            }
            return count == 0 ? 0 : (static_cast<u32>(a(0)) >> offset) & ((u64{1} << count) - 1);
        }
        case Opcode::BitFieldInsert: {
            const u64 offset{a(2)};
            const u64 count{a(3)};
            if (offset + count > 32) {
                return Undefined;
            }
            const u64 mask{((u64{1} << count) - 1) << offset};
            return static_cast<u32>((a(0) & ~mask) | ((a(1) << offset) & mask));
        }
        case Opcode::LogicalAnd:
            return a(0) != 0 && a(1) != 0;
        case Opcode::LogicalOr:
            return a(0) != 0 || a(1) != 0;
        case Opcode::LogicalNot:
            return a(0) == 0;
        default:
            throw std::logic_error(std::string{IR::NameOf(inst.GetOpcode())});
        }
    }

    u32 Run(u32 low, u32 high, u32 amount) {
        registers.fill(0xdeadbeefU);
        registers[LOW] = low;
        registers[HIGH] = high;
        registers[AMOUNT] = amount;
        values.clear();
        for (const IR::Inst& inst : block.Instructions()) {
            if (inst.GetOpcode() == Opcode::SetRegister) {
                registers.at(static_cast<std::size_t>(inst.Arg(0).Reg())) =
                    static_cast<u32>(Value(inst.Arg(1)));
            } else {
                values.emplace(&inst, Evaluate(inst));
            }
        }
        return registers[DEST];
    }
};

constexpr std::array<std::pair<u32, u32>, 4> Inputs{{
    {0x89abcdefU, 0x01234567U},
    {0x00000001U, 0x80000000U},
    {0xffffffffU, 0xfedcba98U},
    {0x80000001U, 0x7ffffffeU},
}};

void Check(bool immediate, std::initializer_list<u32> amounts, bool high_word = false) {
    // .HI is only defined for SHF.R
    const std::vector<bool> sides{high_word ? std::vector<bool>{true}
                                            : std::vector<bool>{false, true}};
    for (const bool lowered : {false, true}) {
        for (const bool right : sides) {
            for (const Mode mode : {Mode::U32, Mode::U64, Mode::S64}) {
                for (const bool wrap : {false, true}) {
                    for (const u32 amount : amounts) {
                        ShfProgram program{right, immediate,
                                           Word(right, immediate, mode, wrap, amount, high_word)};
                        if (lowered) {
                            program.Lower();
                        }
                        for (const auto& [low, high] : Inputs) {
                            CAPTURE(lowered, right, static_cast<u64>(mode), wrap, amount, low, high,
                                    high_word);
                            CHECK(program.Run(low, high, amount) ==
                                  Reference(right, mode, wrap, amount, low, high, high_word));
                        }
                    }
                }
            }
        }
    }
}
} // Anonymous namespace

TEST_CASE("Maxwell SHF by an immediate shifts by the six bits at 20-25 in every mode",
          "[shader][maxwell][shf]") {
    Check(true, {0, 1, 31, 32, 33, 63});
}

TEST_CASE("Maxwell SHF by a register clamps 64-bit shifts at 64", "[shader][maxwell][shf]") {
    Check(false, {0, 1, 31, 32, 33, 63, 64, 65, 127, 0x80000000U});
}

TEST_CASE("Maxwell SHF.R.HI keeps the high word of the shifted value", "[shader][maxwell][shf]") {
    Check(true, {0, 1, 31, 32, 33, 63}, true);
    Check(false, {0, 1, 31, 32, 33, 63, 64, 65, 127, 0x80000000U}, true);
}

TEST_CASE("Maxwell SHF.L.HI and SHF .X are refused", "[shader][maxwell][shf]") {
    for (const bool immediate : {false, true}) {
        CAPTURE(immediate);
        CHECK_THROWS_AS(
            ShfProgram(false, immediate, Word(false, immediate, Mode::U64, false, 1, true)),
            Shader::NotImplementedException);
        CHECK_THROWS_AS(
            ShfProgram(true, immediate, Word(true, immediate, Mode::U64, false, 1) | u64{1} << 49),
            Shader::NotImplementedException);
    }
}
