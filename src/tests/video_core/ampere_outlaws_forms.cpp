// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Instruction forms Star Wars Outlaws' compute and shadow shaders use, written by hand
// from the encodings, lowered, translated and emitted as SPIR-V.

#include <array>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <spirv/unified1/spirv.hpp>

#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/object_pool.h"
#include "shader_recompiler/profile.h"

namespace {
namespace IR = Shader::IR;
using Shader::Ampere::Instruction;
using Shader::Ampere::LowerToMaxwell;

constexpr u64 Sched = 0x001F8000FC0007E0ULL;
constexpr Instruction Exit{{0x0000794d, 0, 0x03800000, 0}};

constexpr u64 Mov32i(u32 reg, u32 value) {
    return (0x010ULL << 52) | (u64{value} << 20) | (0xFULL << 12) | (0x7ULL << 16) | reg;
}

// STS.B32 [RZ], R<data>
constexpr u64 StsB32(u32 data) {
    return 0xEF58000000000000ULL | (u64{4} << 48) | (7ULL << 16) | (u64{255} << 8) | data;
}

float HalfToFloat(u32 half) {
    const u32 exponent = (half >> 10) & 31, mantissa = half & 0x3FF;
    const float magnitude =
        exponent == 31  ? (mantissa ? std::nanf("") : HUGE_VALF)
        : exponent == 0 ? std::ldexp(static_cast<float>(mantissa), -24)
                        : std::ldexp(static_cast<float>(mantissa | 0x400), static_cast<int>(exponent) - 25);
    return half & 0x8000 ? -magnitude : magnitude;
}

class HandWrittenEnvironment final : public Shader::Environment {
public:
    HandWrittenEnvironment(const std::vector<u64>& instructions, Shader::TextureType type_)
        : type{type_} {
        stage = Shader::Stage::Compute;
        start_address = 0;
        u32 address = 0;
        std::size_t next = 0;
        while (next < instructions.size()) {
            code.push_back(address % 32 == 0 ? Sched : instructions[next++]);
            address += sizeof(u64);
        }
    }

    u64 ReadInstruction(u32 address) override {
        const std::size_t index = address / sizeof(u64);
        return index < code.size() ? code[index] : 0;
    }
    u32 ReadCbufValue(u32, u32) override {
        return 0;
    }
    Shader::TextureType ReadTextureType(u32) override {
        return type;
    }
    Shader::TexturePixelFormat ReadTexturePixelFormat(u32) override {
        return Shader::TexturePixelFormat::R32_UINT;
    }
    bool IsTexturePixelFormatInteger(u32) override {
        return true;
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
        return 64;
    }
    std::array<u32, 3> WorkgroupSize() const override {
        return {8, 8, 1};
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
    Shader::TextureType type;
};

struct Translation {
    explicit Translation(std::vector<u64> code, std::string_view name,
                         Shader::TextureType type = Shader::TextureType::Color2D)
        : env{code, type}, cfg{env, flow_pool, 0},
          program{Shader::Maxwell::TranslateProgram(inst_pool, block_pool, env, cfg,
                                                    Shader::HostTranslateInfo{})} {
        Shader::Profile profile{};
        profile.supported_spirv = 0x00010300;
        Shader::Backend::Bindings bindings;
        words = Shader::Backend::SPIRV::EmitSPIRV(profile, {}, program, bindings);
        REQUIRE(words.size() > 5);
        // EDEN_OUTLAWS_FORMS_TEST_OUTPUT=<dir>: write the modules for spirv-val.
        if (const char* const directory{std::getenv("EDEN_OUTLAWS_FORMS_TEST_OUTPUT")}) {
            std::filesystem::create_directories(directory);
            std::ofstream file{std::filesystem::path{directory} / (std::string{name} + ".spv"),
                               std::ios::binary};
            file.write(reinterpret_cast<const char*>(words.data()),
                       static_cast<std::streamsize>(words.size() * sizeof(u32)));
        }
    }

    const IR::Inst& Only(IR::Opcode opcode) const {
        const IR::Inst* found{};
        for (const IR::Block* const block : program.blocks) {
            for (const IR::Inst& inst : block->Instructions()) {
                if (inst.GetOpcode() == opcode) {
                    REQUIRE(found == nullptr);
                    found = &inst;
                }
            }
        }
        REQUIRE(found != nullptr);
        return *found;
    }

    int Count(spv::Op op) const {
        int count = 0;
        for (std::size_t at = 5; at < words.size() && (words[at] >> 16) != 0;
             at += words[at] >> 16) {
            count += (words[at] & 0xFFFF) == static_cast<u32>(op);
        }
        return count;
    }

    Shader::ObjectPool<IR::Inst> inst_pool{8192};
    Shader::ObjectPool<IR::Block> block_pool{32};
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_pool{32};
    HandWrittenEnvironment env;
    Shader::Maxwell::Flow::CFG cfg;
    IR::Program program;
    std::vector<u32> words;
};

std::vector<u64> Lower(const Instruction& instruction) {
    const auto lowered = LowerToMaxwell(std::array{instruction, Exit});
    INFO(lowered.error);
    REQUIRE(static_cast<bool>(lowered));
    return lowered.instructions;
}

bool Lowers(const Instruction& instruction) {
    return static_cast<bool>(LowerToMaxwell(std::array{instruction, Exit}));
}

// The value an instruction leaves in `result`, with registers set and every constant buffer word
// reading `cbuf`.
u32 Run(const Instruction& instruction, std::initializer_list<std::pair<u32, u32>> registers,
        u32 result, u32 cbuf, std::string_view name) {
    std::vector<u64> code = Lower(instruction);
    for (const auto& [reg, value] : registers) {
        code.insert(code.begin(), Mov32i(reg, value));
    }
    code.insert(code.end() - 1, StsB32(result));
    const Translation translation{std::move(code), name};

    const auto evaluate = [cbuf](const auto& self, const IR::Value& value) -> u32 {
        if (value.IsImmediate()) {
            switch (value.Type()) {
            case IR::Type::U1:
                return value.U1();
            case IR::Type::F32:
                return std::bit_cast<u32>(value.F32());
            default:
                return value.U32();
            }
        }
        const IR::Inst& inst = *value.InstRecursive();
        const auto arg = [&](std::size_t index) { return self(self, inst.Arg(index)); };
        const auto real = [&](std::size_t index) { return std::bit_cast<float>(arg(index)); };
        const auto bits = [](float number) { return std::bit_cast<u32>(number); };
        switch (inst.GetOpcode()) {
        case IR::Opcode::GetCbufU32:
            return cbuf;
        case IR::Opcode::GetCbufF32:
            return cbuf;
        case IR::Opcode::IAdd32:
            return arg(0) + arg(1);
        case IR::Opcode::ISub32:
            return arg(0) - arg(1);
        case IR::Opcode::INeg32:
            return 0U - arg(0);
        case IR::Opcode::IMul32:
            return arg(0) * arg(1);
        case IR::Opcode::BitwiseAnd32:
            return arg(0) & arg(1);
        case IR::Opcode::BitwiseOr32:
            return arg(0) | arg(1);
        case IR::Opcode::UMin32:
            return (std::min)(arg(0), arg(1));
        case IR::Opcode::BitFieldUExtract:
            return (arg(0) >> arg(1)) & ((1U << arg(2)) - 1);
        case IR::Opcode::ShiftLeftLogical32:
            REQUIRE(arg(1) < 32);
            return arg(0) << arg(1);
        case IR::Opcode::ShiftRightArithmetic32:
            REQUIRE(arg(1) < 32);
            return static_cast<u32>(static_cast<s32>(arg(0)) >> arg(1));
        case IR::Opcode::SelectU32:
        case IR::Opcode::SelectF32:
            return arg(0) ? arg(1) : arg(2);
        case IR::Opcode::BitCastU32F32:
        case IR::Opcode::BitCastF32U32:
            return arg(0);
        case IR::Opcode::CompositeExtractF32x2: {
            const IR::Inst& pair = *inst.Arg(0).InstRecursive();
            REQUIRE(pair.GetOpcode() == IR::Opcode::UnpackHalf2x16);
            return bits(HalfToFloat(self(self, pair.Arg(0)) >> (arg(1) * 16)));
        }
        case IR::Opcode::FPRoundEven32:
            return bits(std::nearbyint(real(0)));
        case IR::Opcode::FPFloor32:
            return bits(std::floor(real(0)));
        case IR::Opcode::FPMin32:
            return bits(std::fmin(real(0), real(1)));
        case IR::Opcode::FPMax32:
            return bits(std::fmax(real(0), real(1)));
        case IR::Opcode::FPClamp32:
            return bits(std::fmin(std::fmax(real(0), real(1)), real(2)));
        case IR::Opcode::FPIsNan32:
            return std::isnan(real(0));
        case IR::Opcode::FPOrdEqual32:
            return real(0) == real(1);
        case IR::Opcode::FPOrdLessThan32:
            return real(0) < real(1);
        case IR::Opcode::FPOrdGreaterThanEqual32:
            return real(0) >= real(1);
        case IR::Opcode::LogicalAnd:
            return arg(0) && arg(1);
        case IR::Opcode::LogicalOr:
            return arg(0) || arg(1);
        case IR::Opcode::LogicalNot:
            return !arg(0);
        case IR::Opcode::ConvertU32F32:
            return static_cast<u32>(real(0));
        default:
            throw std::logic_error(std::string{IR::NameOf(inst.GetOpcode())});
        }
    };
    return evaluate(evaluate, translation.Only(IR::Opcode::WriteSharedU32).Arg(1));
}
} // Anonymous namespace

TEST_CASE("Ampere IMAD with a constant buffer multiplier negates its addend",
          "[shader][ampere][outlaws]") {
    // IMAD R3 = R2 * c[0][0x20] - R7
    constexpr Instruction negated{{0x02037a24, 0x00000800, 0x078e0a07, 0}};
    CHECK(Run(negated, {{2, 0x12345}, {7, 0x1000}}, 3, 0x10003, "imad_negated") ==
          0x12345U * 0x10003U - 0x1000U);
    Instruction positive{negated};
    positive.words[2] &= ~0x800U;
    CHECK(Run(positive, {{2, 0x12345}, {7, 0x1000}}, 3, 0x10003, "imad") ==
          0x12345U * 0x10003U + 0x1000U);
    // The addend is read before the destination is written.
    Instruction accumulated{negated};
    accumulated.words[0] = 0x02077a24;
    CHECK(Run(accumulated, {{2, 9}, {7, 5}}, 7, 11, "imad_accumulated") == 9U * 11U - 5U);
    Instruction absolute{negated};
    absolute.words[1] |= 1U << 30;
    CHECK_FALSE(Lowers(absolute));
}

TEST_CASE("Ampere SHF.R.S32.HI takes its count from a constant buffer",
          "[shader][ampere][outlaws]") {
    // SHF.R.S32.HI.W R3, RZ, c[0][0x20], R2
    constexpr Instruction wrapped{{0xff037a19, 0x00000800, 0x00011c02, 0}};
    CHECK(Run(wrapped, {{2, 0x80000000}}, 3, 4, "shf_wrapped") == 0xF8000000U);
    CHECK(Run(wrapped, {{2, 0x80000000}}, 3, 36, "shf_wrapped_over") == 0xF8000000U);
    CHECK(Run(wrapped, {{2, 0x7FFFFFFF}}, 3, 8, "shf_wrapped_positive") == 0x007FFFFFU);
    // Without .W a count past 31 leaves the sign.
    Instruction clamped{wrapped};
    clamped.words[2] &= ~0x800U;
    CHECK(Run(clamped, {{2, 0x80000000}}, 3, 36, "shf_clamped") == 0xFFFFFFFFU);
    CHECK(Run(clamped, {{2, 0x7FFFFFFF}}, 3, 36, "shf_clamped_positive") == 0U);
    Instruction low_word{wrapped};
    low_word.words[0] = 0x04037a19;
    CHECK_FALSE(Lowers(low_word));
}

TEST_CASE("Ampere F2I.U32.F16.FLOOR rounds down and saturates", "[shader][ampere][outlaws]") {
    // F2I.U32.F16.FLOOR.NTZ R3, R2: 2.75 in the high half of R2 and 7.5 in the low half.
    constexpr Instruction low{{0x00037305, 0x00000002, 0x00107000, 0}};
    CHECK(Run(low, {{2, 0x41804780}}, 3, 0, "f2i_floor_low") == 7U);
    Instruction high{low};
    high.words[1] |= 1U << 28;
    CHECK(Run(high, {{2, 0x41804780}}, 3, 0, "f2i_floor_high") == 2U);
    CHECK(Run(low, {{2, 0x0000B800}}, 3, 0, "f2i_floor_negative") == 0U);
    CHECK(Run(low, {{2, 0x00007E00}}, 3, 0, "f2i_floor_nan") == 0U);
    CHECK(Run(low, {{2, 0x00007C00}}, 3, 0, "f2i_floor_infinity") == 0xFFFFFFFFU);
    Instruction extra{low};
    extra.words[0] |= 2U << 24;
    CHECK_FALSE(Lowers(extra));
}

TEST_CASE("Ampere SURED.S32 compares signed values", "[shader][ampere][outlaws]") {
    // SURED.D.1D_BUFFER.MAX.S32.STRONG.GPU.IGN [R5], R6, c[0][0x40]
    constexpr Instruction signed_max{{0x0500759f, 0x20001006, 0x0110e200, 0}};
    const auto atomics = [](const Instruction& instruction, std::string_view name) {
        std::vector<u64> code = Lower(instruction);
        code.insert(code.begin(), {Mov32i(5, 1), Mov32i(6, 0xFFFFFFFE)});
        const Translation translation{std::move(code), name, Shader::TextureType::Buffer};
        std::vector<std::pair<IR::Opcode, u32>> found;
        for (const IR::Block* const block : translation.program.blocks) {
            for (const IR::Inst& inst : block->Instructions()) {
                switch (inst.GetOpcode()) {
                case IR::Opcode::ImageAtomicIAdd32:
                case IR::Opcode::ImageAtomicSMin32:
                case IR::Opcode::ImageAtomicSMax32:
                case IR::Opcode::ImageAtomicUMin32:
                case IR::Opcode::ImageAtomicUMax32:
                    found.emplace_back(inst.GetOpcode(), inst.Arg(2).Resolve().U32());
                    break;
                default:
                    break;
                }
            }
        }
        CHECK(translation.Count(spv::Op::OpAtomicSMax) ==
              (found.at(0).first == IR::Opcode::ImageAtomicSMax32));
        CHECK(translation.Count(spv::Op::OpAtomicSMin) ==
              (found.at(0).first == IR::Opcode::ImageAtomicSMin32));
        return found;
    };
    using Atomics = std::vector<std::pair<IR::Opcode, u32>>;
    const auto with = [&](u32 operation, u32 size) {
        Instruction instruction{signed_max};
        instruction.words[2] = 0x0010e000U | (operation << 23) | (size << 9);
        return instruction;
    };
    CHECK(atomics(signed_max, "sured_smax") ==
          Atomics{{IR::Opcode::ImageAtomicSMax32, 0xFFFFFFFE}});
    CHECK(atomics(with(1, 1), "sured_smin") ==
          Atomics{{IR::Opcode::ImageAtomicSMin32, 0xFFFFFFFE}});
    CHECK(atomics(with(0, 1), "sured_sadd") ==
          Atomics{{IR::Opcode::ImageAtomicIAdd32, 0xFFFFFFFE}});
    CHECK(atomics(with(2, 0), "sured_umax") ==
          Atomics{{IR::Opcode::ImageAtomicUMax32, 0xFFFFFFFE}});
    CHECK(atomics(with(1, 0), "sured_umin") ==
          Atomics{{IR::Opcode::ImageAtomicUMin32, 0xFFFFFFFE}});
    for (u32 operation = 3; operation < 8; ++operation) {
        CHECK_FALSE(Lowers(with(operation, 1)));
    }
    for (u32 size = 2; size < 8; ++size) {
        CHECK_FALSE(Lowers(with(2, size)));
    }
}

TEST_CASE("Ampere uniform handle gathers compare depth in an array with an offset",
          "[shader][ampere][outlaws]") {
    // TLD4.AOFFI.DC.2D_ARRAY R10 (R14), UR4, R20 (layer, x, y), R26 (offset, reference)
    constexpr Instruction gather{{0x140a7f63, 0xa000041a, 0x081e5f0e, 0}};
    std::vector<u64> code{
        Mov32i(20, 3),          Mov32i(21, 0x3E800000), Mov32i(22, 0x3F400000),
        Mov32i(26, 0x3F02),     Mov32i(27, 0x3F000000),
        // MOV R220 (UR4), c[0][0x8]
        0x4C98078000270000ULL | 220,
    };
    const std::vector<u64> lowered = Lower(gather);
    code.insert(code.end(), lowered.begin(), lowered.end());
    code.insert(code.end() - 1, StsB32(15));
    const Translation translation{std::move(code), "tld4_array_offset_depth",
                                  Shader::TextureType::ColorArray2D};
    CHECK(translation.Count(spv::Op::OpImageDrefGather) == 1);

    const IR::Inst& inst = translation.Only(IR::Opcode::ImageGatherDref);
    const auto element = [&](std::size_t arg, std::size_t index) {
        const IR::Inst& vector = *inst.Arg(arg).InstRecursive();
        return vector.Arg(index).Resolve();
    };
    CHECK(element(1, 0).F32() == 0.25f);
    CHECK(element(1, 1).F32() == 0.75f);
    const IR::Inst& layer = *element(1, 2).InstRecursive();
    REQUIRE(layer.GetOpcode() == IR::Opcode::ConvertF32U16);
    CHECK(layer.Arg(0).Resolve().U32() == 3U);
    CHECK(element(2, 0).U32() == 2U);
    CHECK(element(2, 1).U32() == 0xFFFFFFFFU);
    CHECK(inst.Arg(4).Resolve().F32() == 0.5f);

    // Five values cannot be packed, and three registers from R244 pass the register limit.
    Instruction packed{gather};
    packed.words[1] |= 1U << 28;
    CHECK_FALSE(Lowers(packed));
    Instruction past_limit{gather};
    past_limit.words[0] = 0xf40a7f63;
    CHECK_FALSE(Lowers(past_limit));
}
