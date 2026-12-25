// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <map>
#include <optional>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "common/scope_exit.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/codegen_switches.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/profile.h"

namespace {
using namespace Shader;

class SwitchEnvironment final : public Environment {
public:
    explicit SwitchEnvironment(Stage stage_, bool native_ = true) : native{native_} {
        stage = stage_;
    }
    bool IsNativeProgram() const override { return native; }
    bool IsCbufStorageBufferPointer(u32, u32 offset) override { return offset < 0x200; }
    u64 ReadInstruction(u32) override { return 0; }
    u32 ReadCbufValue(u32, u32) override { return 0; }
    TextureType ReadTextureType(u32) override { return {}; }
    TexturePixelFormat ReadTexturePixelFormat(u32) override { return {}; }
    bool IsTexturePixelFormatInteger(u32) override { return false; }
    u32 ReadViewportTransformState() override { return 0; }
    u32 TextureBoundBuffer() const override { return 0; }
    u32 LocalMemorySize() const override { return 0; }
    u32 SharedMemorySize() const override { return 0; }
    std::array<u32, 3> WorkgroupSize() const override { return {1, 1, 1}; }
    bool HasHLEMacroState() const override { return false; }
    std::optional<ReplaceConstant> GetReplaceConstBuffer(u32, u32) override {
        return std::nullopt;
    }
    void Dump(u64, u64) override {}

private:
    bool native;
};

struct Program {
    ObjectPool<IR::Inst> pool;
    IR::Block block{pool};
    IR::Program program;
    IR::IREmitter ir{block};

    explicit Program(Stage stage) {
        program.stage = stage;
        program.workgroup_size = {1, 1, 1};
        program.blocks = {&block};
        program.post_order_blocks = {&block};
        program.syntax_list = {{{.block = &block}, IR::AbstractSyntaxNode::Type::Block},
                               {{}, IR::AbstractSyntaxNode::Type::Return}};
    }
};

using Cbuf = std::map<u32, u32>;

/// Value of a 32-bit word built from constant buffer 0
u32 Evaluate(const IR::Value& value, const Cbuf& cbuf) {
    if (value.IsImmediate()) {
        return value.U32();
    }
    const IR::Inst* const inst{value.InstRecursive()};
    const auto arg{[&](size_t index) { return Evaluate(inst->Arg(index), cbuf); }};
    switch (inst->GetOpcode()) {
    case IR::Opcode::GetCbufU32:
        return cbuf.at(inst->Arg(1).U32());
    case IR::Opcode::CompositeExtractU32x2:
        return cbuf.at(inst->Arg(0).InstRecursive()->Arg(1).U32() + inst->Arg(1).U32() * 4);
    case IR::Opcode::IAdd32:
        return arg(0) + arg(1);
    case IR::Opcode::ISub32:
        return arg(0) - arg(1);
    case IR::Opcode::IMul32:
        return arg(0) * arg(1);
    case IR::Opcode::BitwiseAnd32:
        return arg(0) & arg(1);
    case IR::Opcode::ShiftLeftLogical32:
        return arg(0) << arg(1);
    default:
        FAIL("opcode " << IR::NameOf(inst->GetOpcode()));
        return 0;
    }
}

bool ReadsPointer(const IR::Value& value) {
    if (value.IsImmediate()) {
        return false;
    }
    const IR::Inst* const inst{value.InstRecursive()};
    if (inst->GetOpcode() == IR::Opcode::GetCbufU32) {
        return inst->Arg(1).U32() == 0x110;
    }
    for (size_t index = 0; index < inst->NumArgs(); ++index) {
        if (ReadsPointer(inst->Arg(index))) {
            return true;
        }
    }
    return false;
}

constexpr u32 POINTER = 0x110;
constexpr u32 INDEX = 0x200;

/// The offset operand of storage accesses at pointer + several forms of x, 32-bit words then a byte
std::vector<IR::Value> StorageOffsets(Program& test, u32 alignment, bool pointer_pair) {
    IR::IREmitter& ir{test.ir};
    const auto word{[&](u32 offset) {
        return IR::U32{ir.GetCbuf(ir.Imm32(0), ir.Imm32(offset))};
    }};
    const IR::Value pair{ir.GetCbuf(ir.Imm32(0), ir.Imm32(POINTER), 64, false)};
    const IR::U32 low{pointer_pair ? IR::U32{ir.CompositeExtract(pair, 0)} : word(POINTER)};
    const IR::U32 high{word(POINTER + 4)};
    const IR::U32 index{word(INDEX)};
    const IR::U32 scaled{ir.IMul(index, ir.Imm32(48))};
    const IR::U32 shifted{ir.ShiftLeftLogical(index, ir.Imm32(4))};
    const auto add{[&](const IR::U32& a, const IR::U32& b) { return IR::U32{ir.IAdd(a, b)}; }};
    const std::array lows{
        low,
        add(low, ir.Imm32(0x24)),
        add(low, scaled),
        add(scaled, low),
        add(add(low, scaled), ir.Imm32(0x10)),
        add(add(shifted, ir.Imm32(8)), add(low, scaled)),
        add(low, index),
        add(add(low, index), low),
    };
    std::vector<const IR::Inst*> accesses;
    const auto load{[&](const IR::U32& address, u32 constant, bool byte) {
        IR::U64 full{ir.PackUint2x32(ir.CompositeConstruct(address, high))};
        if (constant != 0) {
            full = IR::U64{ir.IAdd(full, ir.Imm64(u64{constant}))};
        }
        const IR::U32 value{byte ? ir.LoadGlobalU8(full) : ir.LoadGlobal32(full)};
        accesses.push_back(value.InstRecursive());
        ir.SetReg(IR::Reg::R0, value);
    }};
    for (const bool byte : {false, true}) {
        for (const IR::U32& address : lows) {
            load(address, 0, byte);
            load(address, 0x20, byte);
        }
    }
    HostTranslateInfo host{};
    host.min_ssbo_alignment = alignment;
    host.support_int64 = true;
    SwitchEnvironment env{Stage::Compute};
    Optimization::GlobalMemoryToStorageBufferPass(env, test.program, host);
    std::vector<IR::Value> offsets;
    for (const IR::Inst* const access : accesses) {
        const IR::Inst* const storage{IR::Value{const_cast<IR::Inst*>(access)}.InstRecursive()};
        REQUIRE((storage->GetOpcode() == IR::Opcode::LoadStorage32 ||
                 storage->GetOpcode() == IR::Opcode::LoadStorageU8));
        offsets.push_back(storage->Arg(1));
    }
    return offsets;
}

/// A fragment program's FMUL or FFMA that divides generic 0's x by W, folded
struct Perspective {
    Program test{Stage::Fragment};
    IR::F32 attribute;
    IR::Inst* user;

    explicit Perspective(bool native, bool negate, bool swap, bool add,
                         IR::Attribute reciprocal_of = IR::Attribute::PositionW) {
        IR::IREmitter& ir{test.ir};
        const IR::FpControl exact{.no_contraction = true};
        attribute = ir.GetAttribute(IR::Attribute::Generic0X);
        IR::F32 product{ir.FPMul(attribute, ir.GetAttribute(IR::Attribute::PositionW))};
        if (negate) {
            product = ir.BitCast<IR::F32>(IR::U32{
                ir.BitwiseXor(ir.BitCast<IR::U32>(product), ir.Imm32(0x80000000U))});
        }
        const IR::F32 reciprocal{ir.FPRecip(ir.GetAttribute(reciprocal_of))};
        const IR::F32 lhs{swap ? reciprocal : product};
        const IR::F32 rhs{swap ? product : reciprocal};
        const IR::F32 result{add ? IR::F32{ir.FPFma(lhs, rhs, ir.Imm32(0.5f), exact)}
                                 : IR::F32{ir.FPMul(lhs, rhs, exact)}};
        ir.SetFragColor(0, 0, result);
        user = &test.block.back();
        SwitchEnvironment env{Stage::Fragment, native};
        Optimization::ConstantPropagationPass(env, test.program);
    }

    IR::Value Result() const {
        return user->Arg(2).Resolve();
    }
};
} // Anonymous namespace

TEST_CASE("Folded storage offsets address the same words and bytes", "[shader][codegen_switches]") {
    const bool saved{Switches().storage_offsets};
    SCOPE_EXIT {
        Switches().storage_offsets = saved;
    };
    const u32 alignment{GENERATE(1U, 4U, 16U, 64U)};
    const bool pointer_pair{GENERATE(false, true)};
    Program plain{Stage::Compute}, folded{Stage::Compute};
    Switches().storage_offsets = false;
    const auto before{StorageOffsets(plain, alignment, pointer_pair)};
    Switches().storage_offsets = true;
    const auto after{StorageOffsets(folded, alignment, pointer_pair)};
    REQUIRE(before.size() == after.size());

    std::mt19937 random{0x5eed};
    for (u32 iteration = 0; iteration < 2000; ++iteration) {
        const bool wraps{iteration % 4 == 0};
        const u32 bits{static_cast<u32>(random())};
        const u32 pointer{wraps ? 0xffffff00U + (bits & 0xffU) : bits};
        const u32 offset_bits{static_cast<u32>(random())};
        const u32 index{iteration % 3 == 0 ? offset_bits : (offset_bits & 0xfffU)};
        const Cbuf cbuf{{POINTER, pointer}, {POINTER + 4, 1}, {INDEX, index}};
        for (size_t access = 0; access < before.size(); ++access) {
            INFO("alignment " << alignment << " access " << access << " pointer " << pointer
                              << " index " << index);
            const u32 expected{Evaluate(before[access], cbuf)};
            const u32 offset{Evaluate(after[access], cbuf)};
            const bool byte{access >= before.size() / 2};
            // The first half reads words, whose index is the offset / 4
            REQUIRE((byte ? offset : offset / 4) == (byte ? expected : expected / 4));
        }
    }
    if (alignment == 4) {
        // pointer, pointer + 0x24 and pointer + index * 48: the pointer is gone from the offset
        for (size_t access = 0; access < 8; ++access) {
            CHECK(ReadsPointer(before[access]));
            CHECK_FALSE(ReadsPointer(after[access]));
        }
        CHECK(after[2] == IR::Value{0x24U});
    }
}

TEST_CASE("A native perspective divide folds to the varying", "[shader][codegen_switches]") {
    const bool saved{Switches().fold_perspective};
    SCOPE_EXIT {
        Switches().fold_perspective = saved;
    };
    const bool swap{GENERATE(false, true)};
    Switches().fold_perspective = true;
    {
        const Perspective fold{true, false, swap, false};
        CHECK(fold.Result() == fold.attribute.Resolve());
    }
    {
        const Perspective fold{true, true, swap, false};
        const IR::Inst* const negation{fold.Result().InstRecursive()};
        REQUIRE(negation->GetOpcode() == IR::Opcode::FPNeg32);
        CHECK(negation->Arg(0).Resolve() == fold.attribute.Resolve());
    }
    {
        const Perspective fold{true, false, swap, true};
        const IR::Inst* const sum{fold.Result().InstRecursive()};
        REQUIRE(sum->GetOpcode() == IR::Opcode::FPAdd32);
        CHECK(sum->Arg(0).Resolve() == fold.attribute.Resolve());
        CHECK(sum->Arg(1) == IR::Value{0.5f});
        CHECK(sum->Flags<IR::FpControl>().no_contraction);
    }
    // Divided by something else, a Maxwell program, or the switch off: unchanged
    CHECK(Perspective{true, false, swap, false, IR::Attribute::PositionZ}
              .Result()
              .InstRecursive()
              ->GetOpcode() == IR::Opcode::FPMul32);
    CHECK(Perspective{false, false, swap, false}.Result().InstRecursive()->GetOpcode() ==
          IR::Opcode::FPMul32);
    Switches().fold_perspective = false;
    CHECK(Perspective{true, false, swap, false}.Result().InstRecursive()->GetOpcode() ==
          IR::Opcode::FPMul32);
    CHECK(Perspective{true, false, swap, true}.Result().InstRecursive()->GetOpcode() ==
          IR::Opcode::FPFma32);
}
