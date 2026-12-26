// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// A native program's global accesses that stay global are routed by reading each bound storage
// buffer's pointer from its constant buffer. A buffer bound for an access that dead code
// elimination later removes keeps its descriptor, while the reads that declared its constant
// buffer, or sized it to cover that pointer, can be gone: that constant buffer must still be
// declared and sized, or emitting the routes reads an undefined one (the process aborted), or a
// pointer outside the bound range.

#include <array>
#include <optional>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ir/basic_block.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/profile.h"

namespace {
using namespace Shader;

class NativeEnvironment final : public Environment {
public:
    NativeEnvironment() {
        stage = Stage::Compute;
    }
    bool IsNativeProgram() const override {
        return true;
    }
    bool IsCbufStorageBufferPointer(u32, u32 offset) override {
        return offset < 0x200;
    }
    u64 ReadInstruction(u32) override {
        return 0;
    }
    u32 ReadCbufValue(u32, u32) override {
        return 0;
    }
    TextureType ReadTextureType(u32) override {
        return {};
    }
    TexturePixelFormat ReadTexturePixelFormat(u32) override {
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
    std::optional<ReplaceConstant> GetReplaceConstBuffer(u32, u32) override {
        return std::nullopt;
    }
    void Dump(u64, u64) override {}
};

enum class First {
    DeadLoad,              ///< A load through the pointer at c4[0x0] whose value nothing uses
    Store,                 ///< A store through the pointer at c4[0x0]
    DeadLoadAfterLiveWord, ///< A dead load through c4[0x20]; the second store writes c4[0x0]
};

/// Two accesses: the first through a pointer in c4 only (see First); the second through
/// c0[0x100], c0[0x108] or a value the pointer search does not follow, so it stays global and is
/// routed among every bound buffer. Translated as the pipeline does after the storage buffer pass:
/// dead code elimination, then the shader info (the texture pass and WarpSharedOrderPass, which run
/// in between, and AddNVNStorageBuffers, which runs after, change nothing in this program).
struct Program {
    ObjectPool<IR::Inst> pool;
    IR::Block block{pool};
    IR::Program program;

    explicit Program(First kind) {
        IR::IREmitter ir{block};
        const auto word = [&](u32 index, u32 offset) {
            return ir.GetCbuf(ir.Imm32(index), ir.Imm32(offset));
        };
        const auto address = [&](const IR::U32& low, const IR::U32& high) {
            return IR::U64{ir.PackUint2x32(ir.CompositeConstruct(low, high))};
        };
        switch (kind) {
        case First::DeadLoad:
            static_cast<void>(ir.LoadGlobal32(address(word(4, 0x0), word(4, 0x4))));
            break;
        case First::Store:
            ir.WriteGlobal32(address(word(4, 0x0), word(4, 0x4)), ir.Imm32(1));
            break;
        case First::DeadLoadAfterLiveWord:
            static_cast<void>(ir.LoadGlobal32(address(word(4, 0x20), word(4, 0x24))));
            break;
        }
        const IR::U1 first{ir.INotEqual(word(0, 0x200), ir.Imm32(0))};
        const IR::U1 second{ir.INotEqual(word(0, 0x204), ir.Imm32(0))};
        const IR::U32 low{ir.Select(first, word(0, 0x100), word(0, 0x108))};
        const IR::U32 high{ir.Select(first, word(0, 0x104), word(0, 0x10c))};
        const IR::U32 any_low{ir.Select(second, low, ir.IMul(word(0, 0x208), ir.Imm32(3)))};
        ir.WriteGlobal32(address(any_low, high),
                         kind == First::DeadLoadAfterLiveWord ? word(4, 0x0) : ir.Imm32(2));

        program.stage = Stage::Compute;
        program.workgroup_size = {1, 1, 1};
        program.blocks = {&block};
        program.post_order_blocks = {&block};
        program.syntax_list = {{{.block = &block}, IR::AbstractSyntaxNode::Type::Block},
                               {{}, IR::AbstractSyntaxNode::Type::Return}};
        HostTranslateInfo host{};
        host.min_ssbo_alignment = 16;
        host.support_int64 = true;
        NativeEnvironment env;
        Optimization::GlobalMemoryToStorageBufferPass(env, program, host);
        Optimization::DeadCodeEliminationPass(program);
        Optimization::CollectShaderInfoPass(env, program);
    }

    /// The immediate offsets of the constant buffer reads of `index` left in the program
    std::vector<u32> ConstantBufferReadOffsets(u32 index) const {
        std::vector<u32> offsets;
        for (const IR::Inst& inst : block.Instructions()) {
            switch (inst.GetOpcode()) {
            case IR::Opcode::GetCbufU8:
            case IR::Opcode::GetCbufS8:
            case IR::Opcode::GetCbufU16:
            case IR::Opcode::GetCbufS16:
            case IR::Opcode::GetCbufU32:
            case IR::Opcode::GetCbufF32:
            case IR::Opcode::GetCbufU32x2:
                if (inst.Arg(0).IsImmediate() && inst.Arg(0).U32() == index) {
                    REQUIRE(inst.Arg(1).IsImmediate());
                    offsets.push_back(inst.Arg(1).U32());
                }
                break;
            default:
                break;
            }
        }
        return offsets;
    }

    std::vector<u32> BoundConstantBuffers() const {
        std::vector<u32> indices;
        for (const auto& descriptor : program.info.storage_buffers_descriptors) {
            indices.push_back(descriptor.cbuf_index);
        }
        return indices;
    }
};

/// The ways the routes are emitted: each buffer searched in turn, the buffer selected (as for
/// NVIDIA's proprietary driver), selected with single-candidate routes kept (its compute programs),
/// and without descriptor aliasing
Profile RouteProfile(int variant) {
    Profile profile{};
    profile.supported_spirv = 0x00010300;
    profile.support_int64 = true;
    profile.support_descriptor_aliasing = variant != 3;
    profile.unified_descriptor_binding = true;
    profile.min_ssbo_alignment = 16;
    profile.select_global_memory_buffer = variant == 1 || variant == 2;
    profile.route_single_candidates = variant == 2;
    return profile;
}

} // Anonymous namespace

TEST_CASE("A constant buffer only a removed access read is declared for the routes",
          "[shader][global_memory_routes][native_route_cbuf]") {
    Program fixture{First::DeadLoad};
    const Info& info{fixture.program.info};
    REQUIRE(info.native_global_bounds);
    // The load is gone, its buffer is still bound, and nothing else reads c4.
    REQUIRE(fixture.BoundConstantBuffers() == std::vector<u32>{0, 0, 4});
    REQUIRE(fixture.ConstantBufferReadOffsets(4).empty());
    // Checked before emitting: without the declaration, emitting the routes aborts.
    REQUIRE((info.constant_buffer_mask & (1U << 4)) != 0);
    CHECK(info.constant_buffer_used_sizes[4] >= 8);
    const int variant{GENERATE(0, 1, 2, 3)};
    CAPTURE(variant);
    CHECK_FALSE(Backend::SPIRV::EmitSPIRV(RouteProfile(variant), fixture.program).empty());
}

TEST_CASE("A constant buffer a removed access read is sized for the pointer the routes read",
          "[shader][global_memory_routes][native_route_cbuf]") {
    Program fixture{First::DeadLoadAfterLiveWord};
    const Info& info{fixture.program.info};
    REQUIRE(info.native_global_bounds);
    REQUIRE(fixture.BoundConstantBuffers() == std::vector<u32>{0, 0, 4});
    // c4 is declared by the live read of c4[0x0], and only that read sized it: the reads of the
    // dead load's pointer are gone, but the routes read that 8-byte pointer at c4[0x20].
    REQUIRE(fixture.ConstantBufferReadOffsets(4) == std::vector<u32>{0x0});
    REQUIRE((info.constant_buffer_mask & (1U << 4)) != 0);
    CHECK(info.constant_buffer_used_sizes[4] >= 0x28);
    const int variant{GENERATE(0, 1, 2, 3)};
    CAPTURE(variant);
    CHECK_FALSE(Backend::SPIRV::EmitSPIRV(RouteProfile(variant), fixture.program).empty());
}

TEST_CASE("A constant buffer a kept access reads is declared as before",
          "[shader][global_memory_routes][native_route_cbuf]") {
    Program fixture{First::Store};
    const Info& info{fixture.program.info};
    REQUIRE(info.native_global_bounds);
    REQUIRE(fixture.BoundConstantBuffers() == std::vector<u32>{0, 0, 4});
    REQUIRE((info.constant_buffer_mask & (1U << 4)) != 0);
    const int variant{GENERATE(0, 1, 2, 3)};
    CAPTURE(variant);
    CHECK_FALSE(Backend::SPIRV::EmitSPIRV(RouteProfile(variant), fixture.program).empty());
}
