// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// For a program that loads attributes by index, the info takes the inputs its header lists as
// loads. The indexed loads read only position and generics, so a system input the header lists
// in a stage that can't have it would only be declared, which Vulkan doesn't allow: the header
// adds a system input only in a stage that can have it. A direct read is still kept. The programs
// are written by hand from the instruction encodings.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>

#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/object_pool.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/program_header.h"
#include "shader_recompiler/runtime_info.h"

namespace {

using Shader::Stage;
using Shader::IR::Attribute;

constexpr u64 Sched = 0x001F8000FC0007E0ULL;
constexpr u64 Exit = 0xE30000000007000FULL;
// S2R R3, SR_INVOCATION_ID
constexpr u64 S2RInvocationIdR3 = 0xF0C8000001170003ULL;
// ALD.32 R2, a[0x80] (generic input 0, component x), vertex RZ
constexpr u64 AldR2Generic0 = 0xEFD87F800807FF02ULL;
// ALD.32 R0, a[R2 + 0x80], vertex R3: the vertex is the invocation ID in the tessellation
// control program and zero elsewhere
constexpr u64 AldR0IndexedVertexR3 = 0xEFD8018008070200ULL;
// AST.32 a[0x80], R0 (generic output 0, component x), vertex RZ
constexpr u64 AstGeneric0FromR0 = 0xEFF07F800807FF00ULL;
// ALD.32 R1, a[0x64] (layer), vertex RZ
constexpr u64 AldR1Layer = 0xEFD87F800647FF01ULL;
// AST.32 a[0x84], R1 (generic output 0, component y), vertex RZ
constexpr u64 AstGeneric0YFromR1 = 0xEFF07F800847FF01ULL;

constexpr u32 OpTypeArray = 28;
constexpr u32 OpTypePointer = 32;
constexpr u32 OpVariable = 59;
constexpr u32 OpDecorate = 71;
constexpr u32 OpMemberDecorate = 72;
constexpr u32 OpSwitch = 251;
constexpr u32 StorageClassInput = 1;
constexpr u32 DecorationBuiltIn = 11;
constexpr u32 BuiltInPosition = 0;
/// The indexed load function's switch case for the position vector (attribute 28, 7 vectors in)
constexpr u32 PositionVector = 7;
constexpr u32 BuiltInPrimitiveId = 7;
constexpr u32 BuiltInLayer = 9;
constexpr u32 BuiltInTessCoord = 13;
constexpr u32 BuiltInPointCoord = 16;
constexpr u32 BuiltInVertexIndex = 42;
constexpr u32 BuiltInInstanceIndex = 43;

class HandWrittenEnvironment final : public Shader::Environment {
public:
    HandWrittenEnvironment(Stage stage_, bool direct_layer_read) {
        stage = stage_;
        start_address = 0;
        code_base = sizeof(Shader::ProgramHeader);
        sph.common0.sph_type.Assign(1);
        switch (stage) {
        case Stage::VertexB:
            sph.common0.shader_type.Assign(1);
            break;
        case Stage::TessellationControl:
            sph.common0.shader_type.Assign(2);
            sph.common2.threads_per_input_primitive.Assign(3);
            break;
        case Stage::TessellationEval:
            sph.common0.shader_type.Assign(3);
            break;
        default:
            sph.common0.shader_type.Assign(4);
            sph.common3.output_topology.Assign(Shader::OutputTopology::PointList);
            sph.common4.max_output_vertices.Assign(1);
            sph.common2.threads_per_input_primitive.Assign(1);
            break;
        }
        // The header lists generic 0 and every system input an indexed load could be given.
        sph.vtg.imap_generic_vector[0] = 0x0f;
        sph.vtg.imap_systemb.primitive_array_id.Assign(1);
        sph.vtg.imap_systemb.rt_array_index.Assign(1);
        sph.vtg.imap_systemb.raw |= 0xf0; // position x, y, z and w
        sph.vtg.point_sprite_s.Assign(1);
        sph.vtg.point_sprite_t.Assign(1);
        sph.vtg.tessellation_eval_point_u.Assign(1);
        sph.vtg.tessellation_eval_point_v.Assign(1);
        sph.vtg.instance_id.Assign(1);
        sph.vtg.vertex_id.Assign(1);

        std::vector<u64> instructions;
        if (stage == Stage::TessellationControl) {
            instructions.push_back(S2RInvocationIdR3);
        }
        instructions.push_back(AldR2Generic0);
        instructions.push_back(AldR0IndexedVertexR3);
        instructions.push_back(AstGeneric0FromR0);
        if (direct_layer_read) {
            instructions.push_back(AldR1Layer);
            instructions.push_back(AstGeneric0YFromR1);
        }
        instructions.push_back(Exit);
        u32 address = code_base;
        std::size_t next = 0;
        while (next < instructions.size()) {
            code.push_back(address % 32 == 0 ? Sched : instructions[next++]);
            address += sizeof(u64);
        }
    }

    u32 CfgOffset() const {
        return code_base;
    }

    u64 ReadInstruction(u32 address) override {
        if (address < code_base) {
            return 0;
        }
        const std::size_t index = (address - code_base) / sizeof(u64);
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
        return {1, 1, 1};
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
    u32 code_base{};
};

const char* StageName(Stage stage) {
    switch (stage) {
    case Stage::VertexB:
        return "vertex";
    case Stage::TessellationControl:
        return "tess_control";
    case Stage::TessellationEval:
        return "tess_eval";
    case Stage::Geometry:
        return "geometry";
    default:
        return "other";
    }
}

struct Translation {
    Shader::ObjectPool<Shader::IR::Inst> inst_pool{8192};
    Shader::ObjectPool<Shader::IR::Block> block_pool{32};
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_pool{32};

    Shader::IR::Program Translate(Stage stage, bool direct_layer_read = false) {
        HandWrittenEnvironment env{stage, direct_layer_read};
        Shader::Maxwell::Flow::CFG cfg{env, flow_pool, env.CfgOffset()};
        Shader::IR::Program program{Shader::Maxwell::TranslateProgram(
            inst_pool, block_pool, env, cfg, Shader::HostTranslateInfo{})};
        REQUIRE(program.info.loads_indexed_attributes);
        return program;
    }
};

std::vector<u32> EmitSpirv(Shader::IR::Program& program) {
    Shader::Profile profile{};
    profile.supported_spirv = 0x00010600;
    Shader::RuntimeInfo runtime_info{};
    runtime_info.previous_stage_stores = program.info.loads;
    runtime_info.tess_primitive = Shader::TessPrimitive::Triangles;
    Shader::Backend::Bindings bindings;
    std::vector<u32> code{
        Shader::Backend::SPIRV::EmitSPIRV(profile, runtime_info, program, bindings)};
    if (const char* const output_dir{std::getenv("EDEN_HEADER_INPUTS_TEST_OUTPUT")}) {
        std::ofstream file{std::filesystem::path{output_dir} /
                               fmt::format("header_inputs_{}.spv", StageName(program.stage)),
                           std::ios::binary};
        file.write(reinterpret_cast<const char*>(code.data()),
                   static_cast<std::streamsize>(code.size() * sizeof(u32)));
    }
    return code;
}

/// Whether the module decorates a variable with this built-in
bool HasBuiltIn(const std::vector<u32>& code, u32 built_in) {
    for (std::size_t word = 5; word < code.size();) {
        const u32 opcode{code[word] & 0xffff};
        const u32 count{code[word] >> 16};
        if (count == 0) {
            break;
        }
        if (opcode == OpDecorate && count == 4 && code[word + 2] == DecorationBuiltIn &&
            code[word + 3] == built_in) {
            return true;
        }
        word += count;
    }
    return false;
}

/// Whether the module has an Input variable that is, or whose block holds, the Position built-in
bool HasPositionInput(const std::vector<u32>& code) {
    std::vector<u32> position_ids;   // variables or block types decorated with Position
    std::vector<u32> input_pointees; // what each Input variable's pointer type points to
    std::vector<u32> input_variables;
    std::unordered_map<u32, u32> pointees; // pointer type to the type it points to
    std::unordered_map<u32, u32> elements; // array type to its element type
    for (std::size_t word = 5; word < code.size();) {
        const u32 opcode{code[word] & 0xffff};
        const u32 count{code[word] >> 16};
        if (count == 0) {
            break;
        }
        if (opcode == OpDecorate && count == 4 && code[word + 2] == DecorationBuiltIn &&
            code[word + 3] == BuiltInPosition) {
            position_ids.push_back(code[word + 1]);
        } else if (opcode == OpMemberDecorate && count == 5 &&
                   code[word + 3] == DecorationBuiltIn && code[word + 4] == BuiltInPosition) {
            position_ids.push_back(code[word + 1]);
        } else if (opcode == OpTypeArray && count == 4) {
            elements[code[word + 1]] = code[word + 2];
        } else if (opcode == OpTypePointer && count == 4) {
            pointees[code[word + 1]] = code[word + 3];
        } else if (opcode == OpVariable && count >= 4 && code[word + 3] == StorageClassInput) {
            input_variables.push_back(code[word + 2]);
            input_pointees.push_back(pointees.contains(code[word + 1]) ? pointees[code[word + 1]]
                                                                       : 0);
        }
        word += count;
    }
    const auto is_position{[&](u32 id) {
        return std::find(position_ids.begin(), position_ids.end(), id) != position_ids.end();
    }};
    for (std::size_t i = 0; i < input_variables.size(); ++i) {
        u32 type{input_pointees[i]};
        while (elements.contains(type)) {
            type = elements[type];
        }
        if (is_position(input_variables[i]) || is_position(type)) {
            return true;
        }
    }
    return false;
}

/// Whether a switch in the module has a case for this literal: the indexed load function's
/// switch has one per attribute vector it can read
bool HasSwitchCase(const std::vector<u32>& code, u32 literal) {
    for (std::size_t word = 5; word < code.size();) {
        const u32 opcode{code[word] & 0xffff};
        const u32 count{code[word] >> 16};
        if (count == 0) {
            break;
        }
        if (opcode == OpSwitch) {
            for (std::size_t operand = 3; operand + 1 < count; operand += 2) {
                if (code[word + operand] == literal) {
                    return true;
                }
            }
        }
        word += count;
    }
    return false;
}

struct Expected {
    Stage stage;
    bool primitive_id;
    bool position;
    bool tess_coord;
    bool vertex_instance_ids;
};

} // Anonymous namespace

TEST_CASE("The header adds only the system inputs a stage can have to its indexed loads",
          "[shader][header_inputs]") {
    for (const Expected& expected : {
             Expected{Stage::VertexB, false, false, false, true},
             Expected{Stage::TessellationControl, true, true, false, false},
             Expected{Stage::TessellationEval, true, true, true, false},
             Expected{Stage::Geometry, true, true, false, false},
         }) {
        CAPTURE(StageName(expected.stage));
        Translation translation;
        Shader::IR::Program program{translation.Translate(expected.stage)};
        const Shader::VaryingState& loads{program.info.loads};
        CHECK(loads.Generic(0));
        CHECK(loads[Attribute::PrimitiveId] == expected.primitive_id);
        CHECK(loads.AnyComponent(Attribute::PositionX) == expected.position);
        CHECK(loads[Attribute::TessellationEvaluationPointU] == expected.tess_coord);
        CHECK(loads[Attribute::InstanceId] == expected.vertex_instance_ids);
        CHECK(loads[Attribute::VertexId] == expected.vertex_instance_ids);
        // Layer and point coordinates are fragment inputs.
        CHECK_FALSE(loads[Attribute::Layer]);
        CHECK_FALSE(loads[Attribute::PointSpriteS]);

        const std::vector<u32> code{EmitSpirv(program)};
        REQUIRE_FALSE(code.empty());
        CHECK(HasBuiltIn(code, BuiltInPrimitiveId) == expected.primitive_id);
        CHECK(HasBuiltIn(code, BuiltInTessCoord) == expected.tess_coord);
        CHECK(HasBuiltIn(code, BuiltInInstanceIndex) == expected.vertex_instance_ids);
        CHECK(HasBuiltIn(code, BuiltInVertexIndex) == expected.vertex_instance_ids);
        CHECK_FALSE(HasBuiltIn(code, BuiltInLayer));
        CHECK_FALSE(HasBuiltIn(code, BuiltInPointCoord));
        // A vertex program has a Position output but no Position input, and its indexed load no
        // longer reads one at the position slot.
        CHECK(HasPositionInput(code) == expected.position);
        CHECK(HasSwitchCase(code, PositionVector) == expected.position);
    }
}

TEST_CASE("A system input an instruction reads directly stays a load", "[shader][header_inputs]") {
    // Vulkan allows a Layer input only in fragment programs (VUID-Layer-Layer-04274), but a Maxwell
    // geometry or tessellation program may read the layer its vertices were given. The load is
    // kept because EmitGetAttribute reads the layer through its declared input; routing that read
    // elsewhere is a separate change.
    for (const Stage stage : {Stage::TessellationEval, Stage::Geometry}) {
        CAPTURE(StageName(stage));
        Translation translation;
        const Shader::IR::Program program{translation.Translate(stage, true)};
        CHECK(program.info.loads[Attribute::Layer]);
    }
}
