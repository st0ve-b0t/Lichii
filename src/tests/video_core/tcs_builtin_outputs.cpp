// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// A tessellation control program writes the built-in outputs of its own output vertex: the
// point size and clip distances are indexed by the invocation ID. Its layer, viewport index and
// viewport mask stores never reach the rasterizer, and are removed. The programs are written by
// hand from the instruction encodings.

#include <array>
#include <cstddef>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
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

constexpr u64 Sched = 0x001F8000FC0007E0ULL;
constexpr u64 Exit = 0xE30000000007000FULL;
// S2R R0, SR_INVOCATION_ID
constexpr u64 S2RInvocationId = 0xF0C8000001170000ULL;

constexpr u32 LayerAddress = 0x064;
constexpr u32 ViewportIndexAddress = 0x068;
constexpr u32 PointSizeAddress = 0x06c;
constexpr u32 PositionXAddress = 0x070;
constexpr u32 Generic0Address = 0x080;
constexpr u32 ClipDistance0Address = 0x2c0;
constexpr u32 ViewportMaskAddress = 0x3a0;

/// AST.32 a[address], RZ of vertex RZ
constexpr u64 StoreZero(u32 address) {
    return 0xEFF07F800007FFFFULL | (static_cast<u64>(address) << 20);
}
/// AST.32 a[address], R0 of vertex RZ
constexpr u64 StoreR0(u32 address) {
    return 0xEFF07F800007FF00ULL | (static_cast<u64>(address) << 20);
}

/// Stores the point size and the first clip distance, and never reads the invocation ID.
const std::vector<u64> PointSizeAndClipProgram{StoreZero(PointSizeAddress),
                                               StoreZero(ClipDistance0Address), Exit};
/// Reads the invocation ID into generic output 0, then stores the point size, position x and the
/// first clip distance.
const std::vector<u64> BuiltInsProgram{S2RInvocationId,
                                       StoreR0(Generic0Address),
                                       StoreZero(PointSizeAddress),
                                       StoreZero(PositionXAddress),
                                       StoreZero(ClipDistance0Address),
                                       Exit};
/// Stores the layer, viewport index and viewport mask, and generic output 0.
const std::vector<u64> RasterOutputsProgram{
    StoreZero(LayerAddress), StoreZero(ViewportIndexAddress), StoreZero(ViewportMaskAddress),
    StoreZero(Generic0Address), Exit};

constexpr u32 OpTypeArray = 28;
constexpr u32 OpTypePointer = 32;
constexpr u32 OpConstant = 43;
constexpr u32 OpConstantComposite = 44;
constexpr u32 OpConstantNull = 46;
constexpr u32 OpVariable = 59;
constexpr u32 OpStore = 62;
constexpr u32 OpAccessChain = 65;
constexpr u32 OpDecorate = 71;
constexpr u32 OpLoad = 61;
constexpr u32 DecorationBuiltIn = 11;
constexpr u32 BuiltInPointSize = 1;
constexpr u32 BuiltInClipDistance = 3;
constexpr u32 BuiltInInvocationId = 8;
constexpr u32 BuiltInLayer = 9;
constexpr u32 BuiltInViewportIndex = 10;
constexpr u32 BuiltInViewportMaskNV = 5326;

class HandWrittenEnvironment final : public Shader::Environment {
public:
    HandWrittenEnvironment(Stage stage_, const std::vector<u64>& instructions) {
        stage = stage_;
        start_address = 0;
        code_base = sizeof(Shader::ProgramHeader);
        sph.common0.sph_type.Assign(1);
        sph.common0.shader_type.Assign(stage == Stage::TessellationControl ? 2 : 3);
        sph.common2.threads_per_input_primitive.Assign(3);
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

/// A host that keeps layer stores, as one with layer outputs outside geometry programs does
Shader::HostTranslateInfo LayerHost() {
    Shader::HostTranslateInfo host{};
    host.support_viewport_index_layer = true;
    return host;
}

/// A profile with clip distances and every viewport and layer output
Shader::Profile FullProfile() {
    Shader::Profile profile{};
    profile.supported_spirv = 0x00010600;
    profile.max_user_clip_distances = 8;
    profile.support_viewport_index_layer_non_geometry = true;
    profile.support_multi_viewport = true;
    profile.support_viewport_mask = true;
    return profile;
}

struct Translation {
    Shader::ObjectPool<Shader::IR::Inst> inst_pool{8192};
    Shader::ObjectPool<Shader::IR::Block> block_pool{32};
    Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_pool{32};

    Shader::IR::Program Translate(Stage stage, const std::vector<u64>& instructions,
                                  const Shader::HostTranslateInfo& host = LayerHost()) {
        HandWrittenEnvironment env{stage, instructions};
        Shader::Maxwell::Flow::CFG cfg{env, flow_pool, env.CfgOffset()};
        return Shader::Maxwell::TranslateProgram(inst_pool, block_pool, env, cfg, host);
    }
};

std::vector<u32> EmitSpirv(Shader::IR::Program& program, const char* name) {
    Shader::Backend::Bindings bindings;
    std::vector<u32> code{Shader::Backend::SPIRV::EmitSPIRV(FullProfile(), {}, program, bindings)};
    if (const char* const output_dir{std::getenv("EDEN_TCS_OUTPUTS_TEST_OUTPUT")}) {
        std::ofstream file{std::filesystem::path{output_dir} / fmt::format("{}.spv", name),
                           std::ios::binary};
        INFO("Dump of " << name << " in " << output_dir);
        REQUIRE(file.is_open());
        file.write(reinterpret_cast<const char*>(code.data()),
                   static_cast<std::streamsize>(code.size() * sizeof(u32)));
    }
    return code;
}

struct BuiltInStores {
    std::size_t direct{};             ///< Stores to the built-in variable itself
    std::size_t through_invocation{}; ///< Stores through a chain indexed first by the ID
};

/// How the module stores to the output decorated with this built-in
BuiltInStores FindStores(const std::vector<u32>& code, u32 built_in) {
    u32 variable{};
    u32 invocation_id{};
    std::vector<u32> invocation_loads;
    std::vector<u32> chains;
    BuiltInStores stores;
    for (std::size_t word = 5; word < code.size();) {
        const u32 opcode{code[word] & 0xffff};
        const u32 count{code[word] >> 16};
        if (count == 0) {
            break;
        }
        if (opcode == OpDecorate && count == 4 && code[word + 2] == DecorationBuiltIn) {
            if (code[word + 3] == built_in) {
                variable = code[word + 1];
            } else if (code[word + 3] == BuiltInInvocationId) {
                invocation_id = code[word + 1];
            }
        } else if (opcode == OpLoad && count >= 4 && code[word + 3] == invocation_id) {
            invocation_loads.push_back(code[word + 2]);
        } else if (opcode == OpAccessChain && count >= 5 && code[word + 3] == variable) {
            for (const u32 load : invocation_loads) {
                if (code[word + 4] == load) {
                    chains.push_back(code[word + 2]);
                }
            }
        } else if (opcode == OpStore && count >= 3) {
            stores.direct += code[word + 1] == variable ? 1 : 0;
            for (const u32 chain : chains) {
                stores.through_invocation += code[word + 1] == chain ? 1 : 0;
            }
        }
        word += count;
    }
    return stores;
}

/// Whether the module has a variable with an initializer, and every such initializer has the
/// variable's type, with as many constituents as elements in every array constant
bool InitializersMatch(const std::vector<u32>& code) {
    std::unordered_map<u32, u32> pointee;     // pointer type to the type it points to
    std::unordered_map<u32, u32> value_types; // constant to its type
    std::unordered_map<u32, u32> values;      // 32-bit constant to its value
    std::unordered_map<u32, u32> lengths;     // array type to the constant with its length
    std::size_t initializers{};
    bool match{true};
    for (std::size_t word = 5; word < code.size();) {
        const u32 opcode{code[word] & 0xffff};
        const u32 count{code[word] >> 16};
        if (count == 0) {
            break;
        }
        if (opcode == OpTypePointer && count == 4) {
            pointee[code[word + 1]] = code[word + 3];
        } else if ((opcode == OpConstant || opcode == OpConstantComposite ||
                    opcode == OpConstantNull) &&
                   count >= 3) {
            value_types[code[word + 2]] = code[word + 1];
            if (opcode == OpConstant && count == 4) {
                values[code[word + 2]] = code[word + 3];
            } else if (opcode == OpConstantComposite) {
                const auto length{lengths.find(code[word + 1])};
                if (length != lengths.end()) {
                    const auto elements{values.find(length->second)};
                    match = match && elements != values.end() && elements->second == count - 3;
                }
            }
        } else if (opcode == OpTypeArray && count == 4) {
            lengths[code[word + 1]] = code[word + 3];
        } else if (opcode == OpVariable && count == 5) {
            ++initializers;
            const auto value_type{value_types.find(code[word + 4])};
            const auto variable_type{pointee.find(code[word + 1])};
            match = match && value_type != value_types.end() && variable_type != pointee.end() &&
                    value_type->second == variable_type->second;
        }
        word += count;
    }
    return initializers > 0 && match;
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

/// Whether the program stores to this attribute
bool StoresAttribute(const Shader::IR::Program& program, Shader::IR::Attribute attribute) {
    for (const Shader::IR::Block* const block : program.blocks) {
        for (const Shader::IR::Inst& inst : block->Instructions()) {
            if (inst.GetOpcode() == Shader::IR::Opcode::SetAttribute &&
                inst.Arg(0).Attribute() == attribute) {
                return true;
            }
        }
    }
    return false;
}

} // Anonymous namespace

TEST_CASE("A tessellation control program writes its point size and clip distances per vertex",
          "[shader][tessellation]") {
    SECTION("without reading its invocation ID") {
        Translation translation;
        Shader::IR::Program program{
            translation.Translate(Stage::TessellationControl, PointSizeAndClipProgram)};
        const std::vector<u32> code{EmitSpirv(program, "tcs_point_size_no_id")};
        REQUIRE_FALSE(code.empty());
        const BuiltInStores point_size{FindStores(code, BuiltInPointSize)};
        CHECK(point_size.direct == 0);
        CHECK(point_size.through_invocation == 1);
        const BuiltInStores clip{FindStores(code, BuiltInClipDistance)};
        CHECK(clip.direct == 0);
        CHECK(clip.through_invocation == 1);
        // The clip distances' zero initializer has one copy for each output vertex.
        CHECK(InitializersMatch(code));
    }
    SECTION("after reading its invocation ID") {
        Translation translation;
        Shader::IR::Program program{
            translation.Translate(Stage::TessellationControl, BuiltInsProgram)};
        const std::vector<u32> code{EmitSpirv(program, "tcs_builtins")};
        REQUIRE_FALSE(code.empty());
        CHECK(FindStores(code, BuiltInPointSize).through_invocation == 1);
        CHECK(FindStores(code, BuiltInClipDistance).through_invocation == 1);
    }
}

TEST_CASE("A tessellation evaluation program writes its point size to the variable itself",
          "[shader][tessellation]") {
    // Its outputs are not arrays: there is one output vertex.
    Translation translation;
    Shader::IR::Program program{
        translation.Translate(Stage::TessellationEval, PointSizeAndClipProgram)};
    const std::vector<u32> code{EmitSpirv(program, "tes_point_size")};
    REQUIRE_FALSE(code.empty());
    const BuiltInStores point_size{FindStores(code, BuiltInPointSize)};
    CHECK(point_size.direct == 1);
    CHECK(point_size.through_invocation == 0);
    CHECK(InitializersMatch(code));
}

TEST_CASE("A tessellation control program's layer, viewport index and viewport mask stores are "
          "removed",
          "[shader][tessellation]") {
    Translation translation;
    Shader::IR::Program program{
        translation.Translate(Stage::TessellationControl, RasterOutputsProgram)};
    for (const Shader::IR::Attribute attribute :
         {Shader::IR::Attribute::Layer, Shader::IR::Attribute::ViewportIndex,
          Shader::IR::Attribute::ViewportMask}) {
        CAPTURE(attribute);
        CHECK_FALSE(StoresAttribute(program, attribute));
        CHECK_FALSE(program.info.stores[attribute]);
    }
    CHECK(program.info.stores.Generic(0));
    CHECK_FALSE(program.info.requires_layer_emulation);
    const std::vector<u32> code{EmitSpirv(program, "tcs_raster_outputs")};
    REQUIRE_FALSE(code.empty());
    CHECK_FALSE(HasBuiltIn(code, BuiltInLayer));
    CHECK_FALSE(HasBuiltIn(code, BuiltInViewportIndex));
    CHECK_FALSE(HasBuiltIn(code, BuiltInViewportMaskNV));

    // On a host without layer outputs outside geometry programs, the layer store is not emulated
    // with a generic output either: it is gone before LayerPass.
    Shader::HostTranslateInfo no_layer_host{};
    no_layer_host.support_viewport_index_layer = false;
    Translation emulating_translation;
    const Shader::IR::Program emulating{emulating_translation.Translate(
        Stage::TessellationControl, RasterOutputsProgram, no_layer_host)};
    CHECK_FALSE(emulating.info.requires_layer_emulation);
    CHECK_FALSE(StoresAttribute(emulating, Shader::IR::Attribute::Layer));
    CHECK(emulating.info.stores.Generic(0));
    for (u32 generic = 1; generic < 32; ++generic) {
        CAPTURE(generic);
        CHECK_FALSE(emulating.info.stores.Generic(generic));
    }

    // A tessellation evaluation program keeps them.
    Translation eval_translation;
    const Shader::IR::Program eval{
        eval_translation.Translate(Stage::TessellationEval, RasterOutputsProgram)};
    CHECK(StoresAttribute(eval, Shader::IR::Attribute::Layer));
    CHECK(StoresAttribute(eval, Shader::IR::Attribute::ViewportIndex));
    CHECK(StoresAttribute(eval, Shader::IR::Attribute::ViewportMask));
}
