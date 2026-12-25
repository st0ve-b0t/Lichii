// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Fragment shaders that keep state for each of their pixels in a storage image, with atomics at
// the pixel's position. With scaled render targets every host pixel needs a texel of its own.

#include <utility>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "common/settings.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/frontend/ir/program.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/object_pool.h"

namespace {

using namespace Shader;

enum class Coordinates {
    Pixel,
    Offset,
    Swapped,
    Constant,
    Redirected,
    Clamped,
};

struct ScaledSettings {
    ScaledSettings() {
        Settings::values.resolution_info.up_scale = 2;
        Settings::values.resolution_info.down_shift = 0;
        Settings::values.resolution_info.up_factor = 2.0f;
        Settings::values.resolution_info.down_factor = 0.5f;
        Settings::values.resolution_info.active = true;
    }
    ~ScaledSettings() {
        Settings::values.resolution_info = previous;
    }
    Settings::ResolutionScalingInfo previous{Settings::values.resolution_info};
};

/// The position as F2I.S32.TRUNC converts it.
IR::U32 PixelPosition(IR::IREmitter& ir, IR::Attribute attribute) {
    const IR::F32 rounded{ir.FPTrunc(ir.GetAttribute(attribute))};
    const IR::U1 at_limit{ir.FPGreaterThanEqual(rounded, ir.Imm32(0x1p31f))};
    const IR::U1 replaced{ir.LogicalOr(ir.FPIsNan(rounded), at_limit)};
    const IR::F32 safe{ir.Select(replaced, ir.Imm32(0.0f), rounded)};
    const IR::F32 clamped{ir.FPClamp(safe, ir.Imm32(-0x1p31f), ir.Imm32(0x1.fffffep30f))};
    const IR::U32 converted{ir.Select(at_limit, ir.Imm32(0x7fffffffU),
                                      IR::U32{ir.ConvertFToS(32, clamped)})};
    return IR::U32{ir.Select(ir.FPIsNan(rounded), ir.Imm32(0U), converted)};
}

struct Access {
    bool is_pixel_state{};
    bool scaled{};
};

/// Runs the pass over one atomic, and with `writes` an image store of the same image.
Access Rescale(Stage stage, Coordinates coordinates, bool writes = false) {
    const ScaledSettings settings;
    ObjectPool<IR::Inst> inst_pool{256};
    IR::Block block{inst_pool};
    IR::Program program{};
    program.stage = stage;
    program.info.image_descriptors.push_back({
        .type = TextureType::Color2D,
        .format = ImageFormat::R32_UINT,
        .is_written = true,
        .is_read = true,
        .is_integer = true,
        .cbuf_index = 0,
        .cbuf_offset = 0,
        .count = 1,
        .size_shift = 0,
    });
    program.blocks.push_back(&block);
    program.post_order_blocks.push_back(&block);

    IR::IREmitter ir{block};
    IR::U32 x{ir.Imm32(3U)};
    IR::U32 y{ir.Imm32(5U)};
    if (coordinates != Coordinates::Constant) {
        x = PixelPosition(ir, IR::Attribute::PositionX);
        y = PixelPosition(ir, IR::Attribute::PositionY);
    }
    if (coordinates == Coordinates::Offset) {
        x = ir.IAdd(x, ir.Imm32(1U));
    }
    if (coordinates == Coordinates::Redirected) {
        // Every second pixel shares the texels of the first column.
        const IR::U1 odd{ir.INotEqual(ir.BitwiseAnd(y, ir.Imm32(1U)), ir.Imm32(0U))};
        x = IR::U32{ir.Select(odd, ir.Imm32(0U), x)};
    }
    if (coordinates == Coordinates::Clamped) {
        const IR::F32 position{ir.GetAttribute(IR::Attribute::PositionX)};
        x = ir.ConvertFToS(32, ir.FPClamp(position, ir.Imm32(0.0f), ir.Imm32(7.0f)));
    }
    if (coordinates == Coordinates::Swapped) {
        std::swap(x, y);
    }
    IR::TextureInstInfo info{};
    info.type.Assign(TextureType::Color2D);
    info.image_format.Assign(ImageFormat::R32_UINT);
    const IR::Value coords{ir.CompositeConstruct(x, y)};
    const IR::Value result{ir.ImageAtomicOr(ir.Imm32(0U), coords, ir.Imm32(1U), info)};
    IR::Inst* const atomic{result.InstRecursive()};
    atomic->ReplaceOpcode(IR::Opcode::ImageAtomicOr32);
    if (writes) {
        ir.ImageWrite(ir.Imm32(0U), coords, ir.CompositeConstruct(x, y, x, y), info);
        block.back().ReplaceOpcode(IR::Opcode::ImageWrite);
    }

    Optimization::RescalingPass(program);
    return {
        .is_pixel_state = program.info.image_descriptors.front().is_pixel_state,
        .scaled = atomic->Arg(1) != coords,
    };
}

} // Anonymous namespace

TEST_CASE("Image atomics at the pixel's position take the render targets' scale",
          "[shader][rescaling]") {
    const Access access{Rescale(Stage::Fragment, Coordinates::Pixel)};
    CHECK(access.is_pixel_state);
    CHECK(access.scaled);
}

TEST_CASE("Image atomics at other positions stay at the guest's resolution",
          "[shader][rescaling]") {
    const auto coordinates =
        GENERATE(Coordinates::Offset, Coordinates::Swapped, Coordinates::Constant,
                 Coordinates::Redirected, Coordinates::Clamped);
    const Access access{Rescale(Stage::Fragment, coordinates)};
    CHECK_FALSE(access.is_pixel_state);
    CHECK_FALSE(access.scaled);
}

TEST_CASE("An image the shader also stores to stays at the guest's resolution",
          "[shader][rescaling]") {
    const Access access{Rescale(Stage::Fragment, Coordinates::Pixel, true)};
    CHECK_FALSE(access.is_pixel_state);
    CHECK_FALSE(access.scaled);
}

TEST_CASE("Image atomics of a compute shader stay at the guest's resolution",
          "[shader][rescaling]") {
    const Access access{Rescale(Stage::Compute, Coordinates::Constant)};
    CHECK_FALSE(access.is_pixel_state);
    CHECK_FALSE(access.scaled);
}
