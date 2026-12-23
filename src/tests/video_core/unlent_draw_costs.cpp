// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "video_core/dirty_flags.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/renderer_vulkan/unlent_draw_costs.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"

namespace {

using Flags = Tegra::Engines::Maxwell3D::DirtyState::Flags;
namespace Dirty = Vulkan::Dirty;
namespace CommonDirty = VideoCommon::Dirty;

constexpr Vulkan::DynamicStateFeatures AllFeatures{
    .extended = true,
    .extended2 = true,
    .logic_op = true,
    .extended3_enables = true,
    .extended3_blending = true,
    .color_write_enable = true,
    .line_rasterization = true,
};

/// The flags UpdateDynamicStates clears with every feature, in its order.
void Consume(Vulkan::StateTracker& tracker, Flags& flags) {
    tracker.TouchViewports();
    tracker.TouchScissors();
    tracker.TouchDepthBias();
    tracker.TouchDepthBias(); // DepthBiasGlobal, when both were set
    tracker.TouchBlendConstants();
    tracker.TouchDepthBounds();
    tracker.TouchStencilProperties();
    tracker.TouchStencilReference();
    tracker.TouchStencilWriteMask();
    tracker.TouchStencilCompare();
    tracker.ClearStencilReset();
    tracker.TouchLineWidth();
    tracker.TouchCullMode();
    tracker.TouchDepthCompareOp();
    tracker.TouchFrontFace();
    tracker.TouchStencilOp();
    tracker.TouchStateEnable();
    tracker.TouchDepthBoundsTestEnable();
    tracker.TouchDepthTestEnable();
    tracker.TouchDepthWriteEnable();
    tracker.TouchStencilTestEnable();
    tracker.TouchPrimitiveRestartEnable();
    tracker.TouchRasterizerDiscardEnable();
    tracker.TouchDepthBiasEnable();
    tracker.TouchLogicOp();
    tracker.TouchLogicOpEnable();
    tracker.TouchDepthClampEnable();
    tracker.TouchLineRasterizationMode();
    tracker.TouchLineStippleEnable();
    tracker.TouchConservativeRasterizationMode();
    tracker.TouchAlphaToCoverageEnable();
    tracker.TouchAlphaToOneEnable();
    tracker.TouchBlending();
    tracker.TouchColorMask();
    tracker.TouchBlendEnable();
    tracker.TouchBlendEquations();
    // UpdateVertexInput, and PlayUnlentDraw after it.
    flags[Dirty::VertexInput] = false;
    for (size_t index = 0; index < 32; ++index) {
        flags[Dirty::VertexAttribute0 + index] = false;
        flags[Dirty::VertexBinding0 + index] = false;
    }
    flags[CommonDirty::VertexBuffers] = false;
}

} // namespace

TEST_CASE("A new command buffer leaves flags UpdateDynamicStates never clears",
          "[video_core][unlent_draw_costs]") {
    Flags view{};
    Vulkan::StateTracker tracker;
    tracker.SwapFlags(&view);
    const Flags reads = Vulkan::DynamicStateReads(AllFeatures);

    tracker.InvalidateCommandBufferState();
    CHECK((view & reads).any());
    CHECK(tracker.StencilReset());

    Consume(tracker, view);
    // Still set on the view, and in the mask the older early return tests.
    CHECK(view[Dirty::LineStippleParams]);
    CHECK(view[CommonDirty::VertexBuffer0]);
    CHECK((view & reads).none());
    CHECK_FALSE(tracker.StencilReset());
}

TEST_CASE("Every flag that starts a dynamic state command is read",
          "[video_core][unlent_draw_costs]") {
    const Flags reads = Vulkan::DynamicStateReads(AllFeatures);
    for (const size_t flag : {
             size_t{Dirty::Viewports}, size_t{Dirty::Scissors}, size_t{Dirty::DepthBias},
             size_t{Dirty::BlendConstants}, size_t{Dirty::DepthBounds},
             size_t{Dirty::StencilProperties}, size_t{Dirty::LineWidth}, size_t{Dirty::CullMode},
             size_t{Dirty::DepthCompareOp}, size_t{Dirty::FrontFace}, size_t{Dirty::StencilOp},
             size_t{Dirty::StateEnable}, size_t{Dirty::PrimitiveRestartEnable},
             size_t{Dirty::RasterizerDiscardEnable}, size_t{Dirty::DepthBiasEnable},
             size_t{Dirty::LogicOp}, size_t{Dirty::LogicOpEnable}, size_t{Dirty::DepthClampEnable},
             size_t{Dirty::LineRasterizationMode}, size_t{Dirty::LineStippleEnable},
             size_t{Dirty::ConservativeRasterizationMode}, size_t{Dirty::AlphaToCoverageEnable},
             size_t{Dirty::AlphaToOneEnable}, size_t{Dirty::Blending},
             size_t{CommonDirty::RescaleViewports}, size_t{CommonDirty::RescaleScissors},
             size_t{CommonDirty::DepthBiasGlobal},
         }) {
        CAPTURE(flag);
        CHECK(reads[flag]);
    }
    // The vertex input decides for itself.
    CHECK_FALSE(reads[Dirty::VertexInput]);
    CHECK_FALSE(reads[CommonDirty::VertexBuffers]);
}

TEST_CASE("Flags of missing features are not read: nothing would clear them",
          "[video_core][unlent_draw_costs]") {
    const Flags core = Vulkan::DynamicStateReads({});
    CHECK(core[Dirty::Viewports]);
    CHECK_FALSE(core[Dirty::CullMode]);
    CHECK_FALSE(core[Dirty::DepthBiasEnable]);
    CHECK_FALSE(core[Dirty::LogicOp]);
    CHECK_FALSE(core[Dirty::Blending]);
    CHECK_FALSE(core[Dirty::ColorMask]);

    CHECK(Vulkan::DynamicStateReads({.color_write_enable = true})[Dirty::ColorMask]);
    const Flags no_lines = Vulkan::DynamicStateReads({.extended3_enables = true});
    CHECK(no_lines[Dirty::LogicOpEnable]);
    CHECK_FALSE(no_lines[Dirty::LineRasterizationMode]);
}
