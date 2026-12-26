// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstddef>

#include "common/common_types.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/dirty_flags.h"
#include "video_core/live_switch.h"
#include "video_core/renderer_vulkan/vk_state_tracker.h"

namespace Vulkan {

/// EDEN_NX2_UNLENT_IMAGES_ACROSS_FRAMES=1: an unlent draw takes the image descriptors its pipeline
/// resolved for the same handles in an earlier frame, not only in this one.
[[nodiscard]] inline VideoCommon::LiveSwitch& UnlentImagesAcrossFramesSwitch() {
    static VideoCommon::LiveSwitch value{"EDEN_NX2_UNLENT_IMAGES_ACROSS_FRAMES"};
    return value;
}
[[nodiscard]] inline bool UnlentImagesAcrossFrames() {
    return UnlentImagesAcrossFramesSwitch().On();
}

/// EDEN_NX2_UNLENT_IMAGES_BY_VIEW=1: an unlent draw takes the image descriptors its pipeline
/// resolved for the same handles, in this frame or an earlier one, as long as its own views and
/// headers are the same. EDEN_NX2_UNLENT_IMAGES_ACROSS_FRAMES gives them up when any view in the
/// cache went away, and the collector deletes images nearly every frame. Pipelines also keep more
/// of them.
[[nodiscard]] inline VideoCommon::LiveSwitch& UnlentImagesByViewSwitch() {
    static VideoCommon::LiveSwitch value{"EDEN_NX2_UNLENT_IMAGES_BY_VIEW"};
    return value;
}

/// EDEN_NX2_UNLENT_INPUT_DEDUP=1: an unlent draw that only moved its vertex buffers does not
/// record the vertex input the command buffer already has.
[[nodiscard]] inline VideoCommon::LiveSwitch& UnlentInputDedupSwitch() {
    static VideoCommon::LiveSwitch value{"EDEN_NX2_UNLENT_INPUT_DEDUP"};
    return value;
}
[[nodiscard]] inline bool UnlentInputDedup() {
    return UnlentInputDedupSwitch().On();
}

/// EDEN_NX2_BACK_VERTEX_INPUT=1: the back finds the vertex input of an unlent draw, and GPURender
/// records it by address or, while the command buffer has it, leaves it out. Off, GPURender
/// gathers and hashes about a hundred registers for every draw that wrote one of them.
[[nodiscard]] inline VideoCommon::LiveSwitch& BackVertexInputSwitch() {
    static VideoCommon::LiveSwitch value{"EDEN_NX2_BACK_VERTEX_INPUT"};
    return value;
}

/// EDEN_NX2_UNLENT_DYNAMIC_SKIP=1: an unlent draw with none of the flags UpdateDynamicStates reads
/// leaves it at once.
[[nodiscard]] inline VideoCommon::LiveSwitch& UnlentDynamicSkipSwitch() {
    static VideoCommon::LiveSwitch value{"EDEN_NX2_UNLENT_DYNAMIC_SKIP"};
    return value;
}
[[nodiscard]] inline bool UnlentDynamicSkip() {
    return UnlentDynamicSkipSwitch().On();
}

/// EDEN_NX2_UNLENT_MESH_EMULATION=1: task and mesh draws that run on the compute fallback go to
/// GPURender without the back waiting for it. Off, the back waits at every one until GPURender
/// caught up and recorded it.
[[nodiscard]] inline VideoCommon::LiveSwitch& UnlentMeshEmulationSwitch() {
    static VideoCommon::LiveSwitch value{"EDEN_NX2_UNLENT_MESH_EMULATION"};
    return value;
}
[[nodiscard]] inline bool UnlentMeshEmulation() {
    return UnlentMeshEmulationSwitch().On();
}

/// EDEN_NX2_MESH_HOIST=1: an emulated mesh draw that continues the open render pass runs its
/// dispatches before that pass (Scheduler::OpenHoistSlot) instead of ending it. Always done on
/// MoltenVK, there only in passes an emulated mesh draw began.
[[nodiscard]] inline VideoCommon::LiveSwitch& MeshHoistSwitch() {
    static VideoCommon::LiveSwitch value{"EDEN_NX2_MESH_HOIST"};
    return value;
}

/// EDEN_NX2_UNLENT_FEWER_FENCES=1: an unlent draw whose pipeline has no separate set does not count
/// itself for one. The count is a locked add right after the draw's uniforms went to
/// write-combined memory, so it waits until they left the CPU.
[[nodiscard]] inline VideoCommon::LiveSwitch& UnlentFewerFencesSwitch() {
    static VideoCommon::LiveSwitch value{"EDEN_NX2_UNLENT_FEWER_FENCES"};
    return value;
}

/// Whether the back may send a draw of this pipeline to GPURender unlent, as far as task and mesh
/// programs go. `native`: the device runs them (and EDEN_NX2_RENDER_UNLEND_MESH is on).
[[nodiscard]] constexpr bool UnlendsMeshPipeline(bool mesh, bool emulated, bool native,
                                                 bool emulation) noexcept {
    return !mesh || (emulated ? emulation : native);
}

/// The device features that decide which dirty flags UpdateDynamicStates reads.
struct DynamicStateFeatures {
    bool extended{};           ///< VK_EXT_extended_dynamic_state
    bool extended2{};          ///< VK_EXT_extended_dynamic_state2
    bool logic_op{};           ///< its logic op
    bool extended3_enables{};  ///< VK_EXT_extended_dynamic_state3 enables
    bool extended3_blending{}; ///< VK_EXT_extended_dynamic_state3 blending
    bool color_write_enable{}; ///< VK_EXT_color_write_enable
    bool line_rasterization{}; ///< VK_EXT_line_rasterization
};

/// The flags that make UpdateDynamicStates record something, the vertex input aside
/// (UpdateVertexInput decides that itself). A flag read only behind another one is left out: the
/// register tables raise both. So is one nothing clears on GPURender's view (LineStippleParams,
/// ViewportSwizzles, the per-binding vertex buffer flags): it would stay set for good.
[[nodiscard]] inline Tegra::Engines::Maxwell3D::DirtyState::Flags DynamicStateReads(
    const DynamicStateFeatures& features) {
    Tegra::Engines::Maxwell3D::DirtyState::Flags reads{};
    const auto add = [&reads](auto... flags) { (reads.set(static_cast<size_t>(flags)), ...); };
    add(Dirty::Viewports, Dirty::Scissors, VideoCommon::Dirty::RescaleViewports,
        VideoCommon::Dirty::RescaleScissors, Dirty::DepthBias, VideoCommon::Dirty::DepthBiasGlobal,
        Dirty::BlendConstants, Dirty::DepthBounds, Dirty::StencilProperties, Dirty::LineWidth);
    if (features.extended) {
        add(Dirty::CullMode, Dirty::DepthCompareOp, Dirty::FrontFace, Dirty::StencilOp,
            Dirty::StateEnable);
    }
    if (features.extended2) {
        add(Dirty::PrimitiveRestartEnable, Dirty::RasterizerDiscardEnable, Dirty::DepthBiasEnable);
    }
    if (features.logic_op) {
        add(Dirty::LogicOp);
    }
    if (features.extended3_enables) {
        add(Dirty::LogicOpEnable, Dirty::DepthClampEnable, Dirty::LineStippleEnable,
            Dirty::ConservativeRasterizationMode, Dirty::AlphaToCoverageEnable,
            Dirty::AlphaToOneEnable);
        if (features.line_rasterization) {
            add(Dirty::LineRasterizationMode);
        }
    }
    if (features.extended3_blending) {
        add(Dirty::Blending);
    } else if (features.color_write_enable) {
        add(Dirty::ColorMask);
    }
    return reads;
}

/// Why an unlent draw resolved its image descriptors in full: the last check an entry with its
/// handles failed.
enum class ImageMiss : u8 {
    Uncacheable,
    Handles, ///< no entry holds these handles
    Frame,   ///< resolved in an earlier frame (the switch above is off)
    Tables,  ///< a view was removed, a scale changed or a header table was bound or invalidated
    Headers, ///< a texture or sampler header changed in guest memory
    Upload,  ///< an image needs an upload or a newer alias
    Count,
};

/// What unlent draws did on GPURender, the only thread that counts and reads it.
struct UnlentDrawCosts {
    u64 draws{};
    u64 image_hits{};
    u64 image_hits_across_frames{};
    u64 image_hits_by_view{}; ///< ...and those only EDEN_NX2_UNLENT_IMAGES_BY_VIEW takes
    std::array<u64, static_cast<size_t>(ImageMiss::Count)> image_misses{};
    u64 inputs_recorded{};
    u64 inputs_repeated{}; ///< the same input again, left out with the switch on
    u64 inputs_from_back{}; ///< recorded or left out, EDEN_NX2_BACK_VERTEX_INPUT
    u64 mesh_emulations{}; ///< draws on the compute fallback (EDEN_NX2_UNLENT_MESH_EMULATION)
    u64 mesh_hoisted{};    ///< emulated mesh draws, lent or not, that left the pass open
    u64 mesh_in_place{};   ///< ...and those whose dispatches ran outside any pass, in their place
    u64 set_counts_left_out{}; ///< EDEN_NX2_UNLENT_FEWER_FENCES
    u64 dynamic_unchanged{}; ///< nothing to record, left early with the switch on
    u64 window_start{};
};
inline UnlentDrawCosts g_unlent_draw_costs;

} // namespace Vulkan
