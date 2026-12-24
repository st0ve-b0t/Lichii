// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <span>

#include "common/common_types.h"
#include "video_core/buffer_cache/back_draw_costs.h"
#include "video_core/buffer_cache/read_back_waits.h"
#include "video_core/nx2_ab_cycle.h"
#include "video_core/nx2_fast_draw.h"
#include "video_core/renderer_vulkan/unlent_draw_costs.h"
#include "video_core/vertex_input_cache.h"

namespace Vulkan {

/// The switches EDEN_NX2_AB_CYCLE can flip in a running game. To add one, make it a LiveSwitch and
/// add its line here. It may only be read by GPUBack and GPURender (FlipSwitches runs with both
/// between packets), or by other threads too if each read of it stands alone, and if it keeps
/// anything from draw to draw that is only right, or only kept up, while it is on, FlipSwitches
/// must drop that.
inline constexpr std::array ab_switches{
    // Back. Whether a report notes a sync. Noting one is always allowed, and without it the keeps
    // stay right by the switch's own argument, so nothing depends on when it flips.
    VideoCommon::AbCycle::Switch{
        "EDEN_NX2_ZPASS_KEEPS", &VideoCommon::BackDrawCosts::ZpassKeepsSwitch,
        [] { return VideoCommon::BackDrawCosts::g_counts.zpass_reports; }},
    // Back and GPURender. A bind sent without bytes needs GPURender to have stored them, which it
    // does only while the switch is on: SwitchKeeps::uniforms, and no packet may be on its way.
    VideoCommon::AbCycle::Switch{
        "EDEN_NX2_BACK_UNIFORM_KEEP", &VideoCommon::BackDrawCosts::BackUniformKeepSwitch,
        [] { return VideoCommon::BackDrawCosts::g_counts.uniforms_kept; }, "EDEN_NX2_ZPASS_KEEPS"},
    // Back. Only makes an upload longer. The tracker knows what was uploaded either way.
    VideoCommon::AbCycle::Switch{
        "EDEN_NX2_UPLOAD_RUNS", &VideoCommon::BackDrawCosts::UploadRunsSwitch,
        [] { return VideoCommon::BackDrawCosts::g_counts.upload_runs; }},
    // GPURender. Pipelines fill their entries with it on or off, and check them whole at each hit.
    VideoCommon::AbCycle::Switch{"EDEN_NX2_UNLENT_IMAGES_ACROSS_FRAMES",
                                 &UnlentImagesAcrossFramesSwitch,
                                 [] { return g_unlent_draw_costs.image_hits_across_frames; }},
    // GPURender. The recorded input is only kept up while it is on: SwitchKeeps::vertex_input.
    VideoCommon::AbCycle::Switch{"EDEN_NX2_UNLENT_INPUT_DEDUP", &UnlentInputDedupSwitch,
                                 [] { return g_unlent_draw_costs.inputs_repeated; }},
    // GPURender. Decided from the dirty flags and last values, which both ways keep up alike: what
    // leaves early had nothing to record, and its flags stay raised for the walk.
    VideoCommon::AbCycle::Switch{"EDEN_NX2_UNLENT_DYNAMIC_SKIP", &UnlentDynamicSkipSwitch,
                                 [] { return g_unlent_draw_costs.dynamic_unchanged; }},
    // Back. Decides per draw how it is sent. Both ways leave the same state behind, on the back
    // too. Does nothing unless Mesh shaders is Compute Fallback, which a launch sets.
    VideoCommon::AbCycle::Switch{"EDEN_NX2_UNLENT_MESH_EMULATION", &UnlentMeshEmulationSwitch,
                                 [] { return g_unlent_draw_costs.mesh_emulations; }},
    // Guest threads and the back, under the buffer cache's mutex. Guest threads go on while the
    // switches flip: every read decides for itself, and either way is right at any time
    // (ReadBackWaits).
    VideoCommon::AbCycle::Switch{
        "EDEN_NX2_READBACK_EXACT", &VideoCommon::ReadBackWaits::ExactSwitch,
        [] { return VideoCommon::ReadBackWaits::g_exact_reads.load(std::memory_order_relaxed); }},
    VideoCommon::AbCycle::Switch{
        "EDEN_NX2_READBACK_SUBMIT", &VideoCommon::ReadBackWaits::SubmitSwitch,
        [] { return VideoCommon::ReadBackWaits::g_early_submits.load(std::memory_order_relaxed); }},
};
static_assert(ab_switches.size() <= 32);

inline constexpr std::array ab_launch_only{
    VideoCommon::AbCycle::LaunchOnly{"EDEN_NX2_SUBMIT_THREAD",
                                     "its thread and queue are made with the scheduler"},
    VideoCommon::AbCycle::LaunchOnly{"EDEN_NX2_RADV_DCC",
                                     "it decides how images are created, and they stay that way"},
};

/// EDEN_NX2_AB_CYCLE=1
inline constexpr const char* default_ab_plan =
    "reports: ZPASS_KEEPS, reports+uniforms: ZPASS_KEEPS + BACK_UNIFORM_KEEP, "
    "uploads: UPLOAD_RUNS, images: UNLENT_IMAGES_ACROSS_FRAMES, input: UNLENT_INPUT_DEDUP, "
    "dynamic: UNLENT_DYNAMIC_SKIP, "
    "all: ZPASS_KEEPS + BACK_UNIFORM_KEEP + UPLOAD_RUNS + UNLENT_IMAGES_ACROSS_FRAMES + "
    "UNLENT_INPUT_DEDUP + UNLENT_DYNAMIC_SKIP";

/// What the switches keep from draw to draw.
struct SwitchKeeps {
    VideoCommon::DeferredUniformKeep& uniforms;
    VideoCommon::RecordedVertexInput& vertex_input;
};

/// Turns on the switches in `on` (by index) and the others off, and drops what they keep. To be
/// called between draws where GPUBack is parked and GPURender played every packet sent to it
/// (GpuSplit::LendRender): a packet built for one setting must not be played with another.
inline void FlipSwitches(std::span<const VideoCommon::AbCycle::Switch> switches, u32 on,
                         SwitchKeeps keeps) {
    for (size_t index = 0; index < switches.size(); ++index) {
        switches[index].get().Set(((on >> index) & 1) != 0);
    }
    keeps.uniforms.Clear();
    keeps.vertex_input.Forget();
    // Not needed by any switch above: the uniform keeps that are always on start over as well, so
    // that every slice starts alike.
    VideoCommon::Nx2FastDraw::NoteSync();
}

} // namespace Vulkan
