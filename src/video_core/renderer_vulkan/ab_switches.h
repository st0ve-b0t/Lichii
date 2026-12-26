// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <span>

#include "common/common_types.h"
#include "common/thread.h"
#include "video_core/buffer_cache/back_draw_costs.h"
#include "video_core/buffer_cache/read_back_waits.h"
#include "video_core/gpu_split.h"
#include "video_core/host_vsync.h"
#include "video_core/live_switch.h"
#include "video_core/nx2_ab_cycle.h"
#include "video_core/nx2_delay_probe.h"
#include "video_core/nx2_fast_draw.h"
#include "video_core/nx2_front_macros.h"
#include "video_core/query_cache/query_base.h"
#include "video_core/renderer_vulkan/unlent_draw_costs.h"
#include "video_core/vertex_input_cache.h"

namespace Vulkan {

inline constexpr const char* KeepGpuPinsName = "EDEN_NX2_KEEP_GPU_PINS";
inline VideoCommon::LiveSwitch& KeepGpuPinsSwitch() {
    static VideoCommon::LiveSwitch keep{KeepGpuPinsName};
    return keep;
}
/// Only for the cycle: at launch it does nothing.
inline VideoCommon::LiveSwitch& PinBackOnlySwitch() {
    static VideoCommon::LiveSwitch back_only{"EDEN_NX2_PIN_BACK_ONLY"};
    return back_only;
}
/// Has the threads run where the switches say. Off is what GameMode makes of the pins every 5 s:
/// every thread on every CPU. A plain store, so it may run where the GPU threads wait; the masks
/// change on the keeper's thread within about 0.1 s, during the slice's warm-up.
inline void HoldPins() {
    Common::HoldGpuPins(!KeepGpuPinsSwitch().On()   ? Common::PinHold::Free
                        : PinBackOnlySwitch().On() ? Common::PinHold::Back
                                                   : Common::PinHold::Plan);
}

/// Slows one part of a frame down (nx2_delay_probe.h). Any thread reads it, alone each time.
/// Counted in microseconds.
template <VideoCommon::DelayProbe::Place place>
inline constexpr VideoCommon::AbCycle::Switch delay_switch{
    VideoCommon::DelayProbe::SwitchNames[static_cast<size_t>(place)],
    &VideoCommon::DelayProbe::Switch<place>, &VideoCommon::DelayProbe::AddedUs<place>};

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
    // GPURender. Entries hold what either check needs, and both check them whole at each hit. Off
    // again, the entries past the first two of a bucket are still found, and replaced as the
    // oldest ones.
    VideoCommon::AbCycle::Switch{"EDEN_NX2_UNLENT_IMAGES_BY_VIEW", &UnlentImagesByViewSwitch,
                                 [] { return g_unlent_draw_costs.image_hits_by_view; }},
    // Back. Where a draw's texture handles are read, which its packet says.
    VideoCommon::AbCycle::Switch{
        "EDEN_NX2_BACK_HANDLES", &VideoCommon::BackDrawCosts::BackHandlesSwitch,
        [] { return VideoCommon::BackDrawCosts::g_counts.handles_read_on_back; }},
    // Back. Each packet has the draw's vertex input or doesn't. What the back keeps follows from
    // the registers written since, noted either way, and GPURender forgets the input it recorded
    // when another is.
    VideoCommon::AbCycle::Switch{"EDEN_NX2_BACK_VERTEX_INPUT", &BackVertexInputSwitch,
                                 [] { return g_unlent_draw_costs.inputs_from_back; }},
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
    // GPURender (or the back, while GPURender runs nothing). Asked for each emulated mesh draw, whose
    // dispatch and draw are recorded together. Slots left from before are never used.
    VideoCommon::AbCycle::Switch{"EDEN_NX2_MESH_HOIST", &MeshHoistSwitch,
                                 [] { return g_unlent_draw_costs.mesh_hoisted; }},
    // Guest threads and the back, under the buffer cache's mutex. Guest threads go on while the
    // switches flip: every read decides for itself, and either way is right at any time
    // (ReadBackWaits).
    VideoCommon::AbCycle::Switch{
        "EDEN_NX2_READBACK_EXACT", &VideoCommon::ReadBackWaits::ExactSwitch,
        [] { return VideoCommon::ReadBackWaits::g_exact_reads.load(std::memory_order_relaxed); }},
    VideoCommon::AbCycle::Switch{
        "EDEN_NX2_READBACK_SUBMIT", &VideoCommon::ReadBackWaits::SubmitSwitch,
        [] { return VideoCommon::ReadBackWaits::g_early_submits.load(std::memory_order_relaxed); }},
    // Where threads run, not what draws do: HoldPins hands it to the thread that keeps the pins.
    VideoCommon::AbCycle::Switch{KeepGpuPinsName, &KeepGpuPinsSwitch},
    // The front and the guest cores share the other cores instead of being pinned as well.
    VideoCommon::AbCycle::Switch{"EDEN_NX2_PIN_BACK_ONLY", &PinBackOnlySwitch, nullptr,
                                 KeepGpuPinsName},
    // The front, at each poll of a waiting acquire by itself: only when it drains next.
    VideoCommon::AbCycle::Switch{
        "EDEN_NX2_ACQUIRE_VALVE_LONG", &VideoCommon::AcquireValveLongSwitch,
        [] { return VideoCommon::g_acquire_stats.valve_put_off.load(std::memory_order_relaxed); }},
    // The front, which goes on while the switches flip: each macro call decides for itself, and
    // both ways leave the same state.
    VideoCommon::AbCycle::Switch{
        "EDEN_NX2_MACRO_DIRECT", &VideoCommon::FrontMacros::DirectSwitch,
        [] { return VideoCommon::FrontMacros::g_direct_calls.load(std::memory_order_relaxed); }},
    // The present thread and the guest's vsync timer, which go on while the switches flip: each
    // start decides for itself. Only with FPS Unlock and VSync Fifo.
    VideoCommon::AbCycle::Switch{
        "EDEN_NX2_TIMER_START", &VideoCore::HostVsync::TimerStartSwitch,
        [] { return VideoCore::HostVsync::g_timer_starts.load(std::memory_order_relaxed); }},
    // The back and GPURender, each time they could wake the front, which goes on while the switches
    // flip: a wake-up left out is one after which the front would have slept again.
    VideoCommon::AbCycle::Switch{
        "EDEN_NX2_FRONT_WAKE_DUE", &VideoCommon::FrontWakeDueSwitch,
        [] { return VideoCommon::g_front_wakes_spared.load(std::memory_order_relaxed); }},
    // The front, each time before it sleeps.
    VideoCommon::AbCycle::Switch{
        "EDEN_NX2_FRONT_WAKE_ONCE", &VideoCommon::FrontWakeOnceSwitch,
        [] { return VideoCommon::g_front_sleeps_spared.load(std::memory_order_relaxed); },
        "EDEN_NX2_FRONT_WAKE_DUE"},
    // Back. Where each bind's bytes go, which it tells GPURender per bind. What it kept for
    // BACK_UNIFORM_KEEP goes stale meanwhile: SwitchKeeps::uniforms.
    VideoCommon::AbCycle::Switch{
        "EDEN_NX2_BACK_STREAM_UNIFORMS", &VideoCommon::BackDrawCosts::BackStreamUniformsSwitch,
        [] { return VideoCommon::BackDrawCosts::g_counts.uniforms_streamed; }},
    // GPURender. A count nothing reads for those draws.
    VideoCommon::AbCycle::Switch{"EDEN_NX2_UNLENT_FEWER_FENCES", &UnlentFewerFencesSwitch,
                                 [] { return g_unlent_draw_costs.set_counts_left_out; }},
    // GPURender. Each report decides where its operation finds what it needs, and the copies come
    // out the same.
    VideoCommon::AbCycle::Switch{
        "EDEN_NX2_LEAN_REPORTS", &VideoCommon::LeanReportsSwitch,
        [] { return VideoCommon::g_lean_reports.load(std::memory_order_relaxed); }},
    // They only make it slower: for a plan that names them.
    delay_switch<VideoCommon::DelayProbe::Place::Back>,
    delay_switch<VideoCommon::DelayProbe::Place::Render>,
    delay_switch<VideoCommon::DelayProbe::Place::Front>,
    delay_switch<VideoCommon::DelayProbe::Place::Drains>,
    delay_switch<VideoCommon::DelayProbe::Place::Lists>,
    delay_switch<VideoCommon::DelayProbe::Place::Releases>,
    delay_switch<VideoCommon::DelayProbe::Place::Reads>,
    delay_switch<VideoCommon::DelayProbe::Place::Gpu>,
};
static_assert(ab_switches.size() <= 32);

inline constexpr std::array ab_launch_only{
    VideoCommon::AbCycle::LaunchOnly{"EDEN_NX2_SUBMIT_THREAD",
                                     "its thread and queue are made with the scheduler"},
    VideoCommon::AbCycle::LaunchOnly{"EDEN_NX2_RADV_DCC",
                                     "it decides how images are created, and they stay that way"},
    VideoCommon::AbCycle::LaunchOnly{"EDEN_NX2_ACQUIRE_STREAM",
                                     "a release it kept in order, and one it did not, can meet on "
                                     "one word when it changes: a channel could wait for good"},
};

/// EDEN_NX2_AB_CYCLE=1. Grouped by what they save, so that each gets enough slices in one run: in
/// 9 minutes about +/-1.2% each for four settings, +/-1.5% for six. KEEP_GPU_PINS, PIN_BACK_ONLY
/// and the READBACK switches are for a plan that names them: measured in Ocarina of Time on a Steam
/// Machine, they made it slower or changed nothing. "mesh" does nothing unless Mesh shaders is
/// Compute Fallback.
inline constexpr const char* default_ab_plan =
    "mesh: UNLENT_MESH_EMULATION, work: ZPASS_KEEPS + BACK_UNIFORM_KEEP + UPLOAD_RUNS, "
    "macros: MACRO_DIRECT, valve: ACQUIRE_VALVE_LONG, "
    "all: UNLENT_MESH_EMULATION + ZPASS_KEEPS + BACK_UNIFORM_KEEP + UPLOAD_RUNS + "
    "UNLENT_IMAGES_ACROSS_FRAMES + UNLENT_INPUT_DEDUP + UNLENT_DYNAMIC_SKIP + MACRO_DIRECT";

/// EDEN_NX2_AB_CYCLE=render: what takes work off GPURender (measured there, a ms added to it costs
/// the frame about a ms).
inline constexpr const char* render_ab_plan =
    "wake: FRONT_WAKE_DUE, stream: BACK_STREAM_UNIFORMS, fences: UNLENT_FEWER_FENCES, "
    "reports: LEAN_REPORTS, walks: UNLENT_INPUT_DEDUP + UNLENT_DYNAMIC_SKIP, "
    "all: FRONT_WAKE_DUE + UNLENT_FEWER_FENCES + LEAN_REPORTS + "
    "UNLENT_INPUT_DEDUP + UNLENT_DYNAMIC_SKIP";

/// EDEN_NX2_AB_CYCLE=render2: more work off GPURender. The baseline has the first round on, and what
/// was measured to help before it, but not BACK_STREAM_UNIFORMS: it gave GPUBack 1.5 ms a frame,
/// and everything together was slower with it than FRONT_WAKE_DUE alone.
inline constexpr const char* render2_ab_plan =
    "base: UNLENT_MESH_EMULATION + ZPASS_KEEPS + BACK_UNIFORM_KEEP + UPLOAD_RUNS + "
    "FRONT_WAKE_DUE + UNLENT_FEWER_FENCES + LEAN_REPORTS + "
    "UNLENT_INPUT_DEDUP + UNLENT_DYNAMIC_SKIP, "
    "images: UNLENT_IMAGES_BY_VIEW, input: BACK_VERTEX_INPUT, handles: BACK_HANDLES, "
    "once: FRONT_WAKE_ONCE, "
    "all: UNLENT_IMAGES_BY_VIEW + BACK_VERTEX_INPUT + BACK_HANDLES + FRONT_WAKE_ONCE";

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
