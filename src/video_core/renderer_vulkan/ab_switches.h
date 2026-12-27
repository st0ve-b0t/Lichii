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
    // Back. The entries are kept up either way, and say themselves when they were last checked.
    VideoCommon::AbCycle::Switch{"EDEN_NX2_BANK_GUARD", &VideoCommon::BackDrawCosts::BankGuardSwitch,
                                 [] { return VideoCommon::BackDrawCosts::g_counts.banks_guarded; }},
    // Back. The plans are always there and keep nothing from draw to draw.
    VideoCommon::AbCycle::Switch{
        "EDEN_NX2_HANDLE_PLANS", &VideoCommon::BackDrawCosts::HandlePlansSwitch,
        [] { return VideoCommon::BackDrawCosts::g_counts.handles_planned; }},
    // Back. Only hints to the CPU.
    VideoCommon::AbCycle::Switch{
        "EDEN_NX2_BACK_PREFETCH", &VideoCommon::BackDrawCosts::BackPrefetchSwitch,
        [] { return VideoCommon::BackDrawCosts::g_counts.draws_prefetched; }},
    // Front. Read once a drain, and a drain that ended early leaves nothing behind but a count.
    VideoCommon::AbCycle::Switch{"EDEN_NX2_VALVE_YIELD", &VideoCommon::ValveYieldSwitch,
                                 [] {
                                     return VideoCommon::g_valve_yields.load(
                                         std::memory_order_relaxed);
                                 }},
    // GPURender. Pipelines fill their entries with it on or off, and check them whole at each hit.
    VideoCommon::AbCycle::Switch{"EDEN_NX2_UNLENT_IMAGES_ACROSS_FRAMES",
                                 &UnlentImagesAcrossFramesSwitch,
                                 [] { return g_unlent_draw_costs.image_hits_across_frames; }},
    // GPURender. Entries hold what either check needs, and both check them whole at each hit. Off
    // again, the entries past the first two of a bucket are still found, and replaced as the
    // oldest ones.
    VideoCommon::AbCycle::Switch{"EDEN_NX2_UNLENT_IMAGES_BY_VIEW", &UnlentImagesByViewSwitch,
                                 [] { return g_unlent_draw_costs.image_hits_by_view; }},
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
    // GPURender (or the back, while GPURender runs nothing). Asked for each emulated mesh draw, whose
    // dispatch and draw are recorded together. Slots left from before are never used.
    VideoCommon::AbCycle::Switch{"EDEN_NX2_MESH_HOIST", &MeshHoistSwitch,
                                 [] { return g_unlent_draw_costs.mesh_hoisted; }},
    // The same. A slot can hold dispatches of both kinds: each says which it is.
    VideoCommon::AbCycle::Switch{"EDEN_NX2_MESH_BATCH", &MeshBatchSwitch,
                                 [] { return g_unlent_draw_costs.mesh_batched; },
                                 "EDEN_NX2_MESH_HOIST"},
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
    // Back. Each post decides for itself, and GPURender reads from the packet whether it was joined.
    // Packets held back are sent by the next post either way.
    VideoCommon::AbCycle::Switch{"EDEN_NX2_DRAW_GROUPS", &VideoCommon::DrawGroupsSwitch,
                                 [] { return VideoCommon::g_draw_group_joins; }},
    // The fencing thread. The cleanup's operation asks when it runs, and marks what it leaves for
    // the fence manager, which frees it whatever the switch says by then.
    VideoCommon::AbCycle::Switch{
        "EDEN_NX2_LATE_CLEANUP", &VideoCommon::LateCleanupSwitch,
        [] { return VideoCommon::g_late_cleanups.load(std::memory_order_relaxed); }},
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
static_assert(ab_switches.size() <= 64);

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
/// Machine, they made it slower or changed nothing.
inline constexpr const char* default_ab_plan =
    "work: ZPASS_KEEPS + BACK_UNIFORM_KEEP + UPLOAD_RUNS, "
    "draws: UNLENT_IMAGES_ACROSS_FRAMES + UNLENT_INPUT_DEDUP + UNLENT_DYNAMIC_SKIP, "
    "all: ZPASS_KEEPS + BACK_UNIFORM_KEEP + UPLOAD_RUNS + "
    "UNLENT_IMAGES_ACROSS_FRAMES + UNLENT_INPUT_DEDUP + UNLENT_DYNAMIC_SKIP";

/// EDEN_NX2_AB_CYCLE=render: what takes work off GPURender (measured there, a ms added to it costs
/// the frame about a ms).
inline constexpr const char* render_ab_plan =
    "wake: FRONT_WAKE_DUE, stream: BACK_STREAM_UNIFORMS, fences: UNLENT_FEWER_FENCES, "
    "reports: LEAN_REPORTS, walks: UNLENT_INPUT_DEDUP + UNLENT_DYNAMIC_SKIP, "
    "all: FRONT_WAKE_DUE + BACK_STREAM_UNIFORMS + UNLENT_FEWER_FENCES + LEAN_REPORTS + "
    "UNLENT_INPUT_DEDUP + UNLENT_DYNAMIC_SKIP";

/// EDEN_NX2_AB_CYCLE=render2: more work off GPURender, on top of what the environment has on. The
/// first round should be: FRONT_WAKE_ONCE does nothing without FRONT_WAKE_DUE.
inline constexpr const char* render2_ab_plan =
    "images: UNLENT_IMAGES_BY_VIEW, input: BACK_VERTEX_INPUT, once: FRONT_WAKE_ONCE, "
    "all: UNLENT_IMAGES_BY_VIEW + BACK_VERTEX_INPUT + FRONT_WAKE_ONCE";

/// EDEN_NX2_AB_CYCLE=groups: the work between two draws handed to GPURender with the second one.
inline constexpr const char* groups_ab_plan = "groups: DRAW_GROUPS";

/// EDEN_NX2_AB_CYCLE=gpu: what takes work off the host GPU. Nothing unless Mesh shaders is
/// Compute Fallback. "batch" is both, as MESH_BATCH acts only with MESH_HOIST.
inline constexpr const char* gpu_ab_plan =
    "hoist: MESH_HOIST, batch: MESH_HOIST + MESH_BATCH";

/// EDEN_NX2_AB_CYCLE=short: a shorter way from the host GPU being done to the releases that waited
/// for it, on top of what the environment has on.
inline constexpr const char* short_ab_plan = "cleanup: LATE_CLEANUP";

/// EDEN_NX2_AB_CYCLE=resume: what lets a channel whose semaphore landed go on sooner, on top of
/// what the environment has on. One switch, so there is no "all".
inline constexpr const char* resume_ab_plan = "yield: VALVE_YIELD";

/// EDEN_NX2_AB_CYCLE=draw: what makes the back's half of a draw cheaper, on top of what the
/// environment has on.
inline constexpr const char* draw_ab_plan =
    "banks: BANK_GUARD, plans: HANDLE_PLANS, prefetch: BACK_PREFETCH, "
    "all: BANK_GUARD + HANDLE_PLANS + BACK_PREFETCH";

/// What the switches keep from draw to draw.
struct SwitchKeeps {
    VideoCommon::DeferredUniformKeep& uniforms;
    VideoCommon::RecordedVertexInput& vertex_input;
};

/// Turns on the switches in `on` (by index) and the others off, and drops what they keep. To be
/// called between draws where GPUBack is parked and GPURender played every packet sent to it
/// (GpuSplit::LendRender): a packet built for one setting must not be played with another.
inline void FlipSwitches(std::span<const VideoCommon::AbCycle::Switch> switches, u64 on,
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
