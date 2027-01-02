// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <chrono>
#include <cstddef>

#include "common/common_types.h"
#include "common/game_ids.h"

namespace Vulkan {

/// Whether a draw exists for the data it writes: without a rasterizer it makes no pixels, and
/// transform feedback fills a buffer. Other draws that also write storage or images stay under the
/// policy below, as they may be ordinary draws of a game that does so all the time. So do draws
/// that count samples: Ocarina of Time has the counter on for every draw.
constexpr bool DrawExistsForItsData(bool rasterize_enabled, bool transform_feedback) {
    return !rasterize_enabled || transform_feedback;
}

/// Whether a draw whose graphics pipeline is still building may be skipped (asynchronous
/// shaders) instead of waiting for the build.
/// Native draws without depth always wait because they may populate persistent textures.
/// @param native         The draw comes from a Switch 2 (native Turing macro) program.
/// @param depth_enabled  The depth test is on for the draw. For a native draw also: it writes color
///                       only into render targets first written in an earlier frame.
/// @param index_count    Index count of the draw.
/// @param vertex_count   Vertex count of the draw.
/// @param discard_native Allow skipping depth-tested native draws (EDEN_NX2_ASYNC_DISCARD=1).
/// @param data_draw      DrawExistsForItsData: skipping it loses data for the session, not one
///                       frame's color.
/// @return True when the draw may be skipped.
constexpr bool CanDiscardPendingDraw(bool native, bool depth_enabled, u32 index_count,
                                    u32 vertex_count, bool discard_native = false,
                                    bool data_draw = false) {
    if (data_draw) {
        return false;
    }
    // Native draws can produce persistent resources, even with depth enabled. They are only
    // skipped when the user opts in (EDEN_NX2_ASYNC_DISCARD=1), trading a possible missing
    // effect for no stall while a new pipeline builds.
    if (native) {
        // Eglantine #785 (7a940ca19d): Star Fox builds persistent font atlases with no
        // depth buffer and 30-672 vertices. Skipping a draw loses its glyph for the session.
        return discard_native && depth_enabled;
    }
    // Preserve the legacy async-shader heuristic.
    return depth_enabled || (index_count > 6 && vertex_count > 6);
}

/// Whether a draw writes color, and only into render targets first written in an earlier frame,
/// so skipping it leaves last frame's image rather than an unwritten one (Eglantine #874).
/// @param count       Color outputs of the draw (rt_control.count).
/// @param map         Render target index of a color output (rt_control.Map).
/// @param writes      Whether the draw writes color into a render target index.
/// @param has_history Whether a render target index was first written in an earlier frame.
template <typename Map, typename Writes, typename HasHistory>
constexpr bool ColorWritesHaveHistory(u32 count, Map&& map, Writes&& writes,
                                      HasHistory&& has_history) {
    bool writes_any = false;
    for (u32 i = 0; i < count; ++i) {
        const u32 rt_index = map(i);
        if (!writes(rt_index)) {
            continue;
        }
        if (!has_history(rt_index)) {
            return false;
        }
        writes_any = true;
    }
    return writes_any;
}

/// Whether a native mesh draw may follow the rule for vertex draws while its pipeline builds. This
/// holds for the compute fallback too: its buffers, dispatches and draw are made for one draw after
/// the pipeline lookup, so a skipped draw leaves nothing behind.
/// @param writes_storage The guest's programs write buffers or images (not the fallback's own).
/// @param counts_samples The draw only counts samples.
constexpr bool NativeMeshAllowsSkip(bool writes_storage, bool counts_samples) {
    return !writes_storage && !counts_samples;
}

/// How a native draw with an unbuilt pipeline is handled (the native_async_draws setting).
enum class NativePendingMode { Wait, Bounded, Skip };

/// What to do with a native draw whose pipeline is still building.
enum class NativeDrawAction {
    Wait,      ///< Use the pipeline; the draw waits for the build.
    WaitTimed, ///< Wait for the build up to the remaining budget, then skip if still unbuilt.
    Skip,      ///< Drop the draw.
};

/// @param mode           Wait, Bounded or Skip (EDEN_NX2_ASYNC_DISCARD=1 passes Skip).
/// @param can_discard    The legacy heuristic allows skipping this draw.
/// @param budget_left_us Microseconds left of this frame's wait budget.
constexpr NativeDrawAction DecideNativePending(NativePendingMode mode, bool can_discard,
                                               s64 budget_left_us) {
    // A draw the heuristic keeps must be waited for whatever the mode is.
    if (mode == NativePendingMode::Wait || !can_discard) {
        return NativeDrawAction::Wait;
    }
    if (mode == NativePendingMode::Skip || budget_left_us <= 0) {
        return NativeDrawAction::Skip;
    }
    return NativeDrawAction::WaitTimed;
}

/// Whether an unbuilt compute program must be waited for, even when its outputs hold earlier shader
/// results. Kirby Air Riders empties an emitter before another effect uses it. Without that, the
/// next effect gives the old blocks back with its own page count, and pages end up free twice.
/// @param program_id  Title the program belongs to.
/// @param shader_hash Hash of the compute program.
constexpr bool DispatchMustRun(u64 program_id, u64 shader_hash) {
    return program_id == Common::GameIds::KirbyAirRidersProgramId &&
           shader_hash == 0x7d63fb0c018396d9ULL;
}

/// Maximum time spent waiting on a single cold/unbuilt pipeline during a Bounded wait.
/// Fast GPL links (~0.17 ms) and tiny shaders finish well within 0.5 ms, while capping a single
/// cold miss at 0.5 ms prevents bursts of new shaders from stalling the GPU thread.
inline constexpr s64 MaxSinglePipelineWaitUs = 500;

/// Waits for a pending pipeline at most what is left of this frame's wait budget, and takes the
/// time spent from it.
/// @param budget_left_us Microseconds left of this frame's wait budget.
/// @param used_us        Adds the time spent, for the log.
/// @param wait_for       Waits up to the given time for the build; true once it is built.
/// @return True when the pipeline is built.
template <typename Clock = std::chrono::steady_clock, typename WaitFor>
bool WaitWithinBudget(s64& budget_left_us, s64& used_us, WaitFor&& wait_for) {
    if (budget_left_us <= 0) {
        return false;
    }
    const auto begin = Clock::now();
    const bool built = wait_for(std::chrono::microseconds{budget_left_us});
    const s64 spent =
        std::chrono::ceil<std::chrono::microseconds>(Clock::now() - begin).count();
    budget_left_us -= spent;
    used_us += spent;
    return built;
}

/// Like WaitWithinBudget, but also caps a single pipeline wait at `max_single_wait_us`.
template <typename Clock = std::chrono::steady_clock, typename WaitFor>
bool WaitWithinCappedBudget(s64& budget_left_us, s64& used_us, s64 max_single_wait_us,
                            WaitFor&& wait_for) {
    if (budget_left_us <= 0 || max_single_wait_us <= 0) {
        return false;
    }
    const s64 timeout_us = budget_left_us < max_single_wait_us ? budget_left_us : max_single_wait_us;
    const auto begin = Clock::now();
    const bool built = wait_for(std::chrono::microseconds{timeout_us});
    const s64 spent =
        std::chrono::ceil<std::chrono::microseconds>(Clock::now() - begin).count();
    budget_left_us -= spent;
    used_us += spent;
    return built;
}

} // namespace Vulkan
