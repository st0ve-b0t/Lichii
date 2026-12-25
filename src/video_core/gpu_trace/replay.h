// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <filesystem>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "common/common_types.h"

namespace Core {
class System;
}

namespace VideoCommon::GpuTrace {

/// When the replay does what the guest did.
enum class Pace {
    /// One thing at a time: each write and present waits for the GPU threads. For frames.
    Ordered,
    /// As fast as it goes, at most ReplayOptions::in_flight presents ahead.
    Free,
    /// Free, and behind the waits and reads of GPU results the guest's threads made.
    Guest,
    /// Guest, and as long after each wait as the guest took then.
    Timed,
    /// Guest, and never earlier in the GPU's progress than it was recorded. No write can come too
    /// early, but the GPU runs with less work ahead of it than in the game.
    Strict,
};

[[nodiscard]] std::optional<Pace> ParsePace(std::string_view name);
[[nodiscard]] std::string_view PaceName(Pace pace);

struct ReplayOptions {
    std::filesystem::path trace;
    /// Gets frame-NNNN.png per present and frames.json.
    std::filesystem::path out;
    /// Stop after this many presents, 0 for all.
    u32 max_frames = 0;
    /// Records a new trace of this replay from present record_from on, for record_presents
    /// presents (0: to the end). A replay of it must give the same frames.
    std::filesystem::path record;
    u32 record_from = 0;
    u32 record_presents = 0;
    bool record_guest_order = false;

    /// Unset: Ordered, or with `bench` Guest, or Free if the trace is not in guest order.
    std::optional<Pace> pace;
    /// Presents the guest may be ahead of the composited ones.
    u32 in_flight = 2;
    /// Times the frames after `warmup` and writes no pictures.
    bool bench = false;
    u32 warmup = 60;
    /// No host GPU and no GPU split: only the front's work. GPU results are missing.
    bool null_renderer = false;
    /// Uncompressed bytes of the trace read ahead of the replay.
    u64 read_ahead = u64{1} << 30;
    /// Renderer settings by name, over the recorded ones.
    std::vector<std::pair<std::string, std::string>> settings;

    /// Tests: called once the System is up, before the snapshot's memory is loaded.
    std::function<void(Core::System&)> on_system_up;
};

/// Replays a GPU trace without a window: restores the snapshot, feeds the recorded records
/// through the GPU in order and captures every present. `system` must not be initialized; the
/// replay initializes it from the trace and shuts it down. See docs/nx2/gpu-trace.md.
[[nodiscard]] bool Replay(Core::System& system, const ReplayOptions& options, std::string& error);

} // namespace VideoCommon::GpuTrace
