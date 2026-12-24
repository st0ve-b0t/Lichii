// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <functional>
#include <span>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "common/common_types.h"
#include "core/file_sys/vfs/vfs_types.h"

namespace Core {
class System;
}

namespace FileSys {
struct Patch;
}

/// What the emulator was doing when a bug report was made (docs/nx2/bug-bundle.md).
namespace Core::Nx2Debug {

/// Times are Common::Nx2Activity::NowNs, 0 for never.
struct Liveness {
    bool powered;
    bool paused;
    s64 now_ns;
    s64 session_start_ns;
    s64 last_present_ns;
    s64 last_load_step_ns;
};
/// "menu", "loading", "running", "paused" or "stuck": no frame for 5 s, or no first frame and no
/// step of the loading screen for 60 s.
[[nodiscard]] std::string_view ReportState(const Liveness& live);

/// Frames per second and the longest frame of each second up to now_ns, and every frame that took
/// over 50 ms. present_ns is sorted.
[[nodiscard]] nlohmann::json FrameHistory(std::span<const s64> present_ns, s64 now_ns);

/// How busy the host GPU was since begin_ns, in percent of each sampled frame's time, or
/// "not available" without samples (a driver without timestamps, or no frames).
[[nodiscard]] nlohmann::json GpuLoadReport(s64 begin_ns, s64 now_ns);

/// How long each game frame waited on its way to the display: the waits that ended between two
/// presents of the game, which are sorted. null for a frame without such a wait, and
/// "not available" when there was none at all.
[[nodiscard]] nlohmann::json DisplayWaitReport(std::span<const s64> presents_ns);

/// The files of every enabled mod: names relative to the mod's folder, and sizes. At most 2000 for
/// each mod and 10000 in all; "complete" is false for a mod that has more.
[[nodiscard]] nlohmann::json ModFilesReport(std::span<const FileSys::Patch> patches,
                                            const FileSys::VirtualDir& mods,
                                            const FileSys::VirtualDir& sd_card_mod);

/// Common::Nx2Activity as JSON: presents, GPU queue, running and finished work, audio and video.
/// Takes no emulator lock.
[[nodiscard]] nlohmann::json ActivityReport(s64 now_ns);

/// The current game's shaders that Lichii could not translate: hash, stage and reason, no code.
[[nodiscard]] nlohmann::json RefusedShadersReport();

/// The session's events, a line each.
[[nodiscard]] std::string EventsReport(s64 now_ns);

/// This process's and the host's memory.
[[nodiscard]] nlohmann::json HostMemoryReport();

/// Every guest thread with its state, what it waits for and its call stack. early gets the threads
/// without names and stacks. Waits for kernel locks, so it can hang in a stuck game.
[[nodiscard]] std::string GuestThreadsReport(System& system,
                                             const std::function<void(std::string)>& early);

} // namespace Core::Nx2Debug
