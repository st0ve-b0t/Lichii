// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/common_types.h"
#include "common/game_presets.h"
#include "common/settings_enums.h"

namespace Tegra {

/// How much faster Boost and Overclock make Switch 2 GPU work look.
[[nodiscard]] constexpr u64 AmpereClockDivisor(Settings::GpuClock clock) {
    switch (clock) {
    case Settings::GpuClock::Boost:
        return 4;
    case Settings::GpuClock::Overclock:
        return 16;
    default:
        return 1;
    }
}

/// Switch 2 titles that keep the pre-nanosecond timestamps (GPU ticks divided by the clock setting,
/// the non-ampere path below). Mario Kart World sizes its dynamic resolution from GPU timestamps:
/// with nanoseconds the emulator's GPU latency reads as a nearly full frame budget, the resolution
/// changes every few frames, and each change recreates and re-uploads its render targets (~20 fps
/// instead of ~28-30 on an RX 6700S, 16x the texture cache image creations).
[[nodiscard]] constexpr bool UsesLegacyAmpereTimestamps(u64 program_id) {
    return program_id == Settings::MarioKartWorldProgramId;
}

/// How a Switch 2 title's report timestamps are made.
enum class AmpereTimestamps : s8 {
    Unknown = -1, ///< The application process does not exist yet.
    Calibrated,   ///< Nanoseconds kept within a frame of CPU time (ReadGpuTimestamp).
    Ticks,        ///< UsesLegacyAmpereTimestamps.
    Durations,    ///< Nanoseconds over the clock divisor throughout (ReadGpuDurationTimestamp).
};

/// Super Mario Party Jamboree sizes its 3D scene from its GPU timestamps, and a present falls just
/// before the last one of each frame. On Boost the calibrated clock catches up with CPU time at
/// that present, so the frame reads as 15.5 ms of GPU work where 11.8 ms passed, and the scene
/// flips between 2560x1440 and 1280x720 about twice a second. Kirby and the Forgotten Land is told
/// 15.3 ms where 11.4 ms passed, drops to 1280x720 while walking and stutters at each change.
[[nodiscard]] constexpr AmpereTimestamps AmpereTimestampsFor(u64 program_id) {
    if (UsesLegacyAmpereTimestamps(program_id)) {
        return AmpereTimestamps::Ticks;
    }
    return program_id == Settings::MarioPartyJamboreeNx2ProgramId ||
                   program_id == Settings::KirbyForgottenLandNx2ProgramId
               ? AmpereTimestamps::Durations
               : AmpereTimestamps::Calibrated;
}

/// The last present's CoreTiming time and the GPU clock latched with it, packed into one word so
/// both change together: a GPU Clocks change takes effect at the next present, never mid-frame.
struct AmpereAnchor {
    u64 bits{};

    [[nodiscard]] static constexpr AmpereAnchor At(u64 present_ns, Settings::GpuClock clock) {
        return {present_ns << 2 | static_cast<u64>(clock)};
    }
    [[nodiscard]] constexpr u64 PresentNs() const {
        return bits >> 2;
    }
    [[nodiscard]] constexpr Settings::GpuClock Clock() const {
        return static_cast<Settings::GpuClock>(bits & 3);
    }
};

/// Switch 2 titles read report timestamps as nanoseconds and calibrate them against CPU time, so
/// Boost and Overclock shrink only the time since the last present: GPU durations within a frame
/// look shorter, while a timestamp never runs ahead of the CPU clock and trails it by less than
/// the time since that present. Before the first present the clock is exact. Maxwell scales its
/// ticks by the current clock.
template <typename Timing>
[[nodiscard]] u64 ReadGpuTimestamp(const Timing& timing, bool ampere, Settings::GpuClock clock,
                                   AmpereAnchor anchor) {
    if (ampere) {
        const u64 now = static_cast<u64>(timing.GetGlobalTimeNs().count());
        const u64 present_ns = anchor.PresentNs();
        if (present_ns == 0 || now <= present_ns) {
            return now;
        }
        return present_ns + (now - present_ns) / AmpereClockDivisor(anchor.Clock());
    }
    const u64 ticks = timing.GetGPUTicks();
    switch (clock) {
    case Settings::GpuClock::Boost:
        return ticks / 256;
    case Settings::GpuClock::Overclock:
        return ticks / 512;
    default:
        return ticks;
    }
}

/// Nanoseconds that run slower by the clock divisor and never catch up with CPU time, so every span
/// is scaled alike, also across a present. Only for titles that don't compare them with CPU time.
template <typename Timing>
[[nodiscard]] u64 ReadGpuDurationTimestamp(const Timing& timing, Settings::GpuClock clock) {
    return static_cast<u64>(timing.GetGlobalTimeNs().count()) / AmpereClockDivisor(clock);
}

} // namespace Tegra
