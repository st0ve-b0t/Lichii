// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <string>

#include <fmt/format.h>

#include "common/common_types.h"

namespace VideoCommon::DrawGroups {

/// What can keep a draw from being handled together with the one before it, in the order in which
/// the first one is named.
enum class Reason : u8 {
    Pipeline,
    Targets,
    Textures, ///< other texture or image handles, or handles GPURender reads itself
    Buffers,  ///< vertex or index buffers
    Uniforms, ///< uniform contents uploaded, or another uniform or storage buffer bound
    Dynamic,  ///< any other state GPURender records
    Report,   ///< a Z-pass reset or report in between
    Barrier,  ///< a barrier, wait for idle or fence in between
    Other,    ///< another packet to GPURender in between
    Count,
};
inline constexpr size_t NumReasons = static_cast<size_t>(Reason::Count);
inline constexpr std::array<const char*, NumReasons> reason_names{
    "pipeline", "targets", "textures", "buffers", "uniforms",
    "dynamic",  "report",  "barrier",  "other"};

[[nodiscard]] constexpr u32 Bit(Reason reason) {
    return 1U << static_cast<u32>(reason);
}

/// Counts runs of draws (EDEN_NX2_DRAW_GROUP_COUNT=1). One thread.
class Counter {
public:
    /// Reasons taken as solved, for the runs that would be left.
    struct Case {
        const char* name;
        u32 solved;
    };
    static constexpr u32 Reports = Bit(Reason::Report);
    static constexpr u32 Data = Reports | Bit(Reason::Uniforms);
    static constexpr u32 Bound = Data | Bit(Reason::Textures) | Bit(Reason::Buffers);
    static constexpr std::array cases{
        Case{"as it is", 0},
        Case{"pipeline", Bit(Reason::Pipeline)},
        Case{"targets", Bit(Reason::Targets)},
        Case{"textures", Bit(Reason::Textures)},
        Case{"buffers", Bit(Reason::Buffers)},
        Case{"uniforms", Bit(Reason::Uniforms)},
        Case{"dynamic", Bit(Reason::Dynamic)},
        Case{"report", Reports},
        Case{"barrier", Bit(Reason::Barrier)},
        Case{"other", Bit(Reason::Other)},
        Case{"report + uniforms", Data},
        Case{"report + uniforms + textures + buffers", Bound},
        Case{"those + dynamic", Bound | Bit(Reason::Dynamic)},
        Case{"those + barrier + other",
             Bound | Bit(Reason::Dynamic) | Bit(Reason::Barrier) | Bit(Reason::Other)},
    };
    /// Runs of 1, 2, 3 to 4, 5 to 8, 9 to 16, and more draws.
    static constexpr size_t Buckets = 6;

    /// A draw that differs from the one before it by `reasons`.
    void Draw(u32 reasons) {
        ++draws;
        if (reasons == 0) {
            ++grouped;
        } else {
            ++first[static_cast<size_t>(std::countr_zero(reasons))];
            for (u32 bits = reasons; bits != 0; bits &= bits - 1) {
                ++any[static_cast<size_t>(std::countr_zero(bits))];
            }
        }
        for (size_t at = 0; at < cases.size(); ++at) {
            if ((reasons & ~cases[at].solved) != 0) {
                End(at);
            }
            ++open[at];
        }
    }

    [[nodiscard]] u64 Draws() const {
        return draws;
    }

    /// Ends the open runs, reports `frames` frames line by line, and starts over.
    template <typename Log>
    void Report(u64 frames, Log&& log) {
        for (size_t at = 0; at < cases.size(); ++at) {
            End(at);
        }
        const double per = frames != 0 ? 1.0 / static_cast<double>(frames) : 1.0;
        std::string line = fmt::format("{} frames, {:.1f} draws a frame, {:.1f} like the draw "
                                       "before | by first reason (and all with it):",
                                       frames, static_cast<double>(draws) * per,
                                       static_cast<double>(grouped) * per);
        for (size_t at = 0; at < NumReasons; ++at) {
            line += fmt::format(" {} {:.1f} ({:.1f}){}", reason_names[at],
                                static_cast<double>(first[at]) * per,
                                static_cast<double>(any[at]) * per,
                                at + 1 < NumReasons ? "," : "");
        }
        log(line);
        for (size_t at = 0; at < cases.size(); ++at) {
            const auto& of = runs[at];
            u64 total = 0;
            for (const u64 count : of) {
                total += count;
            }
            log(fmt::format("without {}: {:.1f} runs a frame, {:.2f} draws each | runs of 1: "
                            "{:.1f}, 2: {:.1f}, 3-4: {:.1f}, 5-8: {:.1f}, 9-16: {:.1f}, more: {:.1f}",
                            cases[at].solved == 0 ? "nothing" : cases[at].name,
                            static_cast<double>(total) * per,
                            total != 0 ? static_cast<double>(draws) / static_cast<double>(total)
                                       : 0.0,
                            static_cast<double>(of[0]) * per, static_cast<double>(of[1]) * per,
                            static_cast<double>(of[2]) * per, static_cast<double>(of[3]) * per,
                            static_cast<double>(of[4]) * per, static_cast<double>(of[5]) * per));
        }
        *this = {};
    }

    /// Runs per length bucket with case `at` solved. Open runs are not in it.
    [[nodiscard]] const std::array<u64, Buckets>& Runs(size_t at) const {
        return runs[at];
    }
    [[nodiscard]] u64 First(Reason reason) const {
        return first[static_cast<size_t>(reason)];
    }

private:
    void End(size_t at) {
        if (open[at] == 0) {
            return;
        }
        const size_t bucket = static_cast<size_t>(std::bit_width(open[at] - 1));
        ++runs[at][bucket < Buckets ? bucket : Buckets - 1];
        open[at] = 0;
    }

    u64 draws{};
    u64 grouped{};
    std::array<u64, NumReasons> first{};
    std::array<u64, NumReasons> any{};
    std::array<u64, cases.size()> open{};
    std::array<std::array<u64, Buckets>, cases.size()> runs{};
};

[[nodiscard]] inline bool CountEnabled() {
    static const bool on = [] {
        const char* const value = std::getenv("EDEN_NX2_DRAW_GROUP_COUNT");
        return value != nullptr && value[0] == '1';
    }();
    return on;
}

/// Frames presented, and whether EDEN_NX2_TIMED_TEST measures (always without it).
inline std::atomic<u64> g_frames{};
inline std::atomic<bool> g_measuring{true};

} // namespace VideoCommon::DrawGroups
