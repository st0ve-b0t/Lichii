// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <compare>
#include <cstdlib>
#include <functional>
#include <map>
#include <span>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "common/common_types.h"

// Not surface.h: it brings in NvResult, whose names X11 (through vulkan.h) defines as macros.
namespace VideoCore::Surface {
enum class PixelFormat : u32;
}

// EDEN_NX2_GPU_PASS_TABLE=1: the host GPU time of a frame by render pass and dispatch, averaged
// over the sampled frames of a 10 s window. The scheduler writes the timestamps, this adds them up.
namespace VideoCommon::GpuPassTable {

inline bool Enabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("EDEN_NX2_GPU_PASS_TABLE");
        return value != nullptr && std::string_view{value} == "1";
    }();
    return enabled;
}

enum class Kind : u8 {
    /// What one place in the code recorded outside the game's passes and dispatches: copies,
    /// barriers, emulated mesh dispatches, and the passes of the presentation.
    Between,
    RenderPass,
    Dispatch,
    /// From the last stamp of a submission to its end.
    SubmissionEnd,
};

/// A place in the code, or with line 0 what `file` says.
struct Site {
    std::string_view file;
    u32 line{};

    friend auto operator<=>(const Site&, const Site&) = default;
};
/// What runs before the first marker of a submission, after a pass and after a dispatch.
inline constexpr Site UploadsAhead{"uploads ahead of a submission", 0};
inline constexpr Site AfterPass{"barrier after a pass", 0};
inline constexpr Site AfterDispatch{"after a dispatch", 0};

/// `file` without its folders. __FILE__ is static, so the view lasts.
constexpr Site SiteOf(std::string_view file, u32 line) {
    if (const auto slash = file.find_last_of("/\\"); slash != std::string_view::npos) {
        file.remove_prefix(slash + 1);
    }
    return {file, line};
}

/// PixelFormat::Invalid (checked in vk_scheduler.cpp).
inline constexpr auto NoFormat = VideoCore::Surface::PixelFormat{255};

/// What makes two passes or dispatches one row.
struct Key {
    static constexpr std::array<VideoCore::Surface::PixelFormat, 8> NoColors = [] {
        std::array<VideoCore::Surface::PixelFormat, 8> formats{};
        formats.fill(NoFormat);
        return formats;
    }();

    Kind kind{Kind::Between};
    u32 width{}; ///< Render area, or the dispatch grid (0 when indirect)
    u32 height{};
    u32 depth{};
    u64 shader{}; ///< Dispatches only
    std::array<VideoCore::Surface::PixelFormat, 8> color_formats{NoColors};
    VideoCore::Surface::PixelFormat depth_format{NoFormat};
    u32 samples{1};
    u32 color_clear_mask{};
    u32 color_discard_mask{};
    bool depth_clear{};
    bool depth_discard{};
    Site site{}; ///< Between only

    [[nodiscard]] auto Tie() const {
        return std::tie(kind, width, height, depth, shader, color_formats, depth_format, samples,
                        color_clear_mask, color_discard_mask, depth_clear, depth_discard, site);
    }
    friend bool operator<(const Key& lhs, const Key& rhs) {
        return lhs.Tie() < rhs.Tie();
    }
    friend bool operator==(const Key& lhs, const Key& rhs) {
        return lhs.Tie() == rhs.Tie();
    }
};

/// A timestamp written when the work `key` names was done.
struct Stamp {
    Key key;
    u32 submission{};
    u32 draws{};
    u64 ticks{}; ///< After the frame's first submission started
    Site ended_by{}; ///< Render passes only: what could not run in it
};

struct Row {
    double ms{};
    u64 count{};
    u64 draws{};
    std::map<Site, u64> ended_by{};

    /// The places that ended it most often first.
    [[nodiscard]] std::vector<std::pair<Site, u64>> EndedBy() const {
        std::vector<std::pair<Site, u64>> sorted(ended_by.begin(), ended_by.end());
        std::ranges::stable_sort(sorted, std::greater{}, &std::pair<Site, u64>::second);
        return sorted;
    }
};

class Table {
public:
    /// Adds a frame: its stamps in recording order and each submission's start and end, all in
    /// ticks after the first submission started. A submission can start on the GPU's front end
    /// while the one before it still runs, so its time counts from the later of the two.
    void AddFrame(std::span<const Stamp> stamps, std::span<const std::pair<u64, u64>> submissions,
                  double ms_per_tick) {
        size_t next = 0;
        u64 previous = 0;
        for (u32 submission = 0; submission < submissions.size(); ++submission) {
            previous = std::max(previous, submissions[submission].first);
            for (; next < stamps.size() && stamps[next].submission <= submission; ++next) {
                const Stamp& stamp = stamps[next];
                Row& row = Add(stamp.key, stamp.draws, previous, stamp.ticks, ms_per_tick);
                if (stamp.key.kind == Kind::RenderPass) {
                    ++row.ended_by[stamp.ended_by];
                }
                previous = std::max(previous, stamp.ticks);
            }
            const u64 end = submissions[submission].second;
            Add(Key{.kind = Kind::SubmissionEnd}, 0, previous, end, ms_per_tick);
            previous = std::max(previous, end);
        }
        ++frames;
    }

    [[nodiscard]] u32 Frames() const {
        return frames;
    }

    [[nodiscard]] double TotalMs() const {
        double total{};
        for (const auto& [key, row] : rows) {
            total += row.ms;
        }
        return total;
    }

    /// Every row, the most expensive first.
    [[nodiscard]] std::vector<std::pair<Key, Row>> Sorted() const {
        std::vector<std::pair<Key, Row>> sorted(rows.begin(), rows.end());
        std::ranges::stable_sort(sorted, [](const auto& lhs, const auto& rhs) {
            return lhs.second.ms > rhs.second.ms;
        });
        return sorted;
    }

    void Clear() {
        rows.clear();
        frames = 0;
    }

private:
    Row& Add(const Key& key, u32 draws, u64 begin, u64 end, double ms_per_tick) {
        Row& row = rows[key];
        row.ms += end > begin ? static_cast<double>(end - begin) * ms_per_tick : 0.0;
        row.draws += draws;
        ++row.count;
        return row;
    }

    std::map<Key, Row> rows;
    u32 frames{};
};

} // namespace VideoCommon::GpuPassTable
