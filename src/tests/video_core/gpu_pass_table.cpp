// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <utility>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include "video_core/gpu_pass_table.h"
#include "video_core/surface.h"

namespace {
using namespace VideoCommon::GpuPassTable;
using VideoCore::Surface::PixelFormat;
using Submission = std::pair<u64, u64>;

Key Pass(u32 width, bool clear = false) {
    Key key{.kind = Kind::RenderPass, .width = width, .height = 1440};
    key.color_formats[0] = PixelFormat::B10G11R11_FLOAT;
    key.color_clear_mask = clear ? 1 : 0;
    return key;
}

Row Find(const Table& table, const Key& key) {
    for (const auto& [row_key, row] : table.Sorted()) {
        if (row_key == key) {
            return row;
        }
    }
    return {};
}
} // namespace

TEST_CASE("GPU pass table splits a submission at its stamps", "[video_core][gpu_pass_table]") {
    Table table;
    const Key dispatch{.kind = Kind::Dispatch, .width = 8, .height = 8, .depth = 1, .shader = 7};
    const std::array stamps{
        Stamp{.key = {}, .ticks = 10},
        Stamp{.key = Pass(2560), .draws = 5, .ticks = 60},
        Stamp{.key = {}, .ticks = 65},
        Stamp{.key = dispatch, .ticks = 95},
    };
    const std::array submissions{Submission{0, 100}};
    table.AddFrame(stamps, submissions, 0.1);

    CHECK(table.Frames() == 1);
    CHECK(table.TotalMs() == Catch::Approx(10.0));
    CHECK(Find(table, Pass(2560)).ms == Catch::Approx(5.0));
    CHECK(Find(table, Pass(2560)).draws == 5);
    CHECK(Find(table, dispatch).ms == Catch::Approx(3.0));
    CHECK(Find(table, Key{}).ms == Catch::Approx(1.5));
    CHECK(Find(table, Key{}).count == 2);
    CHECK(Find(table, Key{.kind = Kind::SubmissionEnd}).ms == Catch::Approx(0.5));
    CHECK(table.Sorted().front().first == Pass(2560));
}

TEST_CASE("GPU pass table counts overlapping submissions once", "[video_core][gpu_pass_table]") {
    // The second submission's start is stamped while the first still runs; the third starts after
    // an idle gap, which is nobody's time.
    Table table;
    const std::array stamps{
        Stamp{.key = Pass(2560), .submission = 0, .ticks = 100},
        Stamp{.key = Pass(1280), .submission = 1, .ticks = 130},
        Stamp{.key = Pass(1280), .submission = 2, .ticks = 220},
    };
    const std::array submissions{Submission{0, 100}, Submission{20, 130}, Submission{200, 220}};
    table.AddFrame(stamps, submissions, 1.0);
    CHECK(Find(table, Pass(2560)).ms == Catch::Approx(100.0));
    CHECK(Find(table, Pass(1280)).ms == Catch::Approx(50.0));
    CHECK(table.TotalMs() == Catch::Approx(150.0));
}

TEST_CASE("GPU pass table keeps load ops apart and adds frames up", "[video_core][gpu_pass_table]") {
    Table table;
    const std::array stamps{
        Stamp{.key = Pass(2560, true), .draws = 1, .ticks = 10},
        Stamp{.key = Pass(2560, false), .draws = 2, .ticks = 30},
    };
    const std::array submissions{Submission{0, 30}};
    table.AddFrame(stamps, submissions, 1.0);
    table.AddFrame(stamps, submissions, 1.0);
    CHECK(table.Frames() == 2);
    CHECK(Find(table, Pass(2560, true)).ms == Catch::Approx(20.0));
    CHECK(Find(table, Pass(2560, false)).ms == Catch::Approx(40.0));
    CHECK(Find(table, Pass(2560, false)).draws == 4);
    table.Clear();
    CHECK(table.Frames() == 0);
    CHECK(table.Sorted().empty());
}

TEST_CASE("GPU pass table names what ended a pass and what ran between", "[video_core][gpu_pass_table]") {
    constexpr Site copy = SiteOf("src/video_core/vk_texture_cache.cpp", 3393);
    constexpr Site mesh = SiteOf("C:\\src\\vk_graphics_pipeline.cpp", 3883);
    STATIC_REQUIRE(copy == Site{"vk_texture_cache.cpp", 3393});
    STATIC_REQUIRE(mesh.file == "vk_graphics_pipeline.cpp");
    Table table;
    const std::array stamps{
        Stamp{.key = Pass(2560), .ticks = 10, .ended_by = copy},
        Stamp{.key = {.site = copy}, .ticks = 14},
        Stamp{.key = Pass(2560), .ticks = 20, .ended_by = mesh},
        Stamp{.key = {.site = mesh}, .ticks = 21},
        Stamp{.key = Pass(2560), .ticks = 30, .ended_by = mesh},
    };
    const std::array submissions{Submission{0, 30}};
    table.AddFrame(stamps, submissions, 1.0);
    const auto ends = Find(table, Pass(2560)).EndedBy();
    REQUIRE(ends.size() == 2);
    CHECK(ends[0] == std::pair{mesh, u64{2}});
    CHECK(ends[1] == std::pair{copy, u64{1}});
    CHECK(Find(table, Key{.site = copy}).ms == Catch::Approx(4.0));
    CHECK(Find(table, Key{.site = mesh}).ms == Catch::Approx(1.0));
    CHECK(Find(table, Key{.site = mesh}).ended_by.empty());
}
