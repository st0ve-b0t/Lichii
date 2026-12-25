// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "common/common_types.h"
#include "video_core/renderer_vulkan/line_rasterization.h"

using Vulkan::ChooseLineRasterization;
using Vulkan::LineRasterizationSupport;

TEST_CASE("Line rasterization asks only for what the device advertises",
          "[video_core][vulkan][line_rasterization]") {
    for (u32 bits = 0; bits < 32; ++bits) {
        const LineRasterizationSupport support{
            .rectangular = (bits & 1) != 0,
            .smooth = (bits & 2) != 0,
            .stippled_rectangular = (bits & 4) != 0,
            .stippled_smooth = (bits & 8) != 0,
            .strict_lines = (bits & 16) != 0,
        };
        for (const bool smooth : {false, true}) {
            for (const bool stipple : {false, true}) {
                INFO("features " << bits << " smooth " << smooth << " stipple " << stipple);
                const auto line = ChooseLineRasterization(support, smooth, stipple);
                bool may_stipple{};
                switch (line.mode) {
                case VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_EXT:
                    CHECK(support.smooth);
                    CHECK(smooth);
                    may_stipple = support.stippled_smooth;
                    break;
                case VK_LINE_RASTERIZATION_MODE_RECTANGULAR_EXT:
                    CHECK(support.rectangular);
                    CHECK_FALSE((smooth && support.smooth));
                    may_stipple = support.stippled_rectangular;
                    break;
                default:
                    CHECK(line.mode == VK_LINE_RASTERIZATION_MODE_DEFAULT_EXT);
                    CHECK_FALSE(support.rectangular);
                    CHECK_FALSE((smooth && support.smooth));
                    may_stipple = support.stippled_rectangular && support.strict_lines;
                    break;
                }
                CHECK(line.stipple == (stipple && may_stipple));
            }
        }
    }
}

TEST_CASE("Line stippling is a dynamic state only where smooth lines can be stippled too",
          "[video_core][vulkan][line_rasterization]") {
    using Vulkan::AllowsDynamicLineStipple;
    const LineRasterizationSupport all{
        .rectangular = true,
        .smooth = true,
        .stippled_rectangular = true,
        .stippled_smooth = true,
        .strict_lines = true,
    };
    CHECK(AllowsDynamicLineStipple(all));
    auto support = all;
    support.stippled_smooth = false;
    CHECK_FALSE(AllowsDynamicLineStipple(support));
    support.smooth = false;
    CHECK(AllowsDynamicLineStipple(support));
    support.stippled_rectangular = false;
    CHECK_FALSE(AllowsDynamicLineStipple(support));
}
