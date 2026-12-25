// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

// vulkan_core.h only: video_core/vulkan_common/vulkan.h pulls in Xlib on Linux, whose
// `#define Success 0` breaks headers included after this one.
#include <vulkan/vulkan_core.h>

namespace Vulkan {

/// What the device advertises of VK_EXT_line_rasterization, and strictLines, which the default
/// mode's stippling needs.
struct LineRasterizationSupport {
    bool rectangular{};
    bool smooth{};
    bool stippled_rectangular{};
    bool stippled_smooth{};
    bool strict_lines{};
};

/// A line rasterization mode and whether lines are stippled with it.
struct LineRasterization {
    VkLineRasterizationModeEXT mode;
    bool stipple;
};

/// The line rasterization of a pipeline that asks for `smooth` lines and `stipple`, using only what
/// `support` advertises: smooth lines when asked for, otherwise rectangular ones, otherwise the
/// default mode, which needs no feature (MoltenVK has the extension without rectangularLines).
[[nodiscard]] constexpr LineRasterization ChooseLineRasterization(
    const LineRasterizationSupport& support, bool smooth, bool stipple) {
    if (smooth && support.smooth) {
        return {VK_LINE_RASTERIZATION_MODE_RECTANGULAR_SMOOTH_EXT,
                stipple && support.stippled_smooth};
    }
    if (support.rectangular) {
        return {VK_LINE_RASTERIZATION_MODE_RECTANGULAR_EXT,
                stipple && support.stippled_rectangular};
    }
    return {VK_LINE_RASTERIZATION_MODE_DEFAULT_EXT,
            stipple && support.stippled_rectangular && support.strict_lines};
}

/// Whether stippling can be a dynamic state, which is set without regard to the line mode: both
/// smooth and other lines must allow it.
[[nodiscard]] constexpr bool AllowsDynamicLineStipple(const LineRasterizationSupport& support) {
    return ChooseLineRasterization(support, false, true).stipple &&
           ChooseLineRasterization(support, true, true).stipple;
}

} // namespace Vulkan
