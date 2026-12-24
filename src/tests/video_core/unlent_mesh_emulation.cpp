// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/unlent_draw_costs.h"

TEST_CASE("Which task and mesh pipelines go unlent", "[video_core]") {
    using Vulkan::UnlendsMeshPipeline;
    STATIC_REQUIRE(UnlendsMeshPipeline(false, false, false, false));
    STATIC_REQUIRE(UnlendsMeshPipeline(true, false, true, false));
    STATIC_REQUIRE_FALSE(UnlendsMeshPipeline(true, false, false, true));
    // The compute fallback only by its own switch, also where the device runs mesh shaders.
    STATIC_REQUIRE_FALSE(UnlendsMeshPipeline(true, true, true, false));
    STATIC_REQUIRE(UnlendsMeshPipeline(true, true, false, true));
}
