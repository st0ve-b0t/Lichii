// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/mesh_fallback.h"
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

TEST_CASE("Compute fallback draws past the buffer limits are known before they are sent",
          "[video_core]") {
    using Vulkan::PlanMeshFallback;
    // Mesh only: split into chunks, whatever the arguments would take.
    constexpr auto mesh = PlanMeshFallback(1000, false, 100, 40, 64, 25);
    STATIC_REQUIRE(mesh.has_value());
    STATIC_REQUIRE(mesh->groups_per_chunk == 10);
    STATIC_REQUIRE_FALSE(PlanMeshFallback(1000, false, 1001, 40, 64, 1).has_value());
    // With tasks every chunk has arguments of its own: 3 chunks, 2 * 64 + 40 bytes.
    constexpr auto task = PlanMeshFallback(1000, true, 100, 40, 64, 25);
    STATIC_REQUIRE(task.has_value());
    STATIC_REQUIRE(task->args_stride == 64);
    STATIC_REQUIRE(task->args_size == 168);
    STATIC_REQUIRE_FALSE(PlanMeshFallback(39, true, 4, 40, 4, 1).has_value());
    STATIC_REQUIRE(PlanMeshFallback(1000, true, 1000, 40, 64, 16).has_value());
    STATIC_REQUIRE_FALSE(PlanMeshFallback(1000, true, 1000, 40, 64, 17).has_value());
}
