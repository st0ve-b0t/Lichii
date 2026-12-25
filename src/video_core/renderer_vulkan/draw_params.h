// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/common_types.h"
#include "video_core/engines/maxwell_3d.h"
#include "video_core/renderer_vulkan/quad_index_table.h"

namespace Vulkan {

struct DrawParams {
    u32 base_instance;
    u32 num_instances;
    u32 base_vertex;
    u32 num_vertices;
    u32 first_index;
    bool is_indexed;
};

[[nodiscard]] inline DrawParams MakeDrawParams(
    const Tegra::Engines::Maxwell3D::DrawManager::State& draw_state, u32 num_instances,
    bool is_indexed) {
    using Topology = Tegra::Engines::Maxwell3D::Regs::PrimitiveTopology;
    DrawParams params{
        .base_instance = draw_state.base_instance,
        .num_instances = num_instances,
        .base_vertex = is_indexed ? draw_state.base_index : draw_state.vertex_buffer.first,
        .num_vertices = is_indexed ? draw_state.index_buffer.count : draw_state.vertex_buffer.count,
        .first_index = is_indexed ? draw_state.index_buffer.first : 0,
        .is_indexed = is_indexed,
    };
    // 6 triangle vertices per quad, base vertex is part of the index
    // See BindQuadIndexBuffer for more details
    const bool is_strip = draw_state.topology == Topology::QuadStrip;
    if (is_strip || draw_state.topology == Topology::Quads) {
        const bool draws = is_indexed || QuadTableVertices(draw_state.vertex_buffer.first,
                                                           params.num_vertices, is_strip);
        params.num_vertices = draws ? QuadCount(params.num_vertices, is_strip) * 6 : 0;
        params.base_vertex = 0;
        params.is_indexed = true;
    }
    return params;
}

} // namespace Vulkan
