// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <optional>

#include "common/common_types.h"

namespace Vulkan {

constexpr u64 MeshFallbackBufferLimit(u64 max_storage_buffer_range) {
    return (std::min)(u64{1} << 30, max_storage_buffer_range);
}

constexpr u32 MeshFallbackGroupsPerChunk(u64 buffer_limit, u64 bytes_per_group) {
    return static_cast<u32>(buffer_limit / (std::max)(bytes_per_group, u64{sizeof(u32)}));
}

/// How a draw's task or mesh workgroups are split over the fallback's buffers.
struct MeshFallbackPlan {
    u32 groups_per_chunk;
    u64 args_stride; ///< Between the chunks' indirect arguments
    u64 args_size;   ///< Of all of them
};

/// Nothing when the draw doesn't fit the device's buffers and can't be drawn. `group_bytes`: what
/// one workgroup writes, a task's payload or a mesh's block. `groups` is at least 1.
constexpr std::optional<MeshFallbackPlan> PlanMeshFallback(u64 buffer_limit, bool has_task,
                                                           u64 group_bytes, u64 args_bytes,
                                                           u64 alignment, u32 groups) {
    const u32 per_chunk = MeshFallbackGroupsPerChunk(buffer_limit, group_bytes);
    if (per_chunk == 0 || (has_task && buffer_limit < args_bytes)) {
        return std::nullopt;
    }
    const u64 align = (std::max)(alignment, u64{sizeof(u32)});
    const u64 stride = (args_bytes + align - 1) / align * align;
    const u64 size = u64{(groups - 1) / per_chunk} * stride + args_bytes;
    if (has_task && size > buffer_limit) {
        return std::nullopt;
    }
    return MeshFallbackPlan{per_chunk, stride, size};
}

} // namespace Vulkan
