// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <mutex>
#include <span>
#include <vector>

#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;

/// EDEN_NX2_SHADER_STATS=<file>: the driver's compile statistics of every pipeline built, one
/// tab-separated line per shader: hashes, the driver's stage names and numbers, no game code.
[[nodiscard]] bool ShaderStatsEnabled();

/// Appends the lines of a pipeline built with VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR.
/// stage_hashes are the guest shaders' hashes: one for a compute pipeline, else the pipeline
/// key's (VertexA, VertexB, TessControl, TessEval, Geometry, Fragment).
void WriteShaderStats(const Device& device, VkPipeline pipeline, u64 pipeline_hash,
                      std::span<const u64> stage_hashes);

class PipelineStatistics {
public:
    explicit PipelineStatistics(const Device& device_);
    void Collect(const Device& device, VkPipeline pipeline);
    void Report() const;

private:
    struct Stats {
        u64 code_size{};
        u64 register_count{};
        u64 sgpr_count{};
        u64 vgpr_count{};
        u64 branches_count{};
        u64 basic_block_count{};
    };
    mutable std::mutex mutex;
    std::vector<Stats> collected_stats;
};

} // namespace Vulkan
