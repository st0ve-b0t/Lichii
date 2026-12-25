// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#include <array>
#include <cstdlib>
#include <fstream>
#include <string>
#include <string_view>
#include <utility>

#include <fmt/ranges.h>

#include "common/common_types.h"
#include "common/logging.h"
#include "video_core/renderer_vulkan/pipeline_statistics.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

using namespace std::string_view_literals;

static u64 GetUint64(const VkPipelineExecutableStatisticKHR& statistic) {
    switch (statistic.format) {
    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
        return static_cast<u64>(statistic.value.i64);
    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
        return statistic.value.u64;
    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR:
        return static_cast<u64>(statistic.value.f64);
    default:
        return 0;
    }
}

namespace {

const std::string& ShaderStatsPath() {
    static const std::string path = [] {
        const char* const value = std::getenv("EDEN_NX2_SHADER_STATS");
        return std::string{value ? value : ""};
    }();
    return path;
}

std::string StatisticText(const VkPipelineExecutableStatisticKHR& statistic) {
    switch (statistic.format) {
    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR:
        return statistic.value.b32 ? "1" : "0";
    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_INT64_KHR:
        return fmt::format("{}", statistic.value.i64);
    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_UINT64_KHR:
        return fmt::format("{}", statistic.value.u64);
    case VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR:
        return fmt::format("{}", statistic.value.f64);
    default:
        return "?";
    }
}

/// The guest shaders of an executable: more than one when the driver merged stages.
std::string StageHashes(VkShaderStageFlags stages, std::span<const u64> hashes) {
    if (hashes.size() == 1) {
        return fmt::format("{:016x}", hashes[0]);
    }
    // Index in the pipeline key. Task and mesh shaders get no hash here, only the pipeline's.
    static constexpr std::array<std::pair<VkShaderStageFlagBits, size_t>, 5> SLOTS{{
        {VK_SHADER_STAGE_VERTEX_BIT, 1},
        {VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT, 2},
        {VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT, 3},
        {VK_SHADER_STAGE_GEOMETRY_BIT, 4},
        {VK_SHADER_STAGE_FRAGMENT_BIT, 5},
    }};
    std::string text;
    for (const auto& [stage, slot] : SLOTS) {
        if ((stages & stage) != 0 && slot < hashes.size() && hashes[slot] != 0) {
            text += fmt::format("{}{:016x}", text.empty() ? "" : "+", hashes[slot]);
        }
    }
    return text.empty() ? "-" : text;
}

} // namespace

bool ShaderStatsEnabled() {
    return !ShaderStatsPath().empty();
}

void WriteShaderStats(const Device& device, VkPipeline pipeline, u64 pipeline_hash,
                      std::span<const u64> stage_hashes) {
    if (!ShaderStatsEnabled() || !device.IsKhrPipelineExecutablePropertiesEnabled()) {
        return;
    }
    std::string lines;
    const auto properties{device.GetLogical().GetPipelineExecutablePropertiesKHR(pipeline)};
    for (u32 index = 0; index < static_cast<u32>(properties.size()); ++index) {
        const auto statistics{
            device.GetLogical().GetPipelineExecutableStatisticsKHR(pipeline, index)};
        if (statistics.empty()) {
            continue;
        }
        const VkPipelineExecutablePropertiesKHR& executable{properties[index]};
        lines += fmt::format("{}\t{:016x}\t{}\t{}\t{}",
                             stage_hashes.size() == 1 ? "compute" : "graphics", pipeline_hash,
                             StageHashes(executable.stages, stage_hashes), executable.name,
                             executable.subgroupSize);
        for (const auto& statistic : statistics) {
            lines += fmt::format("\t{}={}", statistic.name, StatisticText(statistic));
        }
        lines += '\n';
    }
    static std::mutex file_mutex;
    std::scoped_lock lock{file_mutex};
    static std::ofstream file{ShaderStatsPath(), std::ios::trunc};
    file << lines << std::flush;
}

PipelineStatistics::PipelineStatistics(const Device& device_) {}

void PipelineStatistics::Collect(const Device& device, VkPipeline pipeline) {
    const std::vector properties{device.GetLogical().GetPipelineExecutablePropertiesKHR(pipeline)};
    const u32 num_executables{static_cast<u32>(properties.size())};
    for (u32 executable = 0; executable < num_executables; ++executable) {
        const auto statistics{device.GetLogical().GetPipelineExecutableStatisticsKHR(pipeline, executable)};
        if (statistics.empty()) {
            continue;
        }
        Stats stage_stats;
        for (const auto& statistic : statistics) {
            const char* const name{statistic.name};
            if (name == "Binary Size"sv || name == "Code size"sv || name == "Instruction Count"sv) {
                stage_stats.code_size = GetUint64(statistic);
            } else if (name == "Register Count"sv) {
                stage_stats.register_count = GetUint64(statistic);
            } else if (name == "SGPRs"sv || name == "numUsedSgprs"sv) {
                stage_stats.sgpr_count = GetUint64(statistic);
            } else if (name == "VGPRs"sv || name == "numUsedVgprs"sv) {
                stage_stats.vgpr_count = GetUint64(statistic);
            } else if (name == "Branches"sv) {
                stage_stats.branches_count = GetUint64(statistic);
            } else if (name == "Basic Block Count"sv) {
                stage_stats.basic_block_count = GetUint64(statistic);
            }
        }
        std::scoped_lock lock{mutex};
        collected_stats.push_back(stage_stats);
    }
}

void PipelineStatistics::Report() const {
    double num{};
    Stats total;
    {
        std::scoped_lock lock{mutex};
        for (const Stats& stats : collected_stats) {
            total.code_size += stats.code_size;
            total.register_count += stats.register_count;
            total.sgpr_count += stats.sgpr_count;
            total.vgpr_count += stats.vgpr_count;
            total.branches_count += stats.branches_count;
            total.basic_block_count += stats.basic_block_count;
        }
        num = static_cast<double>(collected_stats.size());
    }
    std::string report;
    const auto add = [&](const char* fmt, u64 value) {
        if (value > 0) {
            report += fmt::format(fmt::runtime(fmt), static_cast<double>(value) / num);
        }
    };
    add("Code size:      {:9.03f}\n", total.code_size);
    add("Register count: {:9.03f}\n", total.register_count);
    add("SGPRs:          {:9.03f}\n", total.sgpr_count);
    add("VGPRs:          {:9.03f}\n", total.vgpr_count);
    add("Branches count: {:9.03f}\n", total.branches_count);
    add("Basic blocks:   {:9.03f}\n", total.basic_block_count);

    LOG_INFO(Render_Vulkan,
             "\nAverage pipeline statistics\n"
             "==========================================\n"
             "{}\n",
             report);
}

} // namespace Vulkan
