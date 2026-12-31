// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <future>
#include <memory>
#include <span>
#include <string>

#include <boost/container/static_vector.hpp>

#include "common/scope_exit.h"
#include "common/thread_worker.h"
#include "video_core/renderer_vulkan/vk_pipeline_library.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

struct FastLinkedGraphicsPipeline {
    /// Cached libraries: [VertexInput (null for mesh), PreRasterization, Fragment, FragmentOutput].
    std::array<std::shared_ptr<const GplLibrary>, 4> libraries;
    vk::Pipeline pipeline;
};

namespace Detail {

[[nodiscard]] inline bool HasDynamicState(const VkPipelineDynamicStateCreateInfo* dynamic_ci,
                                          VkDynamicState state) noexcept {
    if (!dynamic_ci || !dynamic_ci->pDynamicStates) {
        return false;
    }
    const auto* begin = dynamic_ci->pDynamicStates;
    const auto* end = begin + dynamic_ci->dynamicStateCount;
    return std::find(begin, end, state) != end;
}

inline void HashDynamicStates(GplKeyWriter& writer,
                              const VkPipelineDynamicStateCreateInfo* dynamic_ci) {
    if (!dynamic_ci) {
        writer.Add(u32{0});
        return;
    }
    writer.Add(dynamic_ci->dynamicStateCount);
    for (u32 i = 0; i < dynamic_ci->dynamicStateCount; ++i) {
        writer.Add(dynamic_ci->pDynamicStates[i]);
    }
}

inline void HashStageCreateInfo(GplKeyWriter& writer, const VkPipelineShaderStageCreateInfo& stage,
                                const u128& spirv_hash) {
    writer.Add(stage.flags);
    writer.Add(stage.stage);
    writer.Add(spirv_hash);
    u32 required_subgroup_size{};
    for (const auto* next = static_cast<const VkBaseInStructure*>(stage.pNext); next != nullptr;
         next = next->pNext) {
        if (next->sType ==
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT) {
            const auto* sg =
                reinterpret_cast<const VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT*>(
                    next);
            required_subgroup_size = sg->requiredSubgroupSize;
        }
    }
    writer.Add(required_subgroup_size);
}

[[nodiscard]] inline std::string MakeVertexInputLibraryKey(
    const VkGraphicsPipelineCreateInfo& whole,
    const VkPipelineInputAssemblyStateCreateInfo& input_assembly) {
    GplKeyWriter writer;
    writer.Add(static_cast<u32>(GplPart::VertexInput));
    writer.Add(whole.flags);
    const bool dynamic_vi = HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_VERTEX_INPUT_EXT);
    const bool dynamic_stride =
        HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_VERTEX_INPUT_BINDING_STRIDE_EXT);
    writer.Add(dynamic_vi ? u8{1} : u8{0});
    if (!dynamic_vi && whole.pVertexInputState) {
        const auto& vi = *whole.pVertexInputState;
        writer.Add(vi.vertexBindingDescriptionCount);
        for (u32 i = 0; i < vi.vertexBindingDescriptionCount; ++i) {
            const auto& b = vi.pVertexBindingDescriptions[i];
            writer.Add(b.binding);
            writer.Add(dynamic_stride ? u32{0} : b.stride);
            writer.Add(b.inputRate);
        }
        writer.Add(vi.vertexAttributeDescriptionCount);
        for (u32 i = 0; i < vi.vertexAttributeDescriptionCount; ++i) {
            const auto& a = vi.pVertexAttributeDescriptions[i];
            writer.Add(a.location);
            writer.Add(a.binding);
            writer.Add(a.format);
            writer.Add(a.offset);
        }
        for (const auto* next = static_cast<const VkBaseInStructure*>(vi.pNext); next != nullptr;
             next = next->pNext) {
            writer.Add(next->sType);
            if (next->sType ==
                VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_EXT) {
                const auto* div =
                    reinterpret_cast<const VkPipelineVertexInputDivisorStateCreateInfoEXT*>(next);
                writer.Add(div->vertexBindingDivisorCount);
                for (u32 i = 0; i < div->vertexBindingDivisorCount; ++i) {
                    writer.Add(div->pVertexBindingDivisors[i].binding);
                    writer.Add(div->pVertexBindingDivisors[i].divisor);
                }
            }
        }
    }
    writer.Add(input_assembly.topology);
    writer.Add(input_assembly.primitiveRestartEnable);
    HashDynamicStates(writer, whole.pDynamicState);
    return writer.Data();
}

[[nodiscard]] inline std::string MakePreRasterLibraryKey(
    const VkGraphicsPipelineCreateInfo& whole, const VkPipelineRasterizationStateCreateInfo& raster,
    u32 pre_raster_stage_count, std::span<const u128> stage_spirv_hashes) {
    GplKeyWriter writer;
    writer.Add(static_cast<u32>(GplPart::PreRasterization));
    writer.Add(whole.flags);
    writer.Add(whole.layout);
    writer.Add(whole.renderPass);
    writer.Add(whole.subpass);
    writer.Add(pre_raster_stage_count);
    for (u32 i = 0; i < pre_raster_stage_count; ++i) {
        HashStageCreateInfo(writer, whole.pStages[i], stage_spirv_hashes[i]);
    }
    if (whole.pViewportState) {
        writer.Add(whole.pViewportState->viewportCount);
        writer.Add(whole.pViewportState->scissorCount);
        for (const auto* next = static_cast<const VkBaseInStructure*>(whole.pViewportState->pNext);
             next != nullptr; next = next->pNext) {
            writer.Add(next->sType);
            if (next->sType == VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_SWIZZLE_STATE_CREATE_INFO_NV) {
                const auto* sw =
                    reinterpret_cast<const VkPipelineViewportSwizzleStateCreateInfoNV*>(next);
                writer.Add(sw->viewportCount);
                for (u32 i = 0; i < sw->viewportCount; ++i) {
                    writer.Add(sw->pViewportSwizzles[i].x);
                    writer.Add(sw->pViewportSwizzles[i].y);
                    writer.Add(sw->pViewportSwizzles[i].z);
                    writer.Add(sw->pViewportSwizzles[i].w);
                }
            } else if (next->sType ==
                       VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT) {
                const auto* ndc =
                    reinterpret_cast<const VkPipelineViewportDepthClipControlCreateInfoEXT*>(next);
                writer.Add(ndc->negativeOneToOne);
            }
        }
    }
    writer.Add(raster.depthClampEnable);
    writer.Add(raster.rasterizerDiscardEnable);
    writer.Add(raster.polygonMode);
    writer.Add(raster.cullMode);
    writer.Add(raster.frontFace);
    writer.Add(raster.depthBiasEnable);
    writer.Add(raster.depthBiasConstantFactor);
    writer.Add(raster.depthBiasClamp);
    writer.Add(raster.depthBiasSlopeFactor);
    writer.Add(raster.lineWidth);
    const bool dynamic_conservative_mode =
        HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_CONSERVATIVE_RASTERIZATION_MODE_EXT);
    const bool dynamic_line_rasterization_mode =
        HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_LINE_RASTERIZATION_MODE_EXT);
    const bool dynamic_line_stipple_enable =
        HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_LINE_STIPPLE_ENABLE_EXT);
    const bool dynamic_line_stipple =
        HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_LINE_STIPPLE_EXT);
    for (const auto* next = static_cast<const VkBaseInStructure*>(raster.pNext); next != nullptr;
         next = next->pNext) {
        writer.Add(next->sType);
        if (next->sType == VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_EXT) {
            const auto* line =
                reinterpret_cast<const VkPipelineRasterizationLineStateCreateInfoEXT*>(next);
            writer.Add(dynamic_line_rasterization_mode ? VK_LINE_RASTERIZATION_MODE_DEFAULT_EXT
                                                       : line->lineRasterizationMode);
            writer.Add(dynamic_line_stipple_enable ? VkBool32{VK_FALSE} : line->stippledLineEnable);
            writer.Add(dynamic_line_stipple ? u32{0} : line->lineStippleFactor);
            writer.Add(dynamic_line_stipple ? u16{0} : line->lineStipplePattern);
        } else if (next->sType ==
                   VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT) {
            const auto* cons =
                reinterpret_cast<const VkPipelineRasterizationConservativeStateCreateInfoEXT*>(
                    next);
            writer.Add(dynamic_conservative_mode ? VK_CONSERVATIVE_RASTERIZATION_MODE_DISABLED_EXT
                                                 : cons->conservativeRasterizationMode);
            writer.Add(cons->extraPrimitiveOverestimationSize);
        } else if (next->sType ==
                   VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT) {
            const auto* pv =
                reinterpret_cast<const VkPipelineRasterizationProvokingVertexStateCreateInfoEXT*>(
                    next);
            writer.Add(pv->provokingVertexMode);
        }
    }
    HashDynamicStates(writer, whole.pDynamicState);
    return writer.Data();
}

[[nodiscard]] inline std::string MakeFragmentLibraryKey(
    const VkGraphicsPipelineCreateInfo& whole,
    const VkPipelineMultisampleStateCreateInfo& multisample,
    const VkPipelineDepthStencilStateCreateInfo& depth, u32 fragment_stage_index,
    const u128& fs_spirv_hash) {
    GplKeyWriter writer;
    writer.Add(static_cast<u32>(GplPart::Fragment));
    writer.Add(whole.flags);
    writer.Add(whole.layout);
    writer.Add(whole.renderPass);
    writer.Add(whole.subpass);
    HashStageCreateInfo(writer, whole.pStages[fragment_stage_index], fs_spirv_hash);
    writer.Add(multisample.rasterizationSamples);
    writer.Add(multisample.sampleShadingEnable);
    writer.Add(multisample.minSampleShading);
    writer.Add(multisample.alphaToCoverageEnable);
    writer.Add(multisample.alphaToOneEnable);
    writer.Add(depth.depthTestEnable);
    writer.Add(depth.depthWriteEnable);
    writer.Add(depth.depthCompareOp);
    writer.Add(depth.depthBoundsTestEnable);
    writer.Add(depth.stencilTestEnable);
    for (const VkStencilOpState& face : {depth.front, depth.back}) {
        writer.Add(face.failOp);
        writer.Add(face.passOp);
        writer.Add(face.depthFailOp);
        writer.Add(face.compareOp);
        writer.Add(face.compareMask);
        writer.Add(face.writeMask);
        writer.Add(face.reference);
    }
    writer.Add(depth.minDepthBounds);
    writer.Add(depth.maxDepthBounds);
    HashDynamicStates(writer, whole.pDynamicState);
    return writer.Data();
}

[[nodiscard]] inline std::string MakeFragmentOutputLibraryKey(
    const VkGraphicsPipelineCreateInfo& whole,
    const VkPipelineMultisampleStateCreateInfo& multisample,
    const VkPipelineColorBlendStateCreateInfo& color_blend) {
    GplKeyWriter writer;
    writer.Add(static_cast<u32>(GplPart::FragmentOutput));
    writer.Add(whole.flags);
    writer.Add(whole.renderPass);
    writer.Add(whole.subpass);
    writer.Add(multisample.rasterizationSamples);
    writer.Add(multisample.sampleShadingEnable);
    writer.Add(multisample.minSampleShading);
    writer.Add(multisample.alphaToCoverageEnable);
    writer.Add(multisample.alphaToOneEnable);
    writer.Add(color_blend.logicOpEnable);
    writer.Add(color_blend.logicOp);
    writer.Add(color_blend.attachmentCount);
    const bool dynamic_blend_enable =
        HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT);
    const bool dynamic_blend_eq =
        HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT);
    const bool dynamic_write_mask =
        HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT);
    for (u32 i = 0; i < color_blend.attachmentCount; ++i) {
        const auto& att = color_blend.pAttachments[i];
        writer.Add(dynamic_blend_enable ? VkBool32{VK_FALSE} : att.blendEnable);
        writer.Add(dynamic_blend_eq ? VK_BLEND_FACTOR_ZERO : att.srcColorBlendFactor);
        writer.Add(dynamic_blend_eq ? VK_BLEND_FACTOR_ZERO : att.dstColorBlendFactor);
        writer.Add(dynamic_blend_eq ? VK_BLEND_OP_ADD : att.colorBlendOp);
        writer.Add(dynamic_blend_eq ? VK_BLEND_FACTOR_ZERO : att.srcAlphaBlendFactor);
        writer.Add(dynamic_blend_eq ? VK_BLEND_FACTOR_ZERO : att.dstAlphaBlendFactor);
        writer.Add(dynamic_blend_eq ? VK_BLEND_OP_ADD : att.alphaBlendOp);
        writer.Add(dynamic_write_mask ? VkColorComponentFlags{0} : att.colorWriteMask);
    }
    for (const float c : color_blend.blendConstants) {
        writer.Add(c);
    }
    HashDynamicStates(writer, whole.pDynamicState);
    return writer.Data();
}

} // namespace Detail

[[nodiscard]] inline FastLinkedGraphicsPipeline BuildFastLinkedGraphicsPipeline(
    const vk::Device& device, VkPipelineCache cache, const VkGraphicsPipelineCreateInfo& whole,
    Common::ThreadWorker& fragment_workers, GraphicsPipelineLibraryCache* library_cache,
    std::span<const u128> stage_spirv_hashes, std::span<const u64> stage_shader_names,
    bool is_mesh = false) {
    FastLinkedGraphicsPipeline result;
    const auto create = [&](const VkGraphicsPipelineCreateInfo& ci) {
        auto pipeline = device.CreateGraphicsPipeline(ci, cache);
        if (!pipeline) {
            throw vk::Exception{VK_ERROR_INITIALIZATION_FAILED};
        }
        return pipeline;
    };

    const u32 pre_raster_count = whole.stageCount - 1;
    const u32 fragment_index = pre_raster_count;

    // Normalize static values of dynamic states so pipelines differing only in dynamic state
    // share the same cached shader and interface libraries.
    VkPipelineInputAssemblyStateCreateInfo input_assembly{};
    if (!is_mesh && whole.pInputAssemblyState) {
        input_assembly = *whole.pInputAssemblyState;
        if (Detail::HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY_EXT)) {
            // Keep topology class (point/line/triangle/patch) when dynamic topology is used.
            input_assembly.topology = [&] {
                switch (input_assembly.topology) {
                case VK_PRIMITIVE_TOPOLOGY_POINT_LIST:
                    return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
                case VK_PRIMITIVE_TOPOLOGY_LINE_LIST:
                case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP:
                case VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY:
                case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY:
                    return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
                case VK_PRIMITIVE_TOPOLOGY_PATCH_LIST:
                    return VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
                default:
                    return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
                }
            }();
        }
        if (Detail::HasDynamicState(whole.pDynamicState,
                                    VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE_EXT)) {
            input_assembly.primitiveRestartEnable = VK_FALSE;
        }
    }

    auto rasterization = *whole.pRasterizationState;
    rasterization.rasterizerDiscardEnable = VK_FALSE;
    if (Detail::HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_CULL_MODE_EXT)) {
        rasterization.cullMode = VK_CULL_MODE_NONE;
    }
    if (Detail::HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_FRONT_FACE_EXT)) {
        rasterization.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    }
    if (Detail::HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE_EXT)) {
        rasterization.depthBiasEnable = VK_FALSE;
    }
    if (Detail::HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_DEPTH_BIAS)) {
        rasterization.depthBiasConstantFactor = 0.0f;
        rasterization.depthBiasClamp = 0.0f;
        rasterization.depthBiasSlopeFactor = 0.0f;
    }
    if (Detail::HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_LINE_WIDTH)) {
        rasterization.lineWidth = 1.0f;
    }
    if (Detail::HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT)) {
        rasterization.depthClampEnable = VK_FALSE;
    }

    auto multisample = *whole.pMultisampleState;
    if (Detail::HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT)) {
        multisample.alphaToCoverageEnable = VK_FALSE;
    }
    if (Detail::HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_ALPHA_TO_ONE_ENABLE_EXT)) {
        multisample.alphaToOneEnable = VK_FALSE;
    }

    auto depth_stencil = *whole.pDepthStencilState;
    if (Detail::HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE_EXT)) {
        depth_stencil.depthTestEnable = VK_FALSE;
    }
    if (Detail::HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE_EXT)) {
        depth_stencil.depthWriteEnable = VK_FALSE;
    }
    if (Detail::HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_DEPTH_COMPARE_OP_EXT)) {
        depth_stencil.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    }
    if (Detail::HasDynamicState(whole.pDynamicState,
                                VK_DYNAMIC_STATE_DEPTH_BOUNDS_TEST_ENABLE_EXT)) {
        depth_stencil.depthBoundsTestEnable = VK_FALSE;
    }
    if (Detail::HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_DEPTH_BOUNDS)) {
        depth_stencil.minDepthBounds = 0.0f;
        depth_stencil.maxDepthBounds = 0.0f;
    }
    if (Detail::HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE_EXT)) {
        depth_stencil.stencilTestEnable = VK_FALSE;
    }
    if (Detail::HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_STENCIL_OP_EXT)) {
        for (VkStencilOpState* face : {&depth_stencil.front, &depth_stencil.back}) {
            face->failOp = VK_STENCIL_OP_KEEP;
            face->passOp = VK_STENCIL_OP_KEEP;
            face->depthFailOp = VK_STENCIL_OP_KEEP;
            face->compareOp = VK_COMPARE_OP_ALWAYS;
        }
    }
    if (Detail::HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK)) {
        depth_stencil.front.compareMask = 0;
        depth_stencil.back.compareMask = 0;
    }
    if (Detail::HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_STENCIL_WRITE_MASK)) {
        depth_stencil.front.writeMask = 0;
        depth_stencil.back.writeMask = 0;
    }
    if (Detail::HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_STENCIL_REFERENCE)) {
        depth_stencil.front.reference = 0;
        depth_stencil.back.reference = 0;
    }

    auto color_blend = *whole.pColorBlendState;
    if (Detail::HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT)) {
        color_blend.logicOpEnable = VK_FALSE;
    }
    if (Detail::HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_LOGIC_OP_EXT)) {
        color_blend.logicOp = VK_LOGIC_OP_COPY;
    }
    if (Detail::HasDynamicState(whole.pDynamicState, VK_DYNAMIC_STATE_BLEND_CONSTANTS)) {
        std::fill(std::begin(color_blend.blendConstants), std::end(color_blend.blendConstants),
                  0.0f);
    }

    const auto build_library = [&](VkGraphicsPipelineLibraryFlagBitsEXT subset) {
        const bool vertex_input =
            subset == VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT;
        const bool pre_raster =
            subset == VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT;
        const bool fragment = subset == VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT;
        const bool output =
            subset == VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT;
        const VkGraphicsPipelineLibraryCreateInfoEXT library_ci{
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT,
            .flags = static_cast<VkGraphicsPipelineLibraryFlagsEXT>(subset),
        };
        return create({
            .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
            .pNext = &library_ci,
            .flags = whole.flags | VK_PIPELINE_CREATE_LIBRARY_BIT_KHR,
            .stageCount = pre_raster ? pre_raster_count : fragment ? 1U : 0U,
            .pStages = pre_raster ? &whole.pStages[0]
                       : fragment ? &whole.pStages[fragment_index]
                                  : nullptr,
            .pVertexInputState = vertex_input ? whole.pVertexInputState : nullptr,
            .pInputAssemblyState = vertex_input ? &input_assembly : nullptr,
            .pViewportState = pre_raster ? whole.pViewportState : nullptr,
            .pRasterizationState = pre_raster ? &rasterization : nullptr,
            .pMultisampleState = fragment || output ? &multisample : nullptr,
            .pDepthStencilState = fragment ? &depth_stencil : nullptr,
            .pColorBlendState = output ? &color_blend : nullptr,
            .pDynamicState = whole.pDynamicState,
            .layout = pre_raster || fragment ? whole.layout : VK_NULL_HANDLE,
            .renderPass = vertex_input ? VK_NULL_HANDLE : whole.renderPass,
            .subpass = vertex_input ? 0U : whole.subpass,
        });
    };

    const auto get_vertex_input = [&]() -> std::shared_ptr<const GplLibrary> {
        if (!library_cache) {
            return std::make_shared<const GplLibrary>(
                GplLibrary{build_library(VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT)});
        }
        const std::string key = Detail::MakeVertexInputLibraryKey(whole, input_assembly);
        return library_cache->GetOrCreate(
            GplPart::VertexInput, key,
            [&] {
                return GplLibrary{
                    build_library(VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT)};
            },
            0ULL);
    };

    const auto get_pre_raster = [&]() -> std::shared_ptr<const GplLibrary> {
        if (!library_cache) {
            return std::make_shared<const GplLibrary>(GplLibrary{
                build_library(VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT)});
        }
        const std::string key = Detail::MakePreRasterLibraryKey(
            whole, rasterization, pre_raster_count, stage_spirv_hashes);
        return library_cache->GetOrCreate(
            GplPart::PreRasterization, key,
            [&] {
                return GplLibrary{
                    build_library(VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT)};
            },
            stage_shader_names[0]);
    };

    const auto get_fragment = [&]() -> std::shared_ptr<const GplLibrary> {
        if (!library_cache) {
            return std::make_shared<const GplLibrary>(
                GplLibrary{build_library(VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT)});
        }
        const std::string key = Detail::MakeFragmentLibraryKey(
            whole, multisample, depth_stencil, fragment_index, stage_spirv_hashes[fragment_index]);
        return library_cache->GetOrCreate(
            GplPart::Fragment, key,
            [&] {
                return GplLibrary{
                    build_library(VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT)};
            },
            stage_shader_names[fragment_index]);
    };

    const auto get_fragment_output = [&]() -> std::shared_ptr<const GplLibrary> {
        if (!library_cache) {
            return std::make_shared<const GplLibrary>(GplLibrary{
                build_library(VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT)});
        }
        const std::string key =
            Detail::MakeFragmentOutputLibraryKey(whole, multisample, color_blend);
        return library_cache->GetOrCreate(
            GplPart::FragmentOutput, key,
            [&] {
                return GplLibrary{
                    build_library(VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT)};
            },
            0ULL);
    };

    auto task = std::make_shared<std::packaged_task<std::shared_ptr<const GplLibrary>()>>(
        get_fragment);
    auto fragment = task->get_future();
    if (!fragment_workers.TryQueueWork([task] { (*task)(); })) {
        fragment = {};
    }
    SCOPE_EXIT {
        if (fragment.valid()) {
            fragment.wait();
        }
    };

    if (!is_mesh) {
        result.libraries[0] = get_vertex_input();
        if (!result.libraries[0]) {
            throw vk::Exception{VK_ERROR_INITIALIZATION_FAILED};
        }
    }
    result.libraries[1] = get_pre_raster();
    result.libraries[2] = fragment.valid() ? fragment.get() : get_fragment();
    result.libraries[3] = get_fragment_output();
    if (!result.libraries[1] || !result.libraries[2] || !result.libraries[3]) {
        throw vk::Exception{VK_ERROR_INITIALIZATION_FAILED};
    }

    boost::container::static_vector<VkPipeline, 4> handles;
    if (!is_mesh) {
        handles.push_back(*result.libraries[0]->pipeline);
    }
    handles.push_back(*result.libraries[1]->pipeline);
    handles.push_back(*result.libraries[2]->pipeline);
    handles.push_back(*result.libraries[3]->pipeline);

    const VkPipelineLibraryCreateInfoKHR link_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR,
        .libraryCount = static_cast<u32>(handles.size()),
        .pLibraries = handles.data(),
    };
    const auto link_begin = std::chrono::steady_clock::now();
    result.pipeline = create({
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pNext = &link_ci,
        .flags = whole.flags,
        .layout = whole.layout,
        .renderPass = whole.renderPass,
        .subpass = whole.subpass,
    });
    if (library_cache) {
        library_cache->RecordLink(std::chrono::steady_clock::now() - link_begin);
    }
    return result;
}

} // namespace Vulkan
