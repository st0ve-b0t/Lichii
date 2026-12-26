// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <list>

#include "common/math_util.h"
#include "video_core/renderer_vulkan/present/hdr_convert.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Layout {
struct FramebufferLayout;
}

namespace Tegra {
struct FramebufferConfig;
}

namespace Vulkan {

class Device;
class Layer;
class Scheduler;
class RasterizerVulkan;

class WindowAdaptPass final {
public:
    explicit WindowAdaptPass(const Device& device, VkFormat frame_format, vk::Sampler&& sampler,
                             vk::ShaderModule&& fragment_shader,
                             vk::ShaderModule&& reduce_shader = {});
    ~WindowAdaptPass();

    /// Draws the layers into framebuffer, each converted to the encoding output. A layer that asks
    /// for it (Layer::ConfigureDraw) is drawn with the reduce shader.
    void Draw(const Device& device, RasterizerVulkan& rasterizer, Scheduler& scheduler, size_t image_index,
              std::list<Layer>& layers, std::span<const Tegra::FramebufferConfig> configs,
              const Layout::FramebufferLayout& layout, VkFramebuffer framebuffer,
              VkExtent2D extent, const HdrPresent& output);

    VkDescriptorSetLayout GetDescriptorSetLayout();
    VkRenderPass GetRenderPass();

private:
    struct Pipelines {
        vk::Pipeline opaque;
        vk::Pipeline premultiplied;
        vk::Pipeline coverage;
    };

    void CreateDescriptorSetLayout(const Device& device);
    void CreatePipelineLayout(const Device& device);
    void CreateVertexShader(const Device& device);
    void CreateRenderPass(const Device& device, VkFormat frame_format);
    Pipelines CreatePipelines(const Device& device, vk::ShaderModule& shader);

    vk::DescriptorSetLayout descriptor_set_layout;
    vk::PipelineLayout pipeline_layout;
    vk::Sampler sampler;
    vk::ShaderModule vertex_shader;
    vk::ShaderModule fragment_shader;
    vk::ShaderModule reduce_shader;
    vk::RenderPass render_pass;
    Pipelines pipelines;
    Pipelines reduce_pipelines;
};

} // namespace Vulkan
