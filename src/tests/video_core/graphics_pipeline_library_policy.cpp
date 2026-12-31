// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <array>
#include <latch>
#include <string>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/fast_graphics_pipeline.h"
#include "video_core/renderer_vulkan/vk_pipeline_library.h"
#include "video_core/vulkan_common/graphics_pipeline_library_policy.h"

TEST_CASE("Fast-linked graphics pipeline libraries require supported drivers and features",
          "[video_core][gpl]") {
    using Vulkan::CanUseFastLinkedGraphicsPipelineLibrary;

    CHECK(CanUseFastLinkedGraphicsPipelineLibrary(true, true, true, true, true,
                                                  VK_DRIVER_ID_NVIDIA_PROPRIETARY));
    CHECK(CanUseFastLinkedGraphicsPipelineLibrary(true, true, true, true, true,
                                                  VK_DRIVER_ID_MESA_RADV));
    CHECK(CanUseFastLinkedGraphicsPipelineLibrary(true, true, true, true, true,
                                                  VK_DRIVER_ID_INTEL_OPEN_SOURCE_MESA));
    CHECK_FALSE(CanUseFastLinkedGraphicsPipelineLibrary(true, true, true, true, true,
                                                        VK_DRIVER_ID_AMD_PROPRIETARY));
    CHECK_FALSE(CanUseFastLinkedGraphicsPipelineLibrary(false, true, true, true, true,
                                                        VK_DRIVER_ID_NVIDIA_PROPRIETARY));
    CHECK_FALSE(CanUseFastLinkedGraphicsPipelineLibrary(true, false, true, true, true,
                                                        VK_DRIVER_ID_NVIDIA_PROPRIETARY));
    CHECK_FALSE(CanUseFastLinkedGraphicsPipelineLibrary(true, true, false, true, true,
                                                        VK_DRIVER_ID_NVIDIA_PROPRIETARY));
    CHECK_FALSE(CanUseFastLinkedGraphicsPipelineLibrary(true, true, true, false, true,
                                                        VK_DRIVER_ID_NVIDIA_PROPRIETARY));
    CHECK_FALSE(CanUseFastLinkedGraphicsPipelineLibrary(true, true, true, true, false,
                                                        VK_DRIVER_ID_NVIDIA_PROPRIETARY));
}

TEST_CASE("GraphicsPipelineLibraryCache deduplicates concurrent builds and caches failures",
          "[video_core][gpl]") {
    Vulkan::GraphicsPipelineLibraryCache cache;
    std::atomic<int> calls{};
    std::latch entered{1};
    std::latch release{1};

    std::shared_ptr<const Vulkan::GplLibrary> first;
    std::shared_ptr<const Vulkan::GplLibrary> second;
    std::jthread t1([&] {
        first = cache.GetOrCreate(
            Vulkan::GplPart::Fragment, "missing-pipeline",
            [&] {
                calls.fetch_add(1, std::memory_order_relaxed);
                entered.count_down();
                release.wait();
                return Vulkan::GplLibrary{};
            },
            0x1234ULL);
    });
    entered.wait();
    std::jthread t2([&] {
        second = cache.GetOrCreate(
            Vulkan::GplPart::Fragment, "missing-pipeline",
            [&] {
                calls.fetch_add(1, std::memory_order_relaxed);
                return Vulkan::GplLibrary{};
            },
            0x1234ULL);
    });
    release.count_down();
    t1.join();
    t2.join();

    // Builder ran once, failed null library is cached and not retried, and PruneUnused keeps failed
    // entries so they are not retried.
    CHECK(calls.load() == 1);
    CHECK(first == nullptr);
    CHECK(second == nullptr);
    CHECK(cache.PruneUnused() == 0);
}

TEST_CASE("GraphicsPipelineLibraryCache retries after out-of-memory and propagates device loss",
          "[video_core][gpl]") {
    Vulkan::GraphicsPipelineLibraryCache cache;
    int calls = 0;
    CHECK(cache.GetOrCreate(
              Vulkan::GplPart::Fragment, "oom-key",
              [&]() -> Vulkan::GplLibrary {
                  ++calls;
                  if (calls == 1) {
                      throw Vulkan::vk::Exception{VK_ERROR_OUT_OF_DEVICE_MEMORY};
                  }
                  return Vulkan::GplLibrary{};
              },
              0x2222ULL) == nullptr);
    CHECK(calls == 1);
    // OOM is not cached as a permanent failure, so a subsequent call invokes the builder again.
    CHECK(cache.GetOrCreate(
              Vulkan::GplPart::Fragment, "oom-key",
              [&]() -> Vulkan::GplLibrary {
                  ++calls;
                  return Vulkan::GplLibrary{};
              },
              0x2222ULL) == nullptr);
    CHECK(calls == 2);

    // Device loss is propagated rather than swallowed.
    CHECK_THROWS_AS(
        cache.GetOrCreate(
            Vulkan::GplPart::PreRasterization, "lost-key",
            []() -> Vulkan::GplLibrary { throw Vulkan::vk::Exception{VK_ERROR_DEVICE_LOST}; },
            0x3333ULL),
        Vulkan::vk::Exception);
}

TEST_CASE("GPL interface and mesh pre-raster library keys normalize dynamic state and stages",
          "[video_core][gpl]") {
    const std::array dyn_states{
        VK_DYNAMIC_STATE_VERTEX_INPUT_EXT,
        VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT,
        VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT,
        VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT,
    };
    const VkPipelineDynamicStateCreateInfo dyn_ci{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
        .dynamicStateCount = static_cast<u32>(dyn_states.size()),
        .pDynamicStates = dyn_states.data(),
    };
    VkVertexInputBindingDescription binding_a{.binding = 0, .stride = 16, .inputRate = VK_VERTEX_INPUT_RATE_VERTEX};
    VkVertexInputBindingDescription binding_b{.binding = 0, .stride = 64, .inputRate = VK_VERTEX_INPUT_RATE_INSTANCE};
    VkPipelineVertexInputStateCreateInfo vi_a{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &binding_a,
    };
    VkPipelineVertexInputStateCreateInfo vi_b{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO,
        .vertexBindingDescriptionCount = 1,
        .pVertexBindingDescriptions = &binding_b,
    };
    const VkPipelineInputAssemblyStateCreateInfo ia{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
        .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST,
    };
    VkGraphicsPipelineCreateInfo whole_a{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .pVertexInputState = &vi_a,
        .pDynamicState = &dyn_ci,
    };
    VkGraphicsPipelineCreateInfo whole_b = whole_a;
    whole_b.pVertexInputState = &vi_b;
    // Dynamic vertex input normalizes VertexInput keys across different static descriptors.
    CHECK(Vulkan::Detail::MakeVertexInputLibraryKey(whole_a, ia) ==
          Vulkan::Detail::MakeVertexInputLibraryKey(whole_b, ia));

    // Dynamic color blend normalizes FragmentOutput keys across different attachment blend ops.
    VkPipelineMultisampleStateCreateInfo ms{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
        .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT,
    };
    VkPipelineColorBlendAttachmentState att_a{
        .blendEnable = VK_FALSE,
        .srcColorBlendFactor = VK_BLEND_FACTOR_ONE,
        .colorWriteMask = 0xF,
    };
    VkPipelineColorBlendAttachmentState att_b{
        .blendEnable = VK_TRUE,
        .srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA,
        .colorWriteMask = 0x7,
    };
    VkPipelineColorBlendStateCreateInfo cb_a{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
        .attachmentCount = 1,
        .pAttachments = &att_a,
    };
    VkPipelineColorBlendStateCreateInfo cb_b = cb_a;
    cb_b.pAttachments = &att_b;
    CHECK(Vulkan::Detail::MakeFragmentOutputLibraryKey(whole_a, ms, cb_a) ==
          Vulkan::Detail::MakeFragmentOutputLibraryKey(whole_a, ms, cb_b));

    // PreRaster key distinguishes Task+Mesh stage hashes.
    std::array<VkPipelineShaderStageCreateInfo, 2> stages{{
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_TASK_BIT_EXT},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
         .stage = VK_SHADER_STAGE_MESH_BIT_EXT},
    }};
    VkPipelineRasterizationStateCreateInfo raster{
        .sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
        .lineWidth = 1.0f,
    };
    VkGraphicsPipelineCreateInfo mesh_ci{
        .sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO,
        .stageCount = 2,
        .pStages = stages.data(),
        .pDynamicState = &dyn_ci,
    };
    const std::array<u128, 2> hashes_a{{{1, 2}, {3, 4}}};
    const std::array<u128, 2> hashes_b{{{1, 2}, {3, 5}}};
    CHECK(Vulkan::Detail::MakePreRasterLibraryKey(mesh_ci, raster, 2, hashes_a) !=
          Vulkan::Detail::MakePreRasterLibraryKey(mesh_ci, raster, 2, hashes_b));
}
