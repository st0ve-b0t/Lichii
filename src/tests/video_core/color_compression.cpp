// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/color_compression.h"

TEST_CASE("Only large colour targets kept uncompressed by their view formats lose the list",
          "[video_core][color_compression]") {
    using Vulkan::ColorCompression::ListPreventsCompression;
    constexpr std::array class_32{VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_FORMAT_R32_UINT};
    constexpr std::array class_64{VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R32G32_UINT};
    VkImageCreateInfo scene{};
    scene.imageType = VK_IMAGE_TYPE_2D;
    scene.format = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    scene.extent = {2560, 1440, 1};
    scene.mipLevels = 1;
    scene.arrayLayers = 1;
    scene.samples = VK_SAMPLE_COUNT_1_BIT;
    scene.tiling = VK_IMAGE_TILING_OPTIMAL;
    scene.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                  VK_IMAGE_USAGE_SAMPLED_BIT;
    REQUIRE(ListPreventsCompression(scene, class_32));
    // These compress with their list.
    CHECK_FALSE(ListPreventsCompression(scene, class_64));

    const auto changed = [&](auto&& change) {
        VkImageCreateInfo ci = scene;
        change(ci);
        return ListPreventsCompression(ci, class_32);
    };
    CHECK_FALSE(changed([](auto& ci) { ci.format = VK_FORMAT_R32_UINT; }));
    CHECK_FALSE(changed([](auto& ci) { ci.extent = {512, 512, 1}; }));
    CHECK_FALSE(changed([](auto& ci) { ci.mipLevels = 2; }));
    CHECK_FALSE(changed([](auto& ci) { ci.arrayLayers = 6; }));
    CHECK_FALSE(changed([](auto& ci) { ci.samples = VK_SAMPLE_COUNT_4_BIT; }));
    CHECK_FALSE(changed([](auto& ci) { ci.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT; }));
    CHECK_FALSE(changed([](auto& ci) { ci.usage = VK_IMAGE_USAGE_STORAGE_BIT; }));
}
