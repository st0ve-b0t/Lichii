// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

// Before the Vulkan headers: Xlib defines Success, which NvResult (nvdata.h) declares.
#include "video_core/renderer_vulkan/maxwell_to_vk.h"

#include "tests/video_core/vulkan_test_device.h"

// Drivers that only sample 32-bit RGB buffers got 16-byte RGBA texels for them.
TEST_CASE("Sampled 32-bit RGB texel buffers keep their 12-byte texels",
          "[video_core][vulkan][texel_buffer]") {
    using VideoCore::Surface::PixelFormat;
    using Vulkan::FormatType;
    using Vulkan::MaxwellToVK::TexelBufferFormat;
    VideoCore::Tests::VulkanTestDevice test;
    const auto& device = *test.device;
    constexpr VkFormatFeatureFlags sampled = VK_FORMAT_FEATURE_UNIFORM_TEXEL_BUFFER_BIT;
    constexpr VkFormatFeatureFlags storage = VK_FORMAT_FEATURE_STORAGE_TEXEL_BUFFER_BIT;
    if (!device.IsKhrMaintenance5Supported() ||
        !device.IsFormatSupported(VK_FORMAT_R32G32B32_SFLOAT, sampled, FormatType::Buffer)) {
        SKIP("The device cannot sample 32-bit RGB buffers");
    }

    const auto texture = TexelBufferFormat(device, PixelFormat::R32G32B32_FLOAT, false);
    CHECK(texture.format == VK_FORMAT_R32G32B32_SFLOAT);
    CHECK(texture.features == sampled);

    // A storage descriptor cannot take a view made for sampling only.
    const auto image = TexelBufferFormat(device, PixelFormat::R32G32B32_FLOAT, true);
    CHECK(image.features == (sampled | storage));
    CHECK(device.IsFormatSupported(image.format, storage, FormatType::Buffer));

    CHECK(TexelBufferFormat(device, PixelFormat::R32_UINT, false).features == (sampled | storage));
}
