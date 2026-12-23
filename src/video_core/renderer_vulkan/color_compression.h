// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <span>
#include <string_view>

#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan::ColorCompression {

/// EDEN_NX2_RADV_DCC=1: large colour targets are created without their view format list on RADV
/// for RDNA3 and later. RADV leaves delta colour compression off for a storage image whose list
/// has a format with atomics, and every 32-bit colour format's list has R32_UINT, so Ocarina of
/// Time's B10G11R11 scene is drawn uncompressed. Without a list the image may still be viewed in
/// every compatible format, and RDNA3 compresses whatever the view formats are. Earlier GPUs need
/// the list to compress a mutable image at all.
inline bool Enabled() {
    static const bool enabled = [] {
        const char* const value = std::getenv("EDEN_NX2_RADV_DCC");
        return value != nullptr && std::string_view{value} == "1";
    }();
    return enabled;
}

/// Images created without their list, for the GPU profile.
inline std::atomic<u64> g_images{};

constexpr bool HasAtomics(VkFormat format) {
    return format == VK_FORMAT_R32_UINT || format == VK_FORMAT_R32_SINT;
}

/// Whether the list is what keeps this image uncompressed. RADV never compresses colour images of
/// up to 512x512 texels. Mipmapped, layered and multisampled images are left as they are: the
/// screen-sized targets have none of these.
inline bool ListPreventsCompression(const VkImageCreateInfo& ci,
                                    std::span<const VkFormat> view_formats) {
    static constexpr VkImageUsageFlags usage =
        VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
    return ci.imageType == VK_IMAGE_TYPE_2D && ci.tiling == VK_IMAGE_TILING_OPTIMAL &&
           (ci.usage & usage) == usage && ci.mipLevels == 1 && ci.arrayLayers == 1 &&
           ci.samples == VK_SAMPLE_COUNT_1_BIT &&
           u64{ci.extent.width} * ci.extent.height > 512 * 512 && !HasAtomics(ci.format) &&
           std::ranges::any_of(view_formats, HasAtomics);
}

} // namespace Vulkan::ColorCompression
