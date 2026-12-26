// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <boost/container/small_vector.hpp>
#include <vulkan/vulkan_core.h>

#include "common/alignment.h"

namespace Vulkan {

struct D24S8DownloadPlanes {
    std::array<VkBufferImageCopy, 2> copies;
    VkDeviceSize texels;

    [[nodiscard]] constexpr VkDeviceSize End() const {
        return copies[1].bufferOffset + Common::AlignUp(texels, VkDeviceSize{4});
    }
};

[[nodiscard]] constexpr D24S8DownloadPlanes SplitD24S8Download(VkBufferImageCopy copy,
                                                             VkDeviceSize begin,
                                                             VkDeviceSize alignment) {
    const auto [width, height, depth] = copy.imageExtent;
    const VkDeviceSize texels =
        VkDeviceSize{width} * height * depth * copy.imageSubresource.layerCount;
    copy.bufferOffset = Common::AlignUp(begin, alignment);
    copy.bufferRowLength = 0;
    copy.bufferImageHeight = 0;
    copy.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
    auto stencil = copy;
    stencil.bufferOffset = Common::AlignUp(copy.bufferOffset + texels * 4, alignment);
    stencil.imageSubresource.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
    return {{copy, stencil}, texels};
}

template <typename Copies>
void AppendD24S8DownloadScatter(const VkBufferImageCopy& dst, VkDeviceSize src_offset,
                                VkDeviceSize dst_offset, Copies& copies,
                                VkDeviceSize texel_size = 4) {
    const auto [width, height, depth] = dst.imageExtent;
    const VkDeviceSize row = dst.bufferRowLength ? dst.bufferRowLength : width;
    const VkDeviceSize rows = dst.bufferImageHeight ? dst.bufferImageHeight : height;
    const VkDeviceSize slices = VkDeviceSize{depth} * dst.imageSubresource.layerCount;
    dst_offset += dst.bufferOffset;
    if (row == width && (rows == height || slices == 1)) {
        copies.push_back(
            {src_offset, dst_offset, VkDeviceSize{width} * height * slices * texel_size});
        return;
    }
    for (VkDeviceSize slice = 0; slice < slices; ++slice) {
        for (VkDeviceSize y = 0; y < height; ++y) {
            const VkDeviceSize dst_row = (slice * rows + y) * row * texel_size;
            copies.push_back({src_offset, dst_offset + dst_row, VkDeviceSize{width} * texel_size});
            src_offset += VkDeviceSize{width} * texel_size;
        }
    }
}

/// A D32S8 copy between an image and the guest's 8-byte texels without a scratch buffer: a column
/// at a time, each plane's texels land 8 bytes apart. Slower than converting them in a scratch.
template <typename Copies>
void AppendD32S8Columns(const VkBufferImageCopy& guest, VkDeviceSize offset, Copies& columns) {
    const auto [width, height, depth] = guest.imageExtent;
    const u32 row = guest.bufferRowLength ? guest.bufferRowLength : width;
    for (u32 x = 0; x < width; ++x) {
        VkBufferImageCopy column = guest;
        column.bufferOffset += offset + VkDeviceSize{x} * 8;
        column.bufferImageHeight = guest.bufferImageHeight ? guest.bufferImageHeight : height;
        column.imageOffset.x += static_cast<s32>(x);
        column.imageExtent.width = 1;
        // A row's length is in texels of the plane: 4 bytes of depth, 1 of stencil.
        column.bufferRowLength = row * 2;
        column.imageSubresource.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
        columns.push_back(column);
        column.bufferOffset += 4;
        column.bufferRowLength = row * 8;
        column.imageSubresource.aspectMask = VK_IMAGE_ASPECT_STENCIL_BIT;
        columns.push_back(column);
    }
}

/// A scratch buffer for the planes of some copies and their guest texels.
struct DepthStencilScratch {
    boost::container::small_vector<D24S8DownloadPlanes, 8> planes;
    boost::container::small_vector<VkDeviceSize, 8> guest_offsets;
    VkDeviceSize size{};
};

/// D24S8 texels (4 bytes) are packed over their depth plane. D32S8 ones (8 bytes) go after the
/// planes, where a shader reads them as uvec2: aligned to 8 even if the device asks for less.
template <typename Copies>
[[nodiscard]] DepthStencilScratch LayOutDepthStencilScratch(const Copies& copies,
                                                            VkDeviceSize alignment,
                                                            VkDeviceSize guest_texel_size) {
    DepthStencilScratch scratch;
    for (const VkBufferImageCopy& copy : copies) {
        const auto& plane =
            scratch.planes.emplace_back(SplitD24S8Download(copy, scratch.size, alignment));
        scratch.size = plane.End();
        if (guest_texel_size == 4) {
            scratch.guest_offsets.push_back(plane.copies[0].bufferOffset);
            continue;
        }
        const VkDeviceSize guest_offset =
            Common::AlignUp(scratch.size, (std::max)(alignment, guest_texel_size));
        scratch.guest_offsets.push_back(guest_offset);
        scratch.size = guest_offset + plane.texels * guest_texel_size;
    }
    return scratch;
}

[[nodiscard]] constexpr bool IsD24S8DmaLayout(VkDeviceSize width_bytes, VkDeviceSize pitch_bytes,
                                             VkDeviceSize origin_bytes) {
    return width_bytes > 0 && width_bytes <= pitch_bytes &&
           (width_bytes | pitch_bytes | origin_bytes) % 4 == 0;
}

} // namespace Vulkan
