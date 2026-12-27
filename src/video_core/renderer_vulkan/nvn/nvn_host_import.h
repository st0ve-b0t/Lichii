// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <limits>
#include <string>

#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

struct VmaAllocator_T;
using VmaAllocator = VmaAllocator_T*;

namespace Common {
class HostMemory;
}

namespace Vulkan {
class Device;
}

namespace Vulkan::Nvn {

constexpr VkBufferUsageFlags POOL_BUFFER_USAGE =
    VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
    VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_VERTEX_BUFFER_BIT |
    VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT |
    VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT;

constexpr VkBufferUsageFlags POOL_BUFFER_USAGE_ADDRESSABLE =
    POOL_BUFFER_USAGE | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;

struct ImportedBuffer {
    vk::DeviceMemory memory;
    vk::Buffer buffer;
    VkDeviceSize size{};
};

struct ImportedChunk {
    vk::DeviceMemory memory;
    u8* host{};
    VkDeviceSize size{};
    u32 memory_type_bits{};
    u32 type_index{};
    u64 guest_base{};
    vk::Buffer address_buffer;
    u64 device_address{};
    Common::HostMemory* pin_memory{};
    const void* pin_host{};
    u64 pin_size{};
};

class HostImporter {
public:
    HostImporter(const Device& device, VmaAllocator allocator);
    ~HostImporter();

    HostImporter(const HostImporter&) = delete;
    HostImporter& operator=(const HostImporter&) = delete;

    [[nodiscard]] bool Available() const noexcept {
        return get_properties != nullptr;
    }

    [[nodiscard]] u64 Alignment() const noexcept {
        return min_alignment;
    }

    [[nodiscard]] bool IsAligned(const void* ptr, u64 size) const noexcept;

    VkResult Import(void* ptr, VkDeviceSize size, VkBufferUsageFlags usage, ImportedBuffer& out,
                    std::string& error) const;

    [[nodiscard]] bool ProbeSharedMapping(VkBufferUsageFlags usage, std::string& error,
                                          VkResult& out_result) const;

    /// Linux: imports from now on go through udmabufs of guest memory's file. amdgpu takes host
    /// pointers to anonymous memory only, and guest memory is a shared file mapping.
    [[nodiscard]] bool UseGuestFile(const Common::HostMemory& memory, std::string& error);

    /// The largest single import.
    [[nodiscard]] u64 MaxSize() const noexcept {
        return max_size;
    }

    static void MakeResident(const u8* ptr, VkDeviceSize size);

    struct ImportTiming {
        u64 resident_ns{};
        u64 props_ns{};
        u64 alloc_ns{};
    };

    VkResult ImportChunk(u8* ptr, VkDeviceSize size, VkBufferUsageFlags usage, ImportedChunk& out,
                         std::string& error, ImportTiming* timing = nullptr) const;

    VkResult CreateBufferInChunk(const ImportedChunk& chunk, VkDeviceSize offset, VkDeviceSize size,
                                 VkBufferUsageFlags usage, vk::Buffer& out,
                                 std::string& error) const;

private:
    [[nodiscard]] VkExternalMemoryHandleTypeFlagBits HandleType() const noexcept {
        return udmabuf >= 0 ? VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT
                            : VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    }

    /// Memory types that can import the range. With udmabuf, dma_buf becomes a new descriptor
    /// that the caller has to pass to Allocate or close.
    VkResult QueryRange(void* ptr, VkDeviceSize size, u32& type_bits, int& dma_buf,
                        std::string& error) const;

    /// Takes dma_buf, whether it succeeds or not.
    VkResult Allocate(void* ptr, VkDeviceSize size, VkBufferUsageFlags usage, u32 type_index,
                      int dma_buf, VkDeviceMemory& out) const;

    const Device& device;
    VmaAllocator allocator;
    PFN_vkGetMemoryHostPointerPropertiesEXT get_properties{};
    PFN_vkGetMemoryFdPropertiesKHR get_fd_properties{};
    u64 min_alignment{};
    u64 max_size{(std::numeric_limits<u64>::max)()};
    int udmabuf{-1};
    int guest_file{-1};
    const u8* guest_base{};
    u64 guest_size{};
};

}
