// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cerrno>
#include <cstring>

#if defined(__linux__) && !defined(__ANDROID__)
#include <fcntl.h>
#include <linux/udmabuf.h>
#include <sys/ioctl.h>
#include <unistd.h>
#endif

#include <fmt/format.h>

#include "common/host_memory.h"
#include "common/logging.h"
#include "common/nx2_autopilot_state.h"
#include "video_core/renderer_vulkan/nvn/nvn_guest_landing.h"
#include "video_core/vulkan_common/vulkan_device.h"

namespace Vulkan::Nvn {

GuestLanding::GuestLanding(const Device& device_, VmaAllocator allocator_)
    : device{device_}, allocator{allocator_} {}

GuestLanding::~GuestLanding() {
    for (auto& [index, chunk] : chunks) {
        chunk.buffer.reset();
        chunk.memory.reset();
        if (chunk.host != nullptr) {
            guest->UnpinHostRange(chunk.host, chunk.size);
        }
    }
#if defined(__linux__) && !defined(__ANDROID__)
    if (udmabuf >= 0) {
        close(udmabuf);
    }
#endif
}

bool GuestLanding::Start(Common::HostMemory& memory, std::string& error) {
    guest = &memory;
#if defined(__linux__) && !defined(__ANDROID__)
    if (!device.IsExtExternalMemoryDmaBufSupported()) {
        error = "VK_EXT_external_memory_dma_buf is not available";
        return false;
    }
    get_fd_properties = reinterpret_cast<PFN_vkGetMemoryFdPropertiesKHR>(
        device.GetDispatchLoader().vkGetDeviceProcAddr(*device.GetLogical(),
                                                       "vkGetMemoryFdPropertiesKHR"));
    if (get_fd_properties == nullptr || memory.BackingFile() < 0) {
        error = "guest memory has no file to share";
        return false;
    }
    udmabuf = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
    if (udmabuf < 0) {
        error = fmt::format("/dev/udmabuf: {}", std::strerror(errno));
        return false;
    }
    return true;
#else
    error = "only Linux has udmabufs";
    return false;
#endif
}

bool GuestLanding::Import(u64 offset, u64 size, Chunk& chunk, std::string& error) const {
#if defined(__linux__) && !defined(__ANDROID__)
    const auto& dld = device.GetDispatchLoader();
    const VkDevice logical = *device.GetLogical();
    const udmabuf_create create{
        .memfd = static_cast<u32>(guest->BackingFile()),
        .flags = UDMABUF_FLAGS_CLOEXEC,
        .offset = offset,
        .size = size,
    };
    const int dma_buf = ioctl(udmabuf, UDMABUF_CREATE, &create);
    if (dma_buf < 0) {
        error = fmt::format("UDMABUF_CREATE: {}", std::strerror(errno));
        return false;
    }
    const auto fail = [&](std::string_view what, VkResult result) {
        close(dma_buf);
        error = fmt::format("{} ({})", what, static_cast<int>(result));
        return false;
    };
    VkMemoryFdPropertiesKHR properties{
        .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
        .pNext = nullptr,
        .memoryTypeBits = 0,
    };
    VkResult result = get_fd_properties(
        logical, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dma_buf, &properties);
    if (result != VK_SUCCESS) {
        return fail("vkGetMemoryFdPropertiesKHR", result);
    }
    const VkExternalMemoryBufferCreateInfo external_info{
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
    };
    const VkBufferCreateInfo buffer_info{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &external_info,
        .flags = 0,
        .size = size,
        .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    VkBuffer raw_buffer{};
    result = dld.vkCreateBuffer(logical, &buffer_info, nullptr, &raw_buffer);
    if (result != VK_SUCCESS) {
        return fail("vkCreateBuffer", result);
    }
    vk::Buffer buffer{raw_buffer, logical, allocator, VK_NULL_HANDLE, {}, false, {}, dld};
    const VkMemoryRequirements requirements =
        device.GetLogical().GetBufferMemoryRequirements(raw_buffer);
    const auto types = device.GetPhysical().GetMemoryProperties().memoryProperties;
    constexpr VkMemoryPropertyFlags Coherent =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    u32 type = 0;
    while (type < types.memoryTypeCount &&
           ((requirements.memoryTypeBits & properties.memoryTypeBits & (1U << type)) == 0 ||
            (types.memoryTypes[type].propertyFlags & Coherent) != Coherent)) {
        ++type;
    }
    if (type == types.memoryTypeCount || requirements.size > size) {
        return fail("no host-coherent memory type takes it", VK_ERROR_FEATURE_NOT_PRESENT);
    }
    const VkImportMemoryFdInfoKHR import_info{
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        .pNext = nullptr,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        .fd = dma_buf,
    };
    const VkMemoryAllocateInfo allocate_info{
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = &import_info,
        .allocationSize = size,
        .memoryTypeIndex = type,
    };
    VkDeviceMemory raw_memory{};
    result = dld.vkAllocateMemory(logical, &allocate_info, nullptr, &raw_memory);
    if (result != VK_SUCCESS) {
        return fail("vkAllocateMemory", result);
    }
    // Vulkan owns the descriptor from here on.
    vk::DeviceMemory memory{raw_memory, logical, dld};
    result = dld.vkBindBufferMemory(logical, raw_buffer, raw_memory, 0);
    if (result != VK_SUCCESS) {
        error = fmt::format("vkBindBufferMemory ({})", static_cast<int>(result));
        return false;
    }
    chunk.memory = std::move(memory);
    chunk.buffer = std::move(buffer);
    return true;
#else
    static_cast<void>(offset);
    static_cast<void>(size);
    static_cast<void>(chunk);
    static_cast<void>(error);
    return false;
#endif
}

const GuestLanding::Chunk* GuestLanding::Find(u64 index) {
    if (const auto it = chunks.find(index); it != chunks.end()) {
        return it->second.buffer ? &it->second : nullptr;
    }
    if (chunks.size() >= MaxChunks) {
        return nullptr;
    }
    // A refused chunk stays in the map, so it isn't asked for in every frame.
    Chunk& chunk = chunks[index];
    const u64 offset = index * ChunkSize;
    const u8* const host = guest->BackingBasePointer() + offset;
    const u64 size = (std::min<u64>)(ChunkSize, guest->BackingSize() - offset);
    if (!guest->PinHostRange(host, size)) {
        return nullptr;
    }
    std::string error;
    if (!Import(offset, size, chunk, error)) {
        guest->UnpinHostRange(host, size);
        LOG_WARNING(Render_Vulkan, "[nvn] guest landing: chunk {} refused: {}", index, error);
        return nullptr;
    }
    chunk.host = host;
    chunk.size = size;
    return &chunk;
}

bool GuestLanding::Usable(Common::HostMemory& memory) {
    if ((Common::Autopilot::g_nvn_mode.load(std::memory_order_relaxed) & 16) != 0) {
        return false;
    }
    if (!started) {
        started = true;
        std::string error;
        usable = Start(memory, error);
        LOG_INFO(Render_Vulkan, "[nvn] guest landing: {}",
                 usable ? "the GPU writes mirrors back itself" : error);
    }
    return usable && guest == &memory;
}

bool GuestLanding::Append(Common::HostMemory& memory, const u8* host, u64 size, u64 source_offset,
                          std::vector<Copy>& copies) {
    const u64 offset = reinterpret_cast<uintptr_t>(host) -
                       reinterpret_cast<uintptr_t>(memory.BackingBasePointer());
    if (!Usable(memory) || offset >= memory.BackingSize() || size > memory.BackingSize() - offset) {
        return false;
    }
    const size_t before = copies.size();
    for (u64 done = 0; done < size;) {
        const u64 at = offset + done;
        const Chunk* const chunk = Find(at / ChunkSize);
        if (chunk == nullptr) {
            copies.resize(before);
            return false;
        }
        const u64 length = (std::min)(size - done, ChunkSize - at % ChunkSize);
        copies.push_back({*chunk->buffer,
                          {.srcOffset = source_offset + done,
                           .dstOffset = at % ChunkSize,
                           .size = length}});
        done += length;
    }
    return true;
}

} // namespace Vulkan::Nvn
