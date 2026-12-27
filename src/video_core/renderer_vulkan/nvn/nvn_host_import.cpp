// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fstream>
#include <utility>

#ifdef __linux__
#include <fcntl.h>
#include <linux/udmabuf.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <fmt/format.h>

#include "common/host_memory.h"
#include "video_core/renderer_vulkan/nvn/nvn_host_import.h"
#include "video_core/vulkan_common/vulkan_device.h"
#include "video_core/vulkan_common/vma.h"

namespace Vulkan::Nvn {

namespace {

void CloseFile(int fd) {
#ifdef __linux__
    if (fd >= 0) {
        close(fd);
    }
#else
    static_cast<void>(fd);
#endif
}

/// Closes a dma-buf that no memory took over.
class DmaBufGuard {
public:
    ~DmaBufGuard() {
        CloseFile(fd);
    }
    int Release() {
        return std::exchange(fd, -1);
    }
    int fd{-1};
};

}

void HostImporter::MakeResident(const u8* ptr, VkDeviceSize size) {
    constexpr VkDeviceSize PageSize = 4096;
    const auto touch = [](const u8* begin, const u8* end) {
        for (const u8* page = begin; page < end; page += PageSize) {
            static_cast<void>(*reinterpret_cast<const volatile u8*>(page));
        }
    };
#ifdef _WIN32
    const u8* const end = ptr + size;
    for (const u8* cursor = ptr; cursor < end;) {
        MEMORY_BASIC_INFORMATION region{};
        if (VirtualQuery(cursor, &region, sizeof(region)) == 0) {
            return;
        }
        const u8* const region_end =
            (std::min)(static_cast<const u8*>(region.BaseAddress) + region.RegionSize, end);
        constexpr DWORD Readable = PAGE_READONLY | PAGE_READWRITE | PAGE_WRITECOPY |
                                   PAGE_EXECUTE_READ | PAGE_EXECUTE_READWRITE |
                                   PAGE_EXECUTE_WRITECOPY;
        if (region.State == MEM_COMMIT && (region.Protect & Readable) != 0 &&
            (region.Protect & PAGE_GUARD) == 0) {
            touch(cursor, region_end);
        }
        cursor = region_end;
    }
#else
    touch(ptr, ptr + size);
#endif
}

HostImporter::HostImporter(const Device& device_, VmaAllocator allocator_)
    : device{device_}, allocator{allocator_} {
    if (!device.IsExtExternalMemoryHostSupported()) {
        return;
    }
    const auto& dld = device.GetDispatchLoader();
    get_properties = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
        dld.vkGetDeviceProcAddr(*device.GetLogical(), "vkGetMemoryHostPointerPropertiesEXT"));
    if (!get_properties) {
        return;
    }
    VkPhysicalDeviceExternalMemoryHostPropertiesEXT host_properties{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT,
        .pNext = nullptr,
        .minImportedHostPointerAlignment = 0,
    };
    VkPhysicalDeviceProperties2 properties2{
        .sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        .pNext = &host_properties,
        .properties = {},
    };
    device.GetPhysical().GetProperties2(properties2);
    min_alignment = host_properties.minImportedHostPointerAlignment;
    if (min_alignment == 0 || !std::has_single_bit(min_alignment)) {
        get_properties = nullptr;
        min_alignment = 0;
    }
}

HostImporter::~HostImporter() {
    CloseFile(udmabuf);
}

bool HostImporter::UseGuestFile(const Common::HostMemory& memory, std::string& error) {
#if defined(__linux__) && !defined(__ANDROID__)
    constexpr u64 PageSize = 4096;
    if (udmabuf >= 0) {
        return true;
    }
    if (!device.IsExtExternalMemoryDmaBufSupported()) {
        error = "VK_EXT_external_memory_dma_buf is not available";
        return false;
    }
    const auto& dld = device.GetDispatchLoader();
    get_fd_properties = reinterpret_cast<PFN_vkGetMemoryFdPropertiesKHR>(
        dld.vkGetDeviceProcAddr(*device.GetLogical(), "vkGetMemoryFdPropertiesKHR"));
    guest_file = memory.BackingFile();
    guest_base = memory.BackingBasePointer();
    guest_size = memory.BackingSize();
    if (!get_fd_properties || guest_file < 0) {
        error = "guest memory has no file to share";
        return false;
    }
    udmabuf = open("/dev/udmabuf", O_RDWR | O_CLOEXEC);
    if (udmabuf < 0) {
        error = fmt::format("/dev/udmabuf: {}", std::strerror(errno));
        return false;
    }
    u64 limit_mb = 64;
    if (std::ifstream limit{"/sys/module/udmabuf/parameters/size_limit_mb"}; limit) {
        u64 value{};
        if (limit >> value && value != 0) {
            limit_mb = value;
        }
    }
    const auto old_alignment = std::exchange(min_alignment, (std::max)(min_alignment, PageSize));
    max_size = limit_mb << 20;
    // One page of guest memory tells whether the driver takes these.
    u32 type_bits{};
    DmaBufGuard probe;
    if (QueryRange(const_cast<u8*>(guest_base), min_alignment, type_bits, probe.fd, error) ==
            VK_SUCCESS &&
        type_bits != 0) {
        return true;
    }
    if (error.empty()) {
        error = "no memory type takes a udmabuf";
    }
    CloseFile(std::exchange(udmabuf, -1));
    min_alignment = old_alignment;
    max_size = (std::numeric_limits<u64>::max)();
#else
    static_cast<void>(memory);
    error = "only Linux has udmabufs";
#endif
    return false;
}

VkResult HostImporter::QueryRange(void* ptr, VkDeviceSize size, u32& type_bits, int& dma_buf,
                                  std::string& error) const {
    const VkDevice logical = *device.GetLogical();
#if defined(__linux__) && !defined(__ANDROID__)
    if (udmabuf >= 0) {
        const u64 offset =
            reinterpret_cast<uintptr_t>(ptr) - reinterpret_cast<uintptr_t>(guest_base);
        if (offset >= guest_size || size > guest_size - offset) {
            error = "the range is not in guest memory's file";
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        const udmabuf_create create{
            .memfd = static_cast<u32>(guest_file),
            .flags = UDMABUF_FLAGS_CLOEXEC,
            .offset = offset,
            .size = size,
        };
        dma_buf = ioctl(udmabuf, UDMABUF_CREATE, &create);
        if (dma_buf < 0) {
            error = fmt::format("UDMABUF_CREATE: {}", std::strerror(errno));
            return VK_ERROR_OUT_OF_DEVICE_MEMORY;
        }
        VkMemoryFdPropertiesKHR properties{
            .sType = VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
            .pNext = nullptr,
            .memoryTypeBits = 0,
        };
        const VkResult result = get_fd_properties(
            logical, VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT, dma_buf, &properties);
        if (result != VK_SUCCESS) {
            error = "vkGetMemoryFdPropertiesKHR failed";
        }
        type_bits = properties.memoryTypeBits;
        return result;
    }
#endif
    static_cast<void>(size);
    static_cast<void>(dma_buf);
    VkMemoryHostPointerPropertiesEXT properties{
        .sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT,
        .pNext = nullptr,
        .memoryTypeBits = 0,
    };
    const VkResult result = get_properties(
        logical, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, ptr, &properties);
    if (result != VK_SUCCESS) {
        error = "vkGetMemoryHostPointerPropertiesEXT failed";
    }
    type_bits = properties.memoryTypeBits;
    return result;
}

VkResult HostImporter::Allocate(void* ptr, VkDeviceSize size, VkBufferUsageFlags usage,
                                u32 type_index, int dma_buf, VkDeviceMemory& out) const {
    const VkMemoryAllocateFlagsInfo address_flags{
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
        .pNext = nullptr,
        .flags = VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
        .deviceMask = 0,
    };
    const void* const next =
        (usage & VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT) != 0 ? &address_flags : nullptr;
    const VkImportMemoryHostPointerInfoEXT pointer_info{
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
        .pNext = next,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
        .pHostPointer = ptr,
    };
    const VkImportMemoryFdInfoKHR file_info{
        .sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
        .pNext = next,
        .handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        .fd = dma_buf,
    };
    const VkMemoryAllocateInfo allocate_info{
        .sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .pNext = dma_buf >= 0 ? static_cast<const void*>(&file_info) : &pointer_info,
        .allocationSize = size,
        .memoryTypeIndex = type_index,
    };
    const VkResult result = device.GetDispatchLoader().vkAllocateMemory(
        *device.GetLogical(), &allocate_info, nullptr, &out);
    if (result != VK_SUCCESS) {
        // Vulkan only owns the descriptor once the import worked.
        CloseFile(dma_buf);
    }
    return result;
}

bool HostImporter::IsAligned(const void* ptr, u64 size) const noexcept {
    if (!Available() || size == 0) {
        return false;
    }
    return reinterpret_cast<uintptr_t>(ptr) % min_alignment == 0 && size % min_alignment == 0;
}

VkResult HostImporter::Import(void* ptr, VkDeviceSize size, VkBufferUsageFlags usage,
                              ImportedBuffer& out, std::string& error) const {
    if (!Available()) {
        error = "VK_EXT_external_memory_host is not available";
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    if (!IsAligned(ptr, size)) {
        error = fmt::format("pointer {:p} / size {:#x} not aligned to {:#x}", static_cast<const void*>(ptr), size,
                            min_alignment);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (size > max_size) {
        error = fmt::format("{:#x} bytes, but one import takes {:#x}", size, max_size);
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    const auto& dld = device.GetDispatchLoader();
    const VkDevice logical = *device.GetLogical();
    MakeResident(static_cast<const u8*>(ptr), size);

    u32 importable_types{};
    DmaBufGuard dma_buf;
    VkResult result = QueryRange(ptr, size, importable_types, dma_buf.fd, error);
    if (result != VK_SUCCESS) {
        return result;
    }

    const VkExternalMemoryBufferCreateInfo external_info{
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .handleTypes = static_cast<VkExternalMemoryHandleTypeFlags>(HandleType()),
    };
    const VkBufferCreateInfo buffer_ci{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &external_info,
        .flags = 0,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    VkBuffer raw_buffer{};
    result = dld.vkCreateBuffer(logical, &buffer_ci, nullptr, &raw_buffer);
    if (result != VK_SUCCESS) {
        error = "vkCreateBuffer failed";
        return result;
    }
    vk::Buffer buffer{raw_buffer, logical, allocator, VK_NULL_HANDLE, {}, false, {}, dld};

    const VkMemoryRequirements requirements =
        device.GetLogical().GetBufferMemoryRequirements(raw_buffer);
    const auto memory_properties = device.GetPhysical().GetMemoryProperties().memoryProperties;
    const u32 candidates = requirements.memoryTypeBits & importable_types;
    u32 type_index = ~0u;
    for (u32 i = 0; i < memory_properties.memoryTypeCount; ++i) {
        if (!(candidates & (1u << i))) {
            continue;
        }
        const VkMemoryPropertyFlags flags = memory_properties.memoryTypes[i].propertyFlags;
        if ((flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
            (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            type_index = i;
            break;
        }
    }
    if (type_index == ~0u) {
        error = fmt::format("no host-coherent memory type (importable types {:#x}, buffer types "
                            "{:#x})",
                            importable_types, requirements.memoryTypeBits);
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    if (requirements.size > size) {
        error = fmt::format("buffer needs {:#x} bytes, only {:#x} imported", requirements.size,
                            size);
        return VK_ERROR_INITIALIZATION_FAILED;
    }

    VkDeviceMemory raw_memory{};
    result = Allocate(ptr, size, usage, type_index, dma_buf.Release(), raw_memory);
    if (result != VK_SUCCESS) {
        error = "vkAllocateMemory (import) failed";
        return result;
    }
    vk::DeviceMemory memory{raw_memory, logical, dld};
    result = dld.vkBindBufferMemory(logical, raw_buffer, raw_memory, 0);
    if (result != VK_SUCCESS) {
        error = "vkBindBufferMemory failed";
        return result;
    }
    out.buffer = std::move(buffer);
    out.memory = std::move(memory);
    out.size = size;
    return VK_SUCCESS;
}

VkResult HostImporter::ImportChunk(u8* ptr, VkDeviceSize size, VkBufferUsageFlags usage,
                                   ImportedChunk& out, std::string& error,
                                   ImportTiming* timing) const {
    using Clock = std::chrono::steady_clock;
    const auto ns_since = [](Clock::time_point begin) {
        return static_cast<u64>(
            std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count());
    };
    if (!Available()) {
        error = "VK_EXT_external_memory_host is not available";
        return VK_ERROR_EXTENSION_NOT_PRESENT;
    }
    if (!IsAligned(ptr, size)) {
        error = fmt::format("chunk {:p} / size {:#x} not aligned to {:#x}", static_cast<const void*>(ptr), size,
                            min_alignment);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    if (size > max_size) {
        error = fmt::format("{:#x} bytes, but one import takes {:#x}", size, max_size);
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    const auto& dld = device.GetDispatchLoader();
    const VkDevice logical = *device.GetLogical();
    auto begin = Clock::now();
    MakeResident(ptr, size);
    if (timing) {
        timing->resident_ns = ns_since(begin);
    }
    begin = Clock::now();
    u32 importable_types{};
    DmaBufGuard dma_buf;
    VkResult result = QueryRange(ptr, size, importable_types, dma_buf.fd, error);
    if (timing) {
        timing->props_ns = ns_since(begin);
    }
    if (result != VK_SUCCESS) {
        return result;
    }
    const VkExternalMemoryBufferCreateInfo external_info{
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .handleTypes = static_cast<VkExternalMemoryHandleTypeFlags>(HandleType()),
    };
    const VkBufferCreateInfo probe_ci{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &external_info,
        .flags = 0,
        .size = min_alignment,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    VkBuffer raw_probe{};
    result = dld.vkCreateBuffer(logical, &probe_ci, nullptr, &raw_probe);
    if (result != VK_SUCCESS) {
        error = "vkCreateBuffer (probe) failed";
        return result;
    }
    vk::Buffer probe{raw_probe, logical, allocator, VK_NULL_HANDLE, {}, false, {}, dld};
    const VkMemoryRequirements requirements =
        device.GetLogical().GetBufferMemoryRequirements(raw_probe);
    const auto memory_properties = device.GetPhysical().GetMemoryProperties().memoryProperties;
    const u32 candidates = requirements.memoryTypeBits & importable_types;
    u32 type_index = ~0u;
    for (u32 i = 0; i < memory_properties.memoryTypeCount; ++i) {
        const VkMemoryPropertyFlags flags = memory_properties.memoryTypes[i].propertyFlags;
        if ((candidates & (1u << i)) && (flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
            (flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            type_index = i;
            break;
        }
    }
    if (type_index == ~0u) {
        error = "no host-coherent memory type for the imported chunk";
        return VK_ERROR_FEATURE_NOT_PRESENT;
    }
    VkDeviceMemory raw_memory{};
    begin = Clock::now();
    result = Allocate(ptr, size, usage, type_index, dma_buf.Release(), raw_memory);
    if (timing) {
        timing->alloc_ns = ns_since(begin);
    }
    if (result != VK_SUCCESS) {
        error = "vkAllocateMemory (chunk import) failed";
        return result;
    }
    out.memory = vk::DeviceMemory{raw_memory, logical, dld};
    out.host = ptr;
    out.size = size;
    out.memory_type_bits = candidates;
    out.type_index = type_index;
    return VK_SUCCESS;
}

VkResult HostImporter::CreateBufferInChunk(const ImportedChunk& chunk, VkDeviceSize offset,
                                           VkDeviceSize size, VkBufferUsageFlags usage,
                                           vk::Buffer& out, std::string& error) const {
    const auto& dld = device.GetDispatchLoader();
    const VkDevice logical = *device.GetLogical();
    const VkExternalMemoryBufferCreateInfo external_info{
        .sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
        .pNext = nullptr,
        .handleTypes = static_cast<VkExternalMemoryHandleTypeFlags>(HandleType()),
    };
    const VkBufferCreateInfo buffer_ci{
        .sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .pNext = &external_info,
        .flags = 0,
        .size = size,
        .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .queueFamilyIndexCount = 0,
        .pQueueFamilyIndices = nullptr,
    };
    VkBuffer raw_buffer{};
    VkResult result = dld.vkCreateBuffer(logical, &buffer_ci, nullptr, &raw_buffer);
    if (result != VK_SUCCESS) {
        error = "vkCreateBuffer failed";
        return result;
    }
    vk::Buffer buffer{raw_buffer, logical, allocator, VK_NULL_HANDLE, {}, false, {}, dld};
    const VkMemoryRequirements requirements =
        device.GetLogical().GetBufferMemoryRequirements(raw_buffer);
    if (!(requirements.memoryTypeBits & (1u << chunk.type_index)) || offset >= chunk.size ||
        (std::max)(size, requirements.size) > chunk.size - offset ||
        (requirements.alignment != 0 && offset % requirements.alignment != 0)) {
        error = fmt::format("pool at chunk offset {:#x} (+{:#x}) does not fit the chunk's memory "
                            "type/alignment {:#x}",
                            offset, size, requirements.alignment);
        return VK_ERROR_INITIALIZATION_FAILED;
    }
    result = dld.vkBindBufferMemory(logical, raw_buffer, *chunk.memory, offset);
    if (result != VK_SUCCESS) {
        error = "vkBindBufferMemory (chunk) failed";
        return result;
    }
    out = std::move(buffer);
    return VK_SUCCESS;
}

bool HostImporter::ProbeSharedMapping(VkBufferUsageFlags usage, std::string& error,
                                      VkResult& out_result) const {
    if (!Available()) {
        error = "VK_EXT_external_memory_host is not available";
        out_result = VK_ERROR_EXTENSION_NOT_PRESENT;
        return false;
    }
#if defined(__linux__) && defined(__NR_memfd_create)
#ifndef MFD_CLOEXEC
    constexpr unsigned int MFD_CLOEXEC = 0x0001U;
#endif
    const VkDeviceSize size = min_alignment;
    const long raw_fd = syscall(__NR_memfd_create, "nvn-import-probe", MFD_CLOEXEC);
    if (raw_fd < 0) {
        out_result = VK_SUCCESS;
        return true;
    }
    const int fd = static_cast<int>(raw_fd);
    if (ftruncate(fd, static_cast<off_t>(size)) != 0) {
        close(fd);
        out_result = VK_SUCCESS;
        return true;
    }
    void* const ptr = mmap(nullptr, static_cast<size_t>(size), PROT_READ | PROT_WRITE, MAP_SHARED,
                           fd, 0);
    if (ptr == MAP_FAILED) {
        close(fd);
        out_result = VK_SUCCESS;
        return true;
    }
    static_cast<volatile u8*>(ptr)[0] = 0;
    ImportedBuffer probe_buf;
    const VkResult result = Import(ptr, size, usage, probe_buf, error);
    probe_buf = {};
    munmap(ptr, static_cast<size_t>(size));
    close(fd);
    out_result = result;
    return result == VK_SUCCESS;
#else
    error.clear();
    out_result = VK_SUCCESS;
    return true;
#endif
}

}
