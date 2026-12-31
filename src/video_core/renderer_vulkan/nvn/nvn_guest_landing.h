// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "common/common_types.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Common {
class HostMemory;
}

namespace Vulkan {
class Device;
}

namespace Vulkan::Nvn {

/// Where the driver takes no pointers to guest memory, pools live in device-local mirrors and what
/// the GPU wrote has to get back to the guest. On Linux the GPU can write it there itself, through
/// udmabufs of guest memory, instead of a CPU thread copying it while the guest waits.
class GuestLanding {
public:
    struct Copy {
        VkBuffer destination;
        VkBufferCopy region;
    };

    GuestLanding(const Device& device, VmaAllocator allocator);
    ~GuestLanding();

    GuestLanding(const GuestLanding&) = delete;
    GuestLanding& operator=(const GuestLanding&) = delete;

    /// Replay thread. Whether the GPU can reach guest memory at all. The first call finds out.
    [[nodiscard]] bool Usable(Common::HostMemory& memory);

    /// Replay thread. Appends the copies from source_offset of a mirror to [host, host + size) of
    /// guest memory. False, with nothing appended, when a part of it can't be reached.
    [[nodiscard]] bool Append(Common::HostMemory& memory, const u8* host, u64 size,
                              u64 source_offset, std::vector<Copy>& copies);

private:
    static constexpr u64 ChunkSize = u64{2} << 20;
    /// Imported pages stay in memory for as long as the game runs.
    static constexpr size_t MaxChunks = (u64{512} << 20) / ChunkSize;

    struct Chunk {
        vk::DeviceMemory memory;
        vk::Buffer buffer;
        const u8* host{};
        u64 size{};
    };

    [[nodiscard]] bool Start(Common::HostMemory& memory, std::string& error);
    [[nodiscard]] bool Import(u64 offset, u64 size, Chunk& chunk, std::string& error) const;
    [[nodiscard]] const Chunk* Find(u64 index);

    const Device& device;
    VmaAllocator allocator;
    PFN_vkGetMemoryFdPropertiesKHR get_fd_properties{};
    Common::HostMemory* guest{};
    int udmabuf{-1};
    std::unordered_map<u64, Chunk> chunks;
    bool started{};
    bool usable{};
};

} // namespace Vulkan::Nvn
