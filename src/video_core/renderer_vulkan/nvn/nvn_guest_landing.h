// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "common/common_types.h"
#include "video_core/renderer_vulkan/nvn/nvn_host_import.h"

namespace Vulkan::Nvn {

/// Where the driver takes no pointers to guest memory, pools live in device-local mirrors and what
/// the GPU wrote has to get back to the guest. This lets the GPU write it there itself, through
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

    /// Replay thread. Appends the copies from source_offset of a mirror to [host, host + size) of
    /// guest memory. False, with nothing appended, when a part of it can't be reached.
    [[nodiscard]] bool Append(Common::HostMemory& memory, const u8* host, u64 size,
                              u64 source_offset, std::vector<Copy>& copies);

private:
    static constexpr u64 ChunkSize = u64{2} << 20;
    /// Imported pages stay in memory for as long as the game runs.
    static constexpr size_t MaxChunks = (u64{1} << 30) / ChunkSize;

    struct Chunk {
        ImportedBuffer imported;
        const u8* host{};
        u64 size{};
    };

    [[nodiscard]] const Chunk* Find(Common::HostMemory& memory, u64 index);

    HostImporter importer;
    Common::HostMemory* guest{};
    std::unordered_map<u64, Chunk> chunks;
    bool started{};
    bool usable{};
};

}
