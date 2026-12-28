// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>

#include "common/host_memory.h"
#include "common/logging.h"
#include "video_core/renderer_vulkan/nvn/nvn_guest_landing.h"

namespace Vulkan::Nvn {

GuestLanding::GuestLanding(const Device& device, VmaAllocator allocator)
    : importer{device, allocator} {}

GuestLanding::~GuestLanding() {
    for (auto& [index, chunk] : chunks) {
        chunk.imported = {};
        if (chunk.host != nullptr) {
            guest->UnpinHostRange(chunk.host, chunk.size);
        }
    }
}

const GuestLanding::Chunk* GuestLanding::Find(Common::HostMemory& memory, u64 index) {
    if (const auto it = chunks.find(index); it != chunks.end()) {
        return it->second.imported.buffer ? &it->second : nullptr;
    }
    if (chunks.size() >= MaxChunks) {
        return nullptr;
    }
    // A refused chunk stays in the map, so it isn't asked for in every frame.
    Chunk& chunk = chunks[index];
    u8* const host = memory.BackingBasePointer() + index * ChunkSize;
    const u64 size = (std::min<u64>)(ChunkSize, memory.BackingSize() - index * ChunkSize);
    if (!memory.PinHostRange(host, size)) {
        return nullptr;
    }
    std::string error;
    const VkResult result =
        importer.Import(host, size, VK_BUFFER_USAGE_TRANSFER_DST_BIT, chunk.imported, error);
    if (result != VK_SUCCESS) {
        chunk.imported = {};
        memory.UnpinHostRange(host, size);
        LOG_WARNING(Render_Vulkan, "[nvn] guest landing: chunk {} refused: {} ({})", index, error,
                    static_cast<int>(result));
        return nullptr;
    }
    chunk.host = host;
    chunk.size = size;
    if (chunks.size() == 1 || chunks.size() % 32 == 0) {
        LOG_INFO(Render_Vulkan, "[nvn] guest landing: {} chunks of guest memory imported",
                 chunks.size());
    }
    return &chunk;
}

bool GuestLanding::Append(Common::HostMemory& memory, const u8* host, u64 size, u64 source_offset,
                          std::vector<Copy>& copies) {
    if (!started) {
        started = true;
        guest = &memory;
        std::string error;
        usable = importer.UseGuestFile(memory, error);
        if (usable) {
            LOG_INFO(Render_Vulkan, "[nvn] guest landing: the GPU writes mirrors back itself");
        } else {
            LOG_INFO(Render_Vulkan, "[nvn] guest landing: off, {}", error);
        }
    }
    const u64 offset = reinterpret_cast<uintptr_t>(host) -
                       reinterpret_cast<uintptr_t>(memory.BackingBasePointer());
    if (!usable || guest != &memory || offset >= memory.BackingSize() ||
        size > memory.BackingSize() - offset) {
        return false;
    }
    const size_t before = copies.size();
    for (u64 done = 0; done < size;) {
        const u64 at = offset + done;
        const Chunk* const chunk = Find(memory, at / ChunkSize);
        if (chunk == nullptr) {
            copies.resize(before);
            return false;
        }
        const u64 length = (std::min)(size - done, ChunkSize - at % ChunkSize);
        copies.push_back({*chunk->imported.buffer,
                          {.srcOffset = source_offset + done,
                           .dstOffset = at % ChunkSize,
                           .size = length}});
        done += length;
    }
    return true;
}

}
