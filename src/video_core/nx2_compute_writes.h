// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <mutex>
#include <span>
#include <string>
#include <unordered_set>
#include <utility>

#include "common/common_types.h"
#include "common/logging.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/nx2_profile.h"

namespace VideoCommon::Nx2ComputeWrites {

static constexpr size_t MaxWrittenSsbos = 16;
static constexpr size_t MaxNullPointerSlots = 8;
static constexpr size_t TableSets = 2048;
static constexpr size_t TableWays = 2;

struct WrittenSsboSlot {
    u8 cbuf_index{};
    u16 cbuf_offset{};
    u32 indirect_offset{~0U};
    Shader::StorageWriteExtent write_extent{};
};

struct NullPointerSlot {
    u8 cbuf_index{};
    u16 cbuf_offset{};
};

/// Why the front can't tell where a shader writes: all that apply.
enum Unplaced : u8 {
    GlobalStores = 1 << 0, ///< It stores through global pointers
    ImageBuffer = 1 << 1,  ///< It writes a texture buffer
    NullPointers = 1 << 2, ///< Too many pointers were null when it was translated, or out of reach
    Buffers = 1 << 3,      ///< Too many written storage buffers, or one out of the front's reach
};

[[nodiscard]] inline std::string UnplacedText(u8 why) {
    static constexpr std::array<const char*, 4> names{
        "stores through global pointers", "writes a texture buffer", "null pointers",
        "too many or unreachable storage buffers"};
    std::string text;
    for (size_t bit = 0; bit < names.size(); ++bit) {
        if (((why >> bit) & 1) != 0) {
            text += text.empty() ? "" : ", ";
            text += names[bit];
        }
    }
    return text;
}

struct Schema {
    u64 address_space{};
    u64 code_addr{};
    u64 generation{};
    bool placeable{};
    u8 why{}; ///< Unplaced bits; 0 if placeable
    u8 count{};
    u8 null_count{};
    std::array<WrittenSsboSlot, MaxWrittenSsbos> slots{};
    std::array<NullPointerSlot, MaxNullPointerSlots> null_slots{};
};

struct Slot {
    std::atomic<u32> seq{0};
    Schema data{};
};

struct Table {
    std::atomic<u64> generation{1};
    std::array<std::array<Slot, TableWays>, TableSets> sets{};
};

[[nodiscard]] inline Table& GetTable() {
    static Table table;
    return table;
}

[[nodiscard]] inline u64 Generation() noexcept {
    return GetTable().generation.load(std::memory_order_acquire);
}

inline void InvalidateAll() noexcept {
    GetTable().generation.fetch_add(1, std::memory_order_release);
}

/// How far the back may bind a native program's written storage buffer, from the 256-byte block of
/// `pointer` on (BufferCache::StorageBufferBinding, which counts from the pointer itself).
/// `next_qword` is the word after the pointer, `layout_size` how far the mapping goes from it.
[[nodiscard]] constexpr u64 WrittenBindingSize(u64 pointer, u64 next_qword, u64 layout_size) {
    const u64 bare = std::min<u64>(layout_size, u64{8} << 20);
    const u64 declared = next_qword <= std::min<u64>(layout_size, ~u32{0}) ? next_qword : 0;
    const u64 size =
        declared > bare ? std::min<u64>(declared, (u64{1} << 30) - (u64{64} << 10)) : bare;
    return size == 0 ? 0 : (pointer & 0xff) + size;
}

[[nodiscard]] inline size_t SetIndex(u64 address_space, u64 code_addr) noexcept {
    const u64 h = (code_addr ^ (address_space * 0x9E3779B97F4A7C15ULL)) * 0xBF58476D1CE4E5B9ULL;
    return static_cast<size_t>((h >> 32) & (TableSets - 1));
}

/// With EDEN_NX2_GPU_PROFILE=1: one line per unplaced shader, by the address the list writer
/// waits name (ListWaitTrace), again only if the reasons change.
inline void LogUnplaced(const Schema& schema, const Shader::Info& info, size_t null_pointers) {
    static std::mutex mutex;
    static std::unordered_set<u64> logged;
    {
        std::scoped_lock lock{mutex};
        if (logged.size() >= 4096 || !logged.insert((schema.code_addr << 4) | schema.why).second) {
            return;
        }
    }
    LOG_INFO(HW_GPU,
             "Unplaced compute shader {:#x}: {} ({} of {} storage buffers written, {} null "
             "pointers); command lists after it wait for it",
             schema.code_addr, UnplacedText(schema.why),
             std::ranges::count_if(info.storage_buffers_descriptors,
                                   &Shader::StorageBufferDescriptor::is_written),
             info.storage_buffers_descriptors.size(), null_pointers);
}

inline void Publish(u64 address_space, u64 code_addr, const Shader::Info& info,
                    std::span<const std::pair<u32, u32>> null_pointer_slots) noexcept {
    Schema schema{};
    schema.address_space = address_space;
    schema.code_addr = code_addr;
    schema.generation = Generation();
    if (info.stores_global_memory) {
        schema.why |= GlobalStores;
    }
    if (std::ranges::any_of(info.image_buffer_descriptors,
                            &Shader::ImageBufferDescriptor::is_written)) {
        schema.why |= ImageBuffer;
    }
    for (const auto& [cbuf_index, cbuf_offset] : null_pointer_slots) {
        if (cbuf_index >= 8 || cbuf_offset > 0xffffU || schema.null_count >= MaxNullPointerSlots) {
            schema.why |= NullPointers;
            break;
        }
        schema.null_slots[schema.null_count++] = NullPointerSlot{
            .cbuf_index = static_cast<u8>(cbuf_index),
            .cbuf_offset = static_cast<u16>(cbuf_offset),
        };
    }
    for (const auto& desc : info.storage_buffers_descriptors) {
        if (!desc.is_written) {
            continue;
        }
        if (desc.count != 1 || desc.cbuf_index >= 8 || schema.count >= MaxWrittenSsbos) {
            schema.why |= Buffers;
            break;
        }
        schema.slots[schema.count++] = WrittenSsboSlot{
            .cbuf_index = static_cast<u8>(desc.cbuf_index),
            .cbuf_offset = static_cast<u16>(desc.cbuf_offset),
            .indirect_offset = desc.indirect_offset,
            .write_extent = desc.write_extent,
        };
    }
    schema.placeable = schema.why == 0;
    if (!schema.placeable && Nx2Profile::Enabled()) {
        LogUnplaced(schema, info, null_pointer_slots.size());
    }

    auto& set = GetTable().sets[SetIndex(address_space, code_addr)];
    size_t target = 0;
    for (size_t w = 0; w < TableWays; ++w) {
        const Schema& cur = set[w].data;
        if (cur.generation != schema.generation ||
            (cur.address_space == address_space && cur.code_addr == code_addr)) {
            target = w;
            break;
        }
        target = (w + 1) % TableWays;
    }
    Slot& slot = set[target];
    const u32 seq = slot.seq.load(std::memory_order_relaxed);
    slot.seq.store(seq + 1, std::memory_order_release);
    slot.data = schema;
    slot.seq.store(seq + 2, std::memory_order_release);
}

[[nodiscard]] inline bool Lookup(u64 address_space, u64 code_addr, Schema& out) noexcept {
    const u64 gen = Generation();
    const auto& set = GetTable().sets[SetIndex(address_space, code_addr)];
    for (size_t w = 0; w < TableWays; ++w) {
        const Slot& slot = set[w];
        const u32 seq0 = slot.seq.load(std::memory_order_acquire);
        if ((seq0 & 1U) != 0) {
            continue;
        }
        const Schema copy = slot.data;
        std::atomic_thread_fence(std::memory_order_acquire);
        if (slot.seq.load(std::memory_order_relaxed) != seq0) {
            continue;
        }
        if (copy.generation == gen && copy.address_space == address_space &&
            copy.code_addr == code_addr) {
            out = copy;
            return true;
        }
    }
    return false;
}

} // namespace VideoCommon::Nx2ComputeWrites
