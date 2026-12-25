// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <span>
#include <utility>

#include "common/common_types.h"
#include "shader_recompiler/shader_info.h"
#include "video_core/live_switch.h"

namespace VideoCommon::Nx2ComputeWrites {

/// EDEN_NX2_PLACE_GLOBAL_WRITES=1: dispatches whose shader stores through global pointers count as
/// writing the storage buffers they may reach, as other shaders do, not any memory. Such a store
/// goes through a bound storage buffer or nowhere (EmitContext::DefineGlobalMemoryFunctions),
/// and the pages the back marks as GPU-written, which is all a command list's wait is for, are those
/// of the buffers marked as written (MarkRoutedGlobalWriteDescriptors).
[[nodiscard]] inline LiveSwitch& PlaceGlobalWritesSwitch() {
    static LiveSwitch place{"EDEN_NX2_PLACE_GLOBAL_WRITES"};
    return place;
}
/// Dispatches placed only because of the switch, always counted.
inline std::atomic<u64> g_global_writes_placed{};
/// EDEN_NX2_PLACE_GLOBAL_VERIFY=1: command lists still wait for those dispatches, and it counts the
/// lists that turn out to be on pages one of them wrote although no placed range told so.
[[nodiscard]] inline bool VerifiesPlacing() {
    static const bool verify = [] {
        const char* const value = std::getenv("EDEN_NX2_PLACE_GLOBAL_VERIFY");
        return value != nullptr && value[0] == '1';
    }();
    return verify;
}

/// Written storage buffers of a shader without global stores; more leave it unplaced.
static constexpr size_t MaxPlainSsbos = 16;
static constexpr size_t MaxWrittenSsbos = 32;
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

/// Why the front can't tell where a shader writes.
enum class Unplaced : u8 {
    No,
    GlobalStores, ///< Stores through global pointers: see PlaceGlobalWritesSwitch
    ImageBuffer,  ///< A written texture buffer
    NullPointers, ///< Too many pointers that were null when it was translated
    Buffers,      ///< Too many written storage buffers, or one the front can't decode
};

struct Schema {
    u64 address_space{};
    u64 code_addr{};
    u64 generation{};
    bool placeable{};
    /// Not placeable, but `slots` and `null_slots` hold all it writes: PlaceGlobalWritesSwitch.
    bool global_placeable{};
    Unplaced why{};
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

[[nodiscard]] inline size_t SetIndex(u64 address_space, u64 code_addr) noexcept {
    const u64 h = (code_addr ^ (address_space * 0x9E3779B97F4A7C15ULL)) * 0xBF58476D1CE4E5B9ULL;
    return static_cast<size_t>((h >> 32) & (TableSets - 1));
}

inline void Publish(u64 address_space, u64 code_addr, const Shader::Info& info,
                    std::span<const std::pair<u32, u32>> null_pointer_slots) noexcept {
    Schema schema{};
    schema.address_space = address_space;
    schema.code_addr = code_addr;
    schema.generation = Generation();
    const auto fail = [&schema](Unplaced why) {
        if (schema.why == Unplaced::No || schema.why == Unplaced::GlobalStores) {
            schema.why = why;
        }
    };
    if (info.stores_global_memory) {
        schema.why = Unplaced::GlobalStores;
    }
    if (std::ranges::any_of(info.image_buffer_descriptors,
                            &Shader::ImageBufferDescriptor::is_written)) {
        fail(Unplaced::ImageBuffer);
    }
    for (const auto& [cbuf_index, cbuf_offset] : null_pointer_slots) {
        if (cbuf_index >= 8 || cbuf_offset > 0xffffU || schema.null_count >= MaxNullPointerSlots) {
            fail(Unplaced::NullPointers);
            break;
        }
        schema.null_slots[schema.null_count++] = NullPointerSlot{
            .cbuf_index = static_cast<u8>(cbuf_index),
            .cbuf_offset = static_cast<u16>(cbuf_offset),
        };
    }
    const size_t max_ssbos = info.stores_global_memory ? MaxWrittenSsbos : MaxPlainSsbos;
    for (const auto& desc : info.storage_buffers_descriptors) {
        if (!desc.is_written) {
            continue;
        }
        // Any routed store marks every buffer it may reach as written, bindless constant buffers
        // too, whose descriptors are packed differently.
        if (desc.count != 1 || desc.cbuf_index >= 8 || schema.count >= max_ssbos ||
            (info.stores_global_memory && (desc.is_bindless_cbuf || desc.cbuf_offset > 0xffffU))) {
            fail(Unplaced::Buffers);
            break;
        }
        schema.slots[schema.count++] = WrittenSsboSlot{
            .cbuf_index = static_cast<u8>(desc.cbuf_index),
            .cbuf_offset = static_cast<u16>(desc.cbuf_offset),
            .indirect_offset = desc.indirect_offset,
            .write_extent = desc.write_extent,
        };
    }
    schema.placeable = schema.why == Unplaced::No;
    schema.global_placeable = schema.why == Unplaced::GlobalStores;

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
