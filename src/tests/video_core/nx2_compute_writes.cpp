// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <random>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/nx2_compute_writes.h"

using namespace VideoCommon::Nx2ComputeWrites;

namespace {
Schema Published(u64 code, const Shader::Info& info,
                 const std::vector<std::pair<u32, u32>>& nulls = {}) {
    Publish(7, code, info, nulls);
    Schema schema;
    REQUIRE(Lookup(7, code, schema));
    return schema;
}

Shader::StorageBufferDescriptor Buffer(u32 offset, bool written) {
    return {.cbuf_index = 1, .cbuf_offset = offset, .count = 1, .is_written = written};
}
} // namespace

TEST_CASE("Nx2ComputeWrites: global stores are told apart and list every buffer they may reach",
          "[video_core]") {
    InvalidateAll();
    Shader::Info info{};
    info.storage_buffers_descriptors.push_back(Buffer(0x10, true));
    info.storage_buffers_descriptors.push_back(Buffer(0x20, false));
    const Schema plain = Published(0x1000, info);
    CHECK(plain.placeable);
    CHECK_FALSE(plain.global_placeable);
    CHECK(plain.count == 1);

    info.stores_global_memory = true;
    info.storage_buffers_descriptors.push_back(Buffer(0x30, true));
    const Schema global = Published(0x1100, info);
    CHECK_FALSE(global.placeable);
    CHECK(global.global_placeable);
    CHECK(global.why == Unplaced::GlobalStores);
    REQUIRE(global.count == 2);
    CHECK(global.slots[0].cbuf_offset == 0x10);
    CHECK(global.slots[1].cbuf_offset == 0x30);
}

TEST_CASE("Nx2ComputeWrites: a global store with writes the front can't place stays unplaced",
          "[video_core]") {
    InvalidateAll();
    Shader::Info info{};
    info.stores_global_memory = true;
    info.storage_buffers_descriptors.push_back(Buffer(0x10, true));
    SECTION("a texture buffer") {
        Shader::ImageBufferDescriptor image{};
        image.is_written = true;
        info.image_buffer_descriptors.push_back(image);
        const Schema schema = Published(0x2000, info);
        CHECK_FALSE(schema.global_placeable);
        CHECK(schema.why == Unplaced::ImageBuffer);
    }
    SECTION("a packed descriptor") {
        info.storage_buffers_descriptors[0].is_bindless_cbuf = true;
        const Schema schema = Published(0x2000, info);
        CHECK_FALSE(schema.global_placeable);
        CHECK(schema.why == Unplaced::Buffers);
    }
    SECTION("too many null pointers") {
        const Schema schema = Published(
            0x2000, info, std::vector<std::pair<u32, u32>>(MaxNullPointerSlots + 1, {0, 8}));
        CHECK_FALSE(schema.global_placeable);
        CHECK(schema.why == Unplaced::NullPointers);
    }
}

TEST_CASE("Nx2ComputeWrites: no written buffer is left out of a placeable schema", "[video_core]") {
    InvalidateAll();
    std::mt19937 random{1};
    for (u32 round = 0; round < 4000; ++round) {
        Shader::Info info{};
        info.stores_global_memory = random() % 2 != 0;
        const u32 buffers = random() % 40;
        for (u32 index = 0; index < buffers; ++index) {
            auto buffer = Buffer(index * 0x10, random() % 4 != 0);
            buffer.cbuf_index = random() % 64 == 0 ? 9 : random() % 8;
            buffer.is_bindless_cbuf = info.stores_global_memory && random() % 64 == 0;
            info.storage_buffers_descriptors.push_back(buffer);
        }
        const Schema schema = Published(0x3000 + u64{round} * 0x100, info);
        REQUIRE_FALSE((schema.placeable && schema.global_placeable));
        REQUIRE_FALSE((schema.placeable && info.stores_global_memory));
        if (!schema.placeable && !schema.global_placeable) {
            continue;
        }
        size_t slot = 0;
        for (const auto& buffer : info.storage_buffers_descriptors) {
            if (!buffer.is_written) {
                continue;
            }
            REQUIRE(slot < schema.count);
            REQUIRE(schema.slots[slot].cbuf_index == buffer.cbuf_index);
            REQUIRE(schema.slots[slot].cbuf_offset == buffer.cbuf_offset);
            REQUIRE_FALSE(buffer.is_bindless_cbuf);
            ++slot;
        }
        REQUIRE(slot == schema.count);
    }
}
