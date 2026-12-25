// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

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

TEST_CASE("Nx2ComputeWrites: an unplaced shader has every reason", "[video_core]") {
    InvalidateAll();
    Shader::Info info{};
    info.storage_buffers_descriptors.push_back(Buffer(0x10, true));
    info.storage_buffers_descriptors.push_back(Buffer(0x20, false));
    const Schema plain = Published(0x1000, info);
    CHECK(plain.placeable);
    CHECK(plain.why == 0);
    CHECK(plain.count == 1);

    info.stores_global_memory = true;
    const Schema global = Published(0x1100, info);
    CHECK_FALSE(global.placeable);
    CHECK(global.why == GlobalStores);
    CHECK(UnplacedText(global.why) == "stores through global pointers");

    Shader::ImageBufferDescriptor image{};
    image.is_written = true;
    info.image_buffer_descriptors.push_back(image);
    for (u32 index = 0; index < MaxWrittenSsbos; ++index) {
        info.storage_buffers_descriptors.push_back(Buffer(0x30 + index * 0x10, true));
    }
    const std::vector<std::pair<u32, u32>> nulls(MaxNullPointerSlots + 1, {0, 8});
    const Schema all = Published(0x1200, info, nulls);
    CHECK_FALSE(all.placeable);
    CHECK(all.why == (GlobalStores | ImageBuffer | NullPointers | Buffers));

    const Schema most = Published(0x1300, Shader::Info{},
                                  std::vector<std::pair<u32, u32>>(MaxNullPointerSlots, {0, 8}));
    CHECK(most.placeable);
    CHECK(most.null_count == MaxNullPointerSlots);
}

TEST_CASE("Nx2ComputeWrites: a written binding reaches as far as the back's", "[video_core]") {
    constexpr u64 Large = u64{1} << 32;
    constexpr u64 Bare = u64{8} << 20;
    // Its last byte is on the page after the one 8 MiB past the block.
    CHECK((0x10000000 + WrittenBindingSize(0x10000004, 0, Large) - 1) >> 12 ==
          (0x10000004 + Bare - 1) >> 12);
    for (u64 pointer = 0x10000000; pointer < 0x10001000; pointer += 4) {
        for (const u64 next : {u64{0}, u64{0x100}, Bare + 4, u64{64} << 20, u64{1} << 33}) {
            const u64 size = next > Bare && next < Large ? next : Bare;
            REQUIRE((pointer & ~u64{0xff}) + WrittenBindingSize(pointer, next, Large) ==
                    pointer + size);
        }
    }
    CHECK(WrittenBindingSize(0x10000004, 0, 0x100) == 0x104);
    CHECK(WrittenBindingSize(0x10000004, 0x2000000, 0x1000) == 0x1004);
    CHECK(WrittenBindingSize(0x10000004, 0, 0) == 0);
}
