// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/nvn/nvn_readback_order.h"

using Vulkan::Nvn::KeepLastWrites;
using Vulkan::Nvn::ReadbackWrite;
using Writes = std::vector<ReadbackWrite>;

namespace {
constexpr size_t Pools = 3;
constexpr size_t Bytes = 96;
/// Where each pool starts in guest memory: all of them share some of it.
constexpr std::array<size_t, Pools> Start{0, 0, 32};
using Memory = std::array<int, Bytes + 32>;

template <typename Func>
void ForEachByte(const ReadbackWrite& write, Func&& func) {
    if (write.row_count == 0) {
        for (u64 at = write.begin; at < write.end; ++at) {
            func(at);
        }
        return;
    }
    for (u32 row = 0; row < write.row_count; ++row) {
        const u64 at = write.begin + row * write.row_stride;
        for (u64 i = 0; i < write.row_bytes && at + i < write.end; ++i) {
            func(at + i);
        }
    }
}

/// Runs the writes, lands the mirrors as they are at the end, and compares with the last writers.
bool NewestOnTop(Writes writes) {
    std::array<std::array<int, Bytes>, Pools> mirrors{};
    Memory expected{};
    int value = 0;
    for (const ReadbackWrite& write : writes) {
        ++value;
        ForEachByte(write, [&](u64 at) {
            mirrors[write.pool][at] = value;
            expected[Start[write.pool] + at] = value;
        });
    }
    KeepLastWrites(writes);
    Memory landed{};
    for (const ReadbackWrite& write : writes) {
        ForEachByte(write,
                    [&](u64 at) { landed[Start[write.pool] + at] = mirrors[write.pool][at]; });
    }
    return landed == expected;
}
} // Anonymous namespace

TEST_CASE("KeepLastWrites: pools that share memory land in order", "[nvn]") {
    // The later pool has the lower serial.
    REQUIRE(NewestOnTop({{1, 0, 8}, {0, 0, 8}}));
    REQUIRE(NewestOnTop({{0, 0, 8}, {1, 0, 8}}));
    // The first pool goes on after the second wrote.
    REQUIRE(NewestOnTop({{0, 0, 8}, {1, 0, 8}, {0, 8, 16}}));
    REQUIRE(NewestOnTop({{0, 0, 8}, {1, 0, 8}, {0, 0, 8}}));
    // Rows and whole ranges.
    REQUIRE(NewestOnTop({{0, 0, 32, 4, 8, 4}, {1, 0, 32}, {0, 0, 32, 4, 8, 4}}));
    REQUIRE(NewestOnTop({{0, 0, 32}, {1, 0, 32, 4, 8, 4}}));
    REQUIRE(NewestOnTop({{1, 0, 32, 4, 8, 4}, {0, 0, 32}}));
}

TEST_CASE("KeepLastWrites: copies nothing twice", "[nvn]") {
    Writes writes{{0, 0, 8}, {1, 0, 8}, {0, 0, 8}, {0, 16, 24}, {0, 8, 16}};
    KeepLastWrites(writes);
    REQUIRE(writes == Writes{{1, 0, 8}, {0, 0, 24}});

    // Only what the later write left.
    writes = {{0, 0, 32}, {1, 0, 8}, {0, 8, 16}};
    KeepLastWrites(writes);
    REQUIRE(writes == Writes{{0, 0, 8}, {0, 16, 32}, {1, 0, 8}, {0, 8, 16}});

    writes = {{0, 0, 32, 4, 8, 4}, {0, 0, 32, 4, 8, 4}, {1, 0, 32, 4, 8, 4}, {1, 0, 64}, {0, 4, 4}};
    KeepLastWrites(writes);
    REQUIRE(writes == Writes{{0, 0, 32, 4, 8, 4}, {1, 0, 64}});
}

TEST_CASE("KeepLastWrites: random writes", "[nvn]") {
    std::mt19937 random{11};
    for (int round = 0; round < 3000; ++round) {
        Writes writes;
        const size_t count = 1 + random() % 24;
        while (writes.size() < count) {
            const u64 pool = random() % Pools;
            if (random() % 4 == 0) {
                const u32 rows = 1 + random() % 4;
                const u64 stride = 4 + random() % 8;
                const u64 bytes = 1 + random() % stride;
                const u64 size = (rows - 1) * stride + bytes;
                const u64 begin = random() % (Bytes - size);
                writes.push_back({pool, begin, begin + size, bytes, stride, rows});
            } else {
                const u64 begin = random() % (Bytes - 24);
                writes.push_back({pool, begin, begin + random() % 24});
            }
        }
        REQUIRE(NewestOnTop(writes));
    }
}
