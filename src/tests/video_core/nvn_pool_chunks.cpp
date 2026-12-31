// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/nvn/nvn_pool_chunks.h"

namespace {

using Vulkan::Nvn::PoolChunks;
using Run = PoolChunks::Run;

constexpr u64 Chunk = PoolChunks::ChunkBytes;

/// Gives the range memory as the renderer does and returns what was added.
std::vector<Run> Use(PoolChunks& chunks, u64 offset, u64 size) {
    std::vector<Run> added;
    while (const auto run = chunks.FirstMissing(offset, size)) {
        added.push_back(*run);
        chunks.Commit(*run);
    }
    return added;
}

} // namespace

TEST_CASE("Pool chunks cover every byte of a range", "[video_core][nvn_pool_chunks]") {
    const PoolChunks chunks{8 * Chunk};
    CHECK(chunks.FirstMissing(0, 1) == Run{0, 1});
    CHECK(chunks.FirstMissing(Chunk - 1, 1) == Run{0, 1});
    CHECK(chunks.FirstMissing(Chunk - 1, 2) == Run{0, 2});
    CHECK(chunks.FirstMissing(Chunk, Chunk) == Run{1, 1});
    CHECK(chunks.FirstMissing(Chunk + 1, Chunk) == Run{1, 2});
    CHECK_FALSE(chunks.FirstMissing(3 * Chunk, 0));
}

TEST_CASE("Pool chunks clamp ranges to the pool", "[video_core][nvn_pool_chunks]") {
    const PoolChunks chunks{2 * Chunk + 1};
    CHECK(chunks.Size() == 3 * Chunk);
    CHECK(chunks.FirstMissing(2 * Chunk, ~u64{0}) == Run{2, 1});
    CHECK(chunks.FirstMissing(0, ~u64{0}) == Run{0, 3});
    CHECK_FALSE(chunks.FirstMissing(3 * Chunk, 1));
    CHECK_FALSE(chunks.FirstMissing(~u64{0}, 1));
}

TEST_CASE("Pool chunks are added once", "[video_core][nvn_pool_chunks]") {
    PoolChunks chunks{8 * Chunk};
    CHECK(Use(chunks, Chunk, Chunk) == std::vector<Run>{{1, 1}});
    CHECK(Use(chunks, Chunk, Chunk).empty());
    CHECK(Use(chunks, 3 * Chunk, 1) == std::vector<Run>{{3, 1}});
    CHECK(Use(chunks, 0, 5 * Chunk) == std::vector<Run>{{0, 1}, {2, 1}, {4, 1}});
    CHECK(Use(chunks, 0, 5 * Chunk).empty());
    CHECK(chunks.FirstMissing(0, 8 * Chunk) == Run{5, 3});
}

TEST_CASE("Pool chunks split long runs", "[video_core][nvn_pool_chunks]") {
    PoolChunks chunks{10 * Chunk};
    CHECK(Use(chunks, 0, ~u64{0}) == std::vector<Run>{{0, 4}, {4, 4}, {8, 2}});
}

TEST_CASE("A new pool starts without memory", "[video_core][nvn_pool_chunks]") {
    PoolChunks chunks{4 * Chunk};
    Use(chunks, 0, 4 * Chunk);
    chunks = PoolChunks{4 * Chunk};
    CHECK(Use(chunks, 0, 4 * Chunk) == std::vector<Run>{{0, 4}});
}
