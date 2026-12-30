// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/nvn/nvn_pool_chunks.h"

namespace {

using Vulkan::Nvn::PoolChunks;

constexpr u64 Chunk = PoolChunks::ChunkBytes;

std::vector<u64> Missing(const PoolChunks& chunks, u64 offset, u64 size) {
    std::vector<u64> out;
    chunks.ForEachMissing(offset, size, [&](u64 chunk) { out.push_back(chunk); });
    return out;
}

} // namespace

TEST_CASE("Pool chunks cover every byte of a range", "[video_core][nvn_pool_chunks]") {
    const PoolChunks chunks{8 * Chunk};
    CHECK(Missing(chunks, 0, 1) == std::vector<u64>{0});
    CHECK(Missing(chunks, Chunk - 1, 1) == std::vector<u64>{0});
    CHECK(Missing(chunks, Chunk - 1, 2) == std::vector<u64>{0, 1});
    CHECK(Missing(chunks, Chunk, Chunk) == std::vector<u64>{1});
    CHECK(Missing(chunks, Chunk + 1, Chunk) == std::vector<u64>{1, 2});
    CHECK(Missing(chunks, 3 * Chunk, 0).empty());
}

TEST_CASE("Pool chunks clamp ranges to the pool", "[video_core][nvn_pool_chunks]") {
    const PoolChunks chunks{2 * Chunk + 1};
    CHECK(chunks.Size() == 3 * Chunk);
    CHECK(Missing(chunks, 2 * Chunk, ~u64{0}) == std::vector<u64>{2});
    CHECK(Missing(chunks, 0, ~u64{0}) == std::vector<u64>{0, 1, 2});
    CHECK(Missing(chunks, 3 * Chunk, 1).empty());
    CHECK(Missing(chunks, ~u64{0}, 1).empty());
}

TEST_CASE("Pool chunks keep their memory once they have it", "[video_core][nvn_pool_chunks]") {
    PoolChunks chunks{4 * Chunk};
    CHECK(chunks.CommittedBytes() == 0);
    chunks.Commit(1);
    chunks.Commit(1);
    CHECK(chunks.CommittedBytes() == Chunk);
    CHECK(Missing(chunks, 0, 4 * Chunk) == std::vector<u64>{0, 2, 3});
    chunks.Commit(0);
    chunks.Commit(2);
    chunks.Commit(3);
    CHECK(Missing(chunks, 0, 4 * Chunk).empty());
    CHECK(chunks.CommittedBytes() == chunks.Size());
}
