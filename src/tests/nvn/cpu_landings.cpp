// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/nvn/nvn_cpu_landings.h"

using Vulkan::Nvn::CpuLandings;

namespace {
constexpr u64 KiB = 1024;
constexpr u64 MinSize = 64 * KiB;
} // Anonymous namespace

TEST_CASE("CpuLandings: a small write in flight keeps its bytes in order", "[nvn]") {
    CpuLandings landings;
    std::vector<CpuLandings::Part> parts;
    // Submission 1 has the CPU write four bytes, submission 2 lands over them.
    landings.Note(1, {{128 * KiB, 128 * KiB + 4}});
    landings.Split(0, 256 * KiB, MinSize, {}, parts);
    REQUIRE(parts.size() == 3);
    REQUIRE((parts[0].by_gpu && parts[0].begin == 0 && parts[0].end == 128 * KiB));
    REQUIRE((!parts[1].by_gpu && parts[1].begin == 128 * KiB && parts[1].end == 128 * KiB + 4));
    REQUIRE((parts[2].by_gpu && parts[2].begin == 128 * KiB + 4 && parts[2].end == 256 * KiB));

    landings.Forget(1);
    landings.Split(0, 256 * KiB, MinSize, {}, parts);
    REQUIRE(parts.size() == 1);
    REQUIRE(parts[0].by_gpu);
}

TEST_CASE("CpuLandings: what is left over and small stays on the CPU", "[nvn]") {
    CpuLandings landings;
    std::vector<CpuLandings::Part> parts;
    landings.Note(1, {{32 * KiB, 32 * KiB + 4}});
    landings.Split(0, 64 * KiB, MinSize, {}, parts);
    REQUIRE(parts.size() == 1);
    REQUIRE_FALSE(parts[0].by_gpu);
    REQUIRE((parts[0].begin == 0 && parts[0].end == 64 * KiB));
}

TEST_CASE("CpuLandings: the GPU never gets a pending byte", "[nvn]") {
    constexpr u64 Size = 1024 * KiB;
    std::mt19937 random{11};
    for (int round = 0; round < 200; ++round) {
        CpuLandings landings;
        std::vector<std::pair<u64, CpuLandings::Range>> noted;
        for (u64 seq = 0; seq < 3; ++seq) {
            std::vector<CpuLandings::Range> ranges;
            for (u32 i = random() % 6; i != 0; --i) {
                const u64 begin = random() % Size;
                const u64 end = (std::min)(begin + random() % (40 * KiB), Size);
                ranges.emplace_back(begin, end);
                noted.emplace_back(seq, ranges.back());
            }
            landings.Note(seq, ranges);
        }
        const u64 gone = random() % 3;
        landings.Forget(gone);
        const u64 begin = random() % (Size / 2);
        const u64 end = begin + 1 + random() % (Size / 2 - 1);
        std::vector<CpuLandings::Part> parts;
        landings.Split(begin, end, MinSize, {}, parts);
        u64 at = begin;
        for (const CpuLandings::Part& part : parts) {
            REQUIRE(part.begin == at);
            REQUIRE(part.end > part.begin);
            at = part.end;
            if (!part.by_gpu) {
                continue;
            }
            REQUIRE((parts.size() == 1 || part.end - part.begin >= MinSize));
            for (const auto& [seq, range] : noted) {
                REQUIRE((seq == gone || range.first >= range.second || range.second <= part.begin ||
                         part.end <= range.first));
            }
        }
        REQUIRE(at == end);
    }
}

TEST_CASE("CpuLandings: bytes that two pools write stay in order", "[nvn]") {
    std::vector<CpuLandings::Range> shared;
    std::vector<CpuLandings::Write> writes{
        {0, 256 * KiB, 1}, {256 * KiB, 512 * KiB, 1}, {192 * KiB, 320 * KiB, 2}};
    CpuLandings::FindShared(writes, shared);
    REQUIRE(shared == std::vector<CpuLandings::Range>{{192 * KiB, 320 * KiB}});

    CpuLandings landings;
    std::vector<CpuLandings::Part> parts;
    landings.Split(0, 256 * KiB, MinSize, shared, parts);
    REQUIRE(parts.size() == 2);
    REQUIRE((parts[0].by_gpu && parts[0].end == 192 * KiB));
    REQUIRE_FALSE(parts[1].by_gpu);
    landings.Split(192 * KiB, 320 * KiB, MinSize, shared, parts);
    REQUIRE(parts.size() == 1);
    REQUIRE_FALSE(parts[0].by_gpu);
}

TEST_CASE("CpuLandings: shared ranges match a byte count", "[nvn]") {
    constexpr u64 Size = 300;
    std::mt19937 random{5};
    for (int round = 0; round < 500; ++round) {
        std::vector<CpuLandings::Write> writes;
        std::vector<std::vector<bool>> wrote(4, std::vector<bool>(Size));
        for (u32 i = random() % 10; i != 0; --i) {
            const u64 source = 1 + random() % 4;
            const u64 begin = random() % Size;
            const u64 end = (std::min)(begin + 1 + random() % 60, Size);
            writes.push_back({begin, end, source});
            std::fill(wrote[source - 1].begin() + begin, wrote[source - 1].begin() + end, true);
        }
        std::vector<CpuLandings::Range> shared;
        CpuLandings::FindShared(writes, shared);
        std::vector<bool> got(Size);
        for (const auto& [begin, end] : shared) {
            std::fill(got.begin() + begin, got.begin() + end, true);
        }
        for (u64 at = 0; at < Size; ++at) {
            const int sources = wrote[0][at] + wrote[1][at] + wrote[2][at] + wrote[3][at];
            REQUIRE(got[at] == (sources > 1));
        }
    }
}
