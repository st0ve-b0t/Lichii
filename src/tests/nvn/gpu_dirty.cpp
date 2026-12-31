// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/nvn/nvn_gpu_dirty.h"

using Vulkan::Nvn::GpuDirtyRanges;
using Ranges = std::vector<GpuDirtyRanges::Range>;

namespace {
Ranges Of(const GpuDirtyRanges& dirty) {
    Ranges out;
    dirty.AppendTo(out);
    return out;
}
} // Anonymous namespace

TEST_CASE("GpuDirtyRanges: ranges that touch become one", "[nvn]") {
    GpuDirtyRanges dirty;
    dirty.Note(16, 24, 1);
    dirty.Note(0, 8, 1);
    REQUIRE(Of(dirty) == Ranges{{0, 8}, {16, 24}});
    dirty.Note(8, 16, 1);
    REQUIRE(Of(dirty) == Ranges{{0, 24}});
    dirty.Note(4, 6, 1);
    REQUIRE(Of(dirty) == Ranges{{0, 24}});
    dirty.Note(40, 40, 1);
    REQUIRE(Of(dirty) == Ranges{{0, 24}});
}

TEST_CASE("GpuDirtyRanges: submissions end on their own", "[nvn]") {
    GpuDirtyRanges dirty;
    dirty.Note(0, 16, 1);
    dirty.Note(8, 32, 2);
    dirty.Forget(1);
    REQUIRE(Of(dirty) == Ranges{{8, 32}});
    REQUIRE_FALSE(dirty.Overlaps(0, 8));
    REQUIRE(dirty.Overlaps(0, 9));
    REQUIRE_FALSE(dirty.Overlaps(32, 64));
    dirty.Forget(2);
    REQUIRE_FALSE(dirty.Overlaps(0, 64));
}

TEST_CASE("GpuDirtyRanges: same bytes as a plain list", "[nvn]") {
    constexpr u64 Bytes = 512;
    std::mt19937 random{7};
    for (int round = 0; round < 200; ++round) {
        GpuDirtyRanges dirty;
        std::vector<std::vector<bool>> wrote(3, std::vector<bool>(Bytes));
        for (int i = 0; i < 40; ++i) {
            const u64 seq = random() % 3;
            const u64 begin = random() % (Bytes - 24);
            const u64 end = begin + random() % 24;
            dirty.Note(begin, end, seq);
            std::fill(wrote[seq].begin() + begin, wrote[seq].begin() + end, true);
            if (random() % 16 == 0) {
                const u64 done = random() % 3;
                dirty.Forget(done);
                wrote[done].assign(Bytes, false);
            }
        }
        for (u64 seq = 0; seq < 3; ++seq) {
            std::vector<bool> got(Bytes);
            u64 previous_end = 0;
            bool first = true;
            dirty.ForEach(seq, [&](u64 begin, u64 end) {
                REQUIRE((first || begin > previous_end));
                first = false;
                previous_end = end;
                std::fill(got.begin() + begin, got.begin() + end, true);
            });
            REQUIRE(got == wrote[seq]);
        }
        for (u64 begin = 0; begin < Bytes; begin += 5) {
            const u64 end = (std::min)(begin + 1 + random() % 40, Bytes);
            bool expected = false;
            for (u64 at = begin; at < end; ++at) {
                expected = expected || wrote[0][at] || wrote[1][at] || wrote[2][at];
            }
            REQUIRE(dirty.Overlaps(begin, end) == expected);
        }
    }
}
