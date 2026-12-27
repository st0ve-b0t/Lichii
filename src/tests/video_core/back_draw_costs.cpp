// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <set>

#include <catch2/catch_test_macros.hpp>

#include "video_core/buffer_cache/back_draw_costs.h"

TEST_CASE("A deferred uniform is kept until its device memory is written",
          "[video_core][back_draw_costs]") {
    VideoCommon::DeferredUniformKeep keep;
    CHECK_FALSE(keep.Holds(0, 3, 0, 0));
    keep.Copied(0, 3, 0x10100, 0x80);
    keep.Copied(4, 3, 0x20000, 0x1000);
    CHECK(keep.Holds(0, 3, 0x10100, 0x80));
    // A smaller part from the same start is in the bytes GPURender has; more or elsewhere is not.
    CHECK(keep.Holds(0, 3, 0x10100, 0x40));
    CHECK_FALSE(keep.Holds(0, 3, 0x10100, 0x90));
    CHECK_FALSE(keep.Holds(0, 3, 0x10110, 0x40));
    CHECK_FALSE(keep.Holds(0, 2, 0x10100, 0x80));
    CHECK_FALSE(keep.Holds(1, 3, 0x10100, 0x80));

    // Writes right before and after it.
    keep.Written(0x10000, 0x10100);
    keep.Written(0x10180, 0x10200);
    CHECK(keep.Holds(0, 3, 0x10100, 0x80));
    keep.Written(0x1017c, 0x10180);
    CHECK_FALSE(keep.Holds(0, 3, 0x10100, 0x80));
    CHECK(keep.Holds(4, 3, 0x20000, 0x1000));

    // Another buffer in the slot replaces what it held.
    keep.Copied(4, 3, 0x30000, 0x100);
    CHECK_FALSE(keep.Holds(4, 3, 0x20000, 0x1000));
    CHECK(keep.Holds(4, 3, 0x30000, 0x100));

    keep.DropIf(0x30000, 0x31000, [](DAddr, u32) { return false; });
    CHECK(keep.Holds(4, 3, 0x30000, 0x100));
    keep.DropIf(0x30000, 0x31000, [](DAddr begin, u32 size) {
        return begin == 0x30000 && size == 0x100;
    });
    CHECK_FALSE(keep.Holds(4, 3, 0x30000, 0x100));

    keep.Copied(2, 17, 0x1000, 0x10);
    keep.Clear();
    CHECK_FALSE(keep.Holds(2, 17, 0x1000, 0x10));
}

TEST_CASE("An upload takes along the written pages right after it",
          "[video_core][back_draw_costs]") {
    std::set<DAddr> written{0x3000, 0x4000, 0x6000};
    const auto takes = [&](DAddr page) { return written.contains(page); };
    // From the end of the last page the range touches, up to the first page not written.
    CHECK(VideoCommon::UploadRunPages(0x2100, 0x80, 0x100000, takes) == 2);
    CHECK(VideoCommon::UploadRunPages(0x2000, 0x1000, 0x100000, takes) == 2);
    CHECK(VideoCommon::UploadRunPages(0x2f00, 0x200, 0x100000, takes) == 1);
    CHECK(VideoCommon::UploadRunPages(0x4000, 0x1000, 0x100000, takes) == 0);
    // Never past the buffer.
    CHECK(VideoCommon::UploadRunPages(0x2000, 0x10, 0x4000, takes) == 1);
    CHECK(VideoCommon::UploadRunPages(0x2000, 0x10, 0x4fff, takes) == 1);
    CHECK(VideoCommon::UploadRunPages(0x2000, 0x10, 0x2800, takes) == 0);
    // Nor without a limit.
    CHECK(VideoCommon::UploadRunPages(0x2000, 0x10, 0x1000000, [](DAddr) { return true; }) == 16);
}

TEST_CASE("A guarded bank is hashed every few frames", "[video_core][back_draw_costs]") {
    std::set<u64> gaps;
    for (u64 bank = 0; bank < 64; ++bank) {
        const DAddr address = 0x4000000 + bank * 0x10000;
        VideoCommon::BankCheck check;
        CHECK_FALSE(check.Skips(10, true));
        // The tracker got the pages with the upload after the first hash: that one is no base.
        check.Hashed(address, 10, true, false);
        CHECK_FALSE(check.Skips(11, true));
        CHECK_FALSE(check.Hashed(address, 11, false, true));
        CHECK_FALSE(check.Skips(12, false));
        u64 frame = 12;
        while (check.Skips(frame, true)) {
            ++frame;
        }
        CHECK(frame - 11 >= 5);
        CHECK(frame - 11 <= 12);
        gaps.insert(frame - 11);
        // Unguarded in between, a change is no surprise.
        CHECK_FALSE(check.Hashed(address, frame, true, false));
        CHECK_FALSE(check.Hashed(address, frame + 1, true, true));
        // A change from one guarded check to the next: never skipped again.
        CHECK(check.Hashed(address, frame + 2, true, true));
        CHECK_FALSE(check.Skips(frame + 3, true));
        CHECK_FALSE(check.Hashed(address, frame + 3, false, true));
        CHECK_FALSE(check.Skips(frame + 4, true));
    }
    CHECK(gaps.size() > 3);
}
