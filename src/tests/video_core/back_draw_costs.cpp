// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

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
