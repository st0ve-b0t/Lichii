// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "video_core/renderer_vulkan/nvn/nvn_binding_repeats.h"

using Vulkan::Nvn::BindingRepeats;
using Vulkan::Nvn::DrawPlan;
using Vulkan::Nvn::Pool;

TEST_CASE("NVN binding repeats compare one draw in 64 with the one before it",
          "[nvn][binding-repeats]") {
    Pool first;
    Pool second;
    DrawPlan a;
    a.UseRange(&first, 0, 64, false);
    a.UseRange(&first, 256, 64, false);
    DrawPlan b;
    b.UseRange(&second, 0, 64, false);
    b.UseRange(&first, 256, 64, false);
    b.UseRange(&first, 0, 128, false);
    BindingRepeats repeats;
    u64 checked = 0;
    u64 repeated = 0;
    const auto run = [&](u32 pass_ends_at) {
        for (u32 i = 0; i < BindingRepeats::SAMPLE_EVERY; ++i) {
            if (i == pass_ends_at) {
                repeats.EndPass();
            }
            repeats.NextDraw();
            const DrawPlan& plan = i % 2 == 0 ? a : b;
            const BindingRepeats::Result result = repeats.Compare(plan);
            checked += result.checked;
            repeated += result.repeated;
            repeats.Keep(plan);
        }
    };
    run(0);
    CHECK(checked == 3);
    CHECK(repeated == 1);
    run(BindingRepeats::SAMPLE_EVERY - 1);
    CHECK(checked == 3);
    run(BindingRepeats::SAMPLE_EVERY - 2);
    CHECK(checked == 6);
    CHECK(repeated == 2);
}

TEST_CASE("NVN draw plan: a range counts as current until its mirror may need an upload",
          "[nvn]") {
    Pool pool;
    Pool other;
    pool.InitMirrorPages(130);
    other.InitMirrorPages(4);
    for (Pool::MirrorPage& page : pool.mirror_pages) {
        page.valid = true;
    }
    pool.SetMirrorPageTrusted(3, true);
    const auto planned = [&](bool current) {
        DrawPlan plan;
        plan.UseRange(&pool, 0, 64, false, DrawPlan::RangeUse::NO_INFO, false, false, false,
                      current);
        return plan.ranges.front();
    };
    CHECK_FALSE(planned(false).StillCurrent());
    DrawPlan::RangeUse use = planned(true);
    CHECK(use.StillCurrent());
    pool.SetMirrorPageTrusted(5, true);
    other.SetMirrorPageTrusted(0, false);
    CHECK(use.StillCurrent());
    pool.SetMirrorPageTrusted(3, false);
    CHECK_FALSE(use.StillCurrent());
    // A page that is only checked for this submission has no trust to lose.
    use = planned(true);
    pool.SetMirrorPageTrusted(3, false);
    CHECK_FALSE(use.StillCurrent());
    use = planned(true);
    pool.ClearAllMirrorTrusted();
    CHECK_FALSE(use.StillCurrent());
    use = planned(true);
    pool.InitMirrorPages(130);
    CHECK_FALSE(use.StillCurrent());
}
