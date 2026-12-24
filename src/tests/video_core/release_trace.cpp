// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "video_core/nx2_release_trace.h"

using VideoCommon::ReleaseTrace::Totals;
using VideoCommon::ReleaseTrace::Tracker;

namespace {
constexpr u64 Word = 0x1030;

void Release(Tracker& trace, s32 channel, u64 now) {
    trace.BindChannel(channel);
    trace.Release(Word, now);
    trace.ReleaseFenced(Word);
}
} // namespace

TEST_CASE("ReleaseTrace: a release behind another channel's reports", "[video_core]") {
    Tracker trace;
    trace.BindChannel(1);
    trace.Report();
    trace.Fence(7);
    Release(trace, 2, 100);
    trace.Submitted(7, 130);
    trace.Done(7, 400);
    trace.Landed(Word, 410);
    const Totals word = trace.Words().at(Word);
    CHECK(word.count == 1);
    CHECK(word.ns == 310);
    CHECK(word.unsubmitted_ns == 30);
    CHECK(word.others_count == 1);
    CHECK(word.others_ns == 310);
}

TEST_CASE("ReleaseTrace: a release behind its own channel's reports", "[video_core]") {
    Tracker trace;
    trace.BindChannel(1);
    trace.Report();
    trace.Fence(7);
    Release(trace, 1, 100);
    trace.Done(7, 400);
    trace.Landed(Word, 410);
    CHECK(trace.Words().at(Word).ns == 310);
    CHECK(trace.Words().at(Word).others_count == 0);
}

TEST_CASE("ReleaseTrace: only the time after its own reports is the others'", "[video_core]") {
    Tracker trace;
    trace.BindChannel(2);
    trace.Report();
    trace.Fence(7);
    trace.BindChannel(1);
    trace.Report();
    trace.Fence(9);
    Release(trace, 2, 100);
    SECTION("the GPU passes them one by one") {
        trace.Done(7, 200);
        trace.Done(9, 400);
        trace.Landed(Word, 400);
        CHECK(trace.Words().at(Word).others_ns == 200);
    }
    SECTION("they are found done together") {
        trace.Done(9, 400);
        trace.Landed(Word, 400);
        CHECK(trace.Words().at(Word).others_count == 0);
    }
}

TEST_CASE("ReleaseTrace: a release that makes the fence itself, and one that lands at once",
          "[video_core]") {
    Tracker trace;
    trace.BindChannel(1);
    trace.Report();
    // The other channel's reports are still uncommitted: the release's own fence takes them along.
    trace.BindChannel(2);
    trace.Release(Word, 100);
    trace.Fence(11);
    trace.ReleaseFenced(Word);
    trace.Done(11, 300);
    trace.Landed(Word, 300);
    CHECK(trace.Words().at(Word).others_ns == 200);

    trace.Clear();
    trace.Release(Word, 500);
    trace.Landed(Word, 500);
    trace.ReleaseFenced(Word);
    trace.Landed(Word, 600);
    CHECK(trace.Words().at(Word).count == 1);
    CHECK(trace.Words().at(Word).ns == 0);
}
