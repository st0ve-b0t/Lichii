// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/nx2_draw_groups.h"

using namespace VideoCommon::DrawGroups;

namespace {
size_t CaseAt(u32 solved) {
    for (size_t at = 0; at < Counter::cases.size(); ++at) {
        if (Counter::cases[at].solved == solved) {
            return at;
        }
    }
    return Counter::cases.size();
}
} // namespace

TEST_CASE("DrawGroups: runs that are left once a reason is solved", "[video_core]") {
    Counter counter;
    // Four draws with a report between each, then another pipeline and one draw like it.
    counter.Draw(Bit(Reason::Pipeline) | Bit(Reason::Report));
    for (int i = 0; i < 3; ++i) {
        counter.Draw(Bit(Reason::Report));
    }
    counter.Draw(Bit(Reason::Pipeline) | Bit(Reason::Uniforms));
    counter.Draw(0);
    CHECK(counter.Draws() == 6);
    CHECK(counter.First(Reason::Pipeline) == 2);
    CHECK(counter.First(Reason::Report) == 3);
    CHECK(counter.First(Reason::Uniforms) == 0);
    // The last run is still open in each.
    CHECK(counter.Runs(CaseAt(0)) == std::array<u64, Counter::Buckets>{4});
    CHECK(counter.Runs(CaseAt(Bit(Reason::Report))) == std::array<u64, Counter::Buckets>{0, 0, 1});

    std::vector<std::string> lines;
    counter.Report(2, [&](const std::string& line) { lines.push_back(line); });
    REQUIRE(lines.size() == 1 + Counter::cases.size());
    CHECK(lines[0].starts_with("2 frames, 3.0 draws a frame, 0.5 like the draw before"));
    CHECK(lines[0].find("report 1.5 (2.0)") != std::string::npos);
    CHECK(lines[1].starts_with("without nothing: 2.5 runs a frame, 1.20 draws each"));
    CHECK(counter.Draws() == 0);
}

TEST_CASE("DrawGroups: long runs share the last bucket", "[video_core]") {
    Counter counter;
    for (int i = 0; i < 40; ++i) {
        counter.Draw(i == 0 || i == 5 || i == 21 ? Bit(Reason::Targets) : 0);
    }
    counter.Draw(Bit(Reason::Targets));
    CHECK(counter.Runs(0) == std::array<u64, Counter::Buckets>{0, 0, 0, 1, 1, 1});
}
