// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/nx2_back_idle_trace.h"
#include "video_core/nx2_list_wait_trace.h"

using namespace VideoCommon::BackIdleTrace;

TEST_CASE("BackIdleTrace: an idle period splits by the front state in effect", "[video_core]") {
    const auto ns = [](const StateNs& split, FrontState state) {
        return split[static_cast<size_t>(state)];
    };
    // Parse from 50, drain from 120, queue empty from 150, parse again from 400 (after the end).
    const std::vector<u64> changes{Pack(50, FrontState::Parse), Pack(120, FrontState::Drain),
                                   Pack(150, FrontState::QueueEmpty), Pack(400, FrontState::Parse)};
    StateNs split{};
    SplitIdle(changes, 100, 300, split);
    REQUIRE(ns(split, FrontState::Parse) == 20);
    REQUIRE(ns(split, FrontState::Drain) == 30);
    REQUIRE(ns(split, FrontState::QueueEmpty) == 150);
    REQUIRE(ns(split, FrontState::Unknown) == 0);

    // The ring no longer holds the change in effect at the start: that part is unknown.
    StateNs wrapped{};
    SplitIdle(std::span{changes}.subspan(2), 100, 300, wrapped);
    REQUIRE(ns(wrapped, FrontState::Unknown) == 50);
    REQUIRE(ns(wrapped, FrontState::QueueEmpty) == 150);
}

TEST_CASE("BackIdleTrace: a wait ends by the last thing that came in during it", "[video_core]") {
    const std::vector<ProgressEvent> events{{90, 0, Progress::Submission},
                                            {150, 0x1000, Progress::Word},
                                            {200, 0x2000, Progress::Release},
                                            {320, 0, Progress::OtherCommand}};
    const auto end = EndOf(events, 100, 300);
    REQUIRE(end);
    REQUIRE(end->kind == Progress::Release);
    REQUIRE(end->address == 0x2000);
    REQUIRE(EndOf(events, 100, 200)->kind == Progress::Release);
    REQUIRE(EndOf(events, 100, 199)->kind == Progress::Word);
    // Only the front's own work: nothing came in.
    REQUIRE(!EndOf(events, 201, 319));
    REQUIRE(!EndOf({}, 0, 100));
}

TEST_CASE("BackIdleTrace: host GPU time within a wait", "[video_core]") {
    const auto change = [](u64 ns, bool busy) { return (ns << 1) | (busy ? 1 : 0); };
    const std::vector<u64> changes{change(50, true), change(120, false), change(200, true),
                                   change(260, false)};
    REQUIRE(BusyNs(changes, 100, 300) == 20 + 60);
    REQUIRE(BusyNs(changes, 0, 40) == 0);
    REQUIRE(BusyNs(changes, 210, 220) == 10);
    REQUIRE(BusyNs(changes, 300, 400) == 0);
    // Before the first change known the state was the opposite of it.
    REQUIRE(BusyNs(std::span{changes}.subspan(1), 0, 300) == 120 + 60);
    REQUIRE(BusyNs({}, 0, 100) == 0);
}

TEST_CASE("ListWaitTrace: waits are named by writer and program", "[video_core]") {
    using namespace VideoCommon;
    using namespace std::chrono_literals;
    const ListWaitTrace::Clock::time_point start{1h};
    ListWaitTrace trace;
    CHECK(trace.Take(start).empty());
    trace.Begin();
    trace.Add({ListWriter::PlacedCopy, 0}, 1ms);
    trace.NoteWritten();
    trace.Begin(); // This list did not wait: being on GPU-written pages is not counted.
    trace.NoteWritten();
    trace.Begin();
    trace.Add({ListWriter::ShaderCold, 0x1200}, 2ms);
    trace.Begin();
    trace.Add({ListWriter::ShaderCold, 0x1200}, 3ms);
    CHECK(trace.Take(start + 9s).empty());
    CHECK(trace.Take(start + 10s) ==
          "cold shader 0x1200 2x 5.0 ms (0 on pages the GPU then had written), "
          "placed copy 0x0 1x 1.0 ms (1 on pages the GPU then had written)");
    CHECK(trace.Take(start + 30s).empty());
}
