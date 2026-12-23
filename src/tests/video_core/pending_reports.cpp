// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <map>
#include <random>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/query_cache/pending_reports.h"

using VideoCommon::PendingReports;

TEST_CASE("PendingReports: a report covers the slots its 16 bytes reach", "[video_core]") {
    PendingReports reports;
    REQUIRE_FALSE(reports.Any(0, 0x10000));
    REQUIRE_FALSE(reports.Landed(0x1000));

    reports.Note(0x1ff8); // Into the next page
    REQUIRE(reports.Any(0x1ff0, 4));
    REQUIRE(reports.Any(0x2000, 8));
    REQUIRE_FALSE(reports.Any(0x1fe0, 16));
    REQUIRE_FALSE(reports.Any(0x2010, 0x1000));
    REQUIRE_FALSE(reports.Any(0x1ff8, 0));

    reports.Note(0x1ff8); // Twice: pending until both landed
    REQUIRE(reports.Landed(0x1ff8));
    REQUIRE(reports.Any(0x2000, 4));
    REQUIRE(reports.Landed(0x1ff8));
    REQUIRE_FALSE(reports.Any(0, 0x10000));
    REQUIRE_FALSE(reports.Landed(0x1ff8));
}

TEST_CASE("PendingReports: answers as a plain list of reports does", "[video_core]") {
    PendingReports reports;
    std::map<DAddr, u32> model;
    std::mt19937 rng{7};
    // More pages than are kept once empty.
    const auto address = [&rng] { return DAddr{(rng() % 200) * 0x1000 + (rng() % 512) * 8}; };
    for (u32 step = 0; step < 40000; ++step) {
        const bool drain = (step / 4000) % 2 != 0;
        if (!drain || model.empty()) {
            const DAddr addr = address();
            reports.Note(addr);
            ++model[addr];
        } else {
            auto it = model.lower_bound(address());
            it = it == model.end() ? model.begin() : it;
            REQUIRE(reports.Landed(it->first));
            if (--it->second == 0) {
                model.erase(it);
            }
        }
        const DAddr begin = address();
        const u64 size = 1 + rng() % (step % 16 == 0 ? 0x80000 : 64);
        // By slot: a report reaches all of each 16-byte slot it touches.
        bool expected = false;
        for (auto it = model.lower_bound(begin >= 32 ? begin - 32 : 0);
             it != model.end() && it->first < begin + size + 16 && !expected; ++it) {
            expected = (it->first >> 4) <= ((begin + size - 1) >> 4) &&
                       (begin >> 4) <= ((it->first + 15) >> 4);
        }
        REQUIRE(reports.Any(begin, size) == expected);
    }
}

TEST_CASE("PendingReports: one thread notes while another lands", "[video_core]") {
    constexpr u32 Count = 200000;
    PendingReports reports;
    std::atomic<u32> noted{};
    u32 missing{};
    std::jthread landing{[&] {
        for (u32 i = 0; i < Count; ++i) {
            while (noted.load(std::memory_order_acquire) <= i) {
                std::this_thread::yield();
            }
            const DAddr addr = (i % 1024) * 16;
            missing += reports.Any(addr, 4) ? 0 : 1;
            missing += reports.Landed(addr) ? 0 : 1;
        }
    }};
    for (u32 i = 0; i < Count; ++i) {
        reports.Note((i % 1024) * 16);
        noted.store(i + 1, std::memory_order_release);
    }
    landing.join();
    REQUIRE(missing == 0);
    REQUIRE_FALSE(reports.Any(0, 0x10000));
}
