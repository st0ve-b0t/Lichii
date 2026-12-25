// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include "core/hle/kernel/nx2_guest_chain.h"
#include "core/hle/kernel/nx2_thread_stats.h"

namespace Stats = Kernel::Nx2ThreadStats;

TEST_CASE("Guest thread stats count the gaps of a counter-polling loop", "[nx2][kernel]") {
    constexpr u64 Spin = 52;
    Stats::RunTally run{};
    Stats::CountRead(run, 1000, Spin);
    Stats::CountRead(run, 1005, Spin);
    Stats::CountRead(run, 1040, Spin);
    Stats::CountRead(run, 2000, Spin);
    CHECK(run.reads == 4);
    CHECK(run.poll_reads == 2);
    CHECK(run.poll_ticks == 40);
    CHECK(run.tight_poll_ticks == 5);
}

TEST_CASE("Guest thread stats count hints by type and the time between close ones",
          "[nx2][kernel]") {
    constexpr u64 Spin = 52;
    Stats::RunTally run{};
    Stats::CountHint(run, 4, 500, Spin);
    Stats::CountHint(run, 4, 510, Spin);
    Stats::CountHint(run, 1, 900, Spin);
    CHECK(run.hints[4] == 2);
    CHECK(run.hints[1] == 1);
    CHECK(run.hint_ticks == 10);
}

TEST_CASE("Guest thread stats split read-backs from other cached memory calls", "[nx2][kernel]") {
    Stats::RunTally run{};
    Stats::CountMemory(run, 7, false);
    Stats::CountMemory(run, 300, true);
    CHECK(run.memory_calls == 2);
    CHECK(run.memory_ticks == 307);
    CHECK(run.read_backs == 1);
    CHECK(run.read_back_ticks == 300);
}

TEST_CASE("Guest thread stats name the wait of each blocking SVC", "[nx2][kernel]") {
    static_assert(Stats::WaitOf(0x21) == Stats::Wait::Ipc);
    static_assert(Stats::WaitOf(0x18) == Stats::Wait::SyncObjects);
    static_assert(Stats::WaitOf(0x34) == Stats::Wait::Arbiter);
    static_assert(Stats::WaitOf(0x1C) == Stats::Wait::CondVar);
    static_assert(Stats::WaitOf(0x1A) == Stats::Wait::Lock);
    static_assert(Stats::WaitOf(0x0B) == Stats::Wait::Sleep);
    CHECK(Stats::WaitOf(0x43) == Stats::Wait::Other);
}

namespace {
Stats::GuestChain::Node MakeNode(u32 thread) {
    Stats::GuestChain::Node node;
    node.thread = thread;
    return node;
}

s64 TicksOf(const Stats::GuestChain::Path& path, u32 thread) {
    for (size_t i = 0; i < path.used; ++i) {
        if (path.parts[i].thread == thread) {
            return path.parts[i].ticks;
        }
    }
    return 0;
}
} // Anonymous namespace

TEST_CASE("Guest chain: a job's work counts once the main thread waits for it", "[nx2][kernel]") {
    Stats::GuestChain chain;
    auto main = MakeNode(1);
    auto job = MakeNode(2);
    auto idler = MakeNode(3);
    s64 t = 1000;
    chain.Take({&main, &job, &idler}, t);
    for (int frame = 0; frame < 10; ++frame) {
        // Main works 100, wakes the job (which runs 5 later), works 20 more and waits for it. The
        // job takes 60. Then the GPU keeps main waiting for 500. A third thread works on its own.
        chain.Switch(nullptr, &main, t);
        chain.Switch(nullptr, &idler, t);
        chain.Switch(&idler, nullptr, t + 90);
        chain.Wake(&main, job, t + 100);
        chain.Switch(nullptr, &job, t + 105);
        chain.Switch(&main, nullptr, t + 120);
        chain.Wake(&job, main, t + 165);
        chain.Switch(&job, nullptr, t + 166);
        chain.Switch(nullptr, &main, t + 168);
        chain.Switch(&main, nullptr, t + 170);
        chain.Wake(nullptr, main, t + 670);
        t += 670;
    }
    const auto report = chain.Take({&main, &job, &idler}, t);
    CHECK(report.longest.length == 10 * 170);
    CHECK(TicksOf(report.longest, 1) == 10 * 102);
    CHECK(TicksOf(report.longest, 2) == 10 * 60);
    CHECK(report.longest.latency == 10 * 8);
    CHECK(TicksOf(report.longest, 3) == 0);
    CHECK(report.any_running == 10 * 168);
}

TEST_CASE("Guest chain: threads that share a core follow each other", "[nx2][kernel]") {
    Stats::GuestChain chain;
    auto a = MakeNode(1);
    auto b = MakeNode(2);
    chain.Switch(nullptr, &a, 0);
    chain.Wake(nullptr, b, 10);
    chain.Switch(&a, &b, 50);
    chain.Exclude(b, 7);
    chain.Switch(&b, nullptr, 90);
    const auto report = chain.Take({&a, &b}, 100);
    CHECK(report.longest.length == 50 + 33);
    CHECK(report.longest.latency == 0);
    CHECK(report.any_running == 90);
}

TEST_CASE("Guest chain: a window counts only its own part of a run", "[nx2][kernel]") {
    Stats::GuestChain chain;
    auto a = MakeNode(1);
    chain.Switch(nullptr, &a, 0);
    CHECK(chain.Take({&a}, 100).longest.length == 100);
    chain.Switch(&a, nullptr, 130);
    const auto report = chain.Take({&a}, 200);
    CHECK(report.longest.length == 30);
    CHECK(report.any_running == 30);
    CHECK(chain.Take({&a}, 300).longest.length == 0);
}
