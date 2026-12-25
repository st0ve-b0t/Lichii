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
using Stats::GuestChain;

s64 TicksOf(const GuestChain::Path& path, u32 thread) {
    for (size_t i = 0; i < path.used; ++i) {
        if (path.parts[i].thread == thread) {
            return path.parts[i].ticks;
        }
    }
    return 0;
}
} // Anonymous namespace

TEST_CASE("Guest chain: a job's work counts once the main thread waits for it", "[nx2][kernel]") {
    GuestChain chain;
    GuestChain::Node main{1}, job{2}, idler{3};
    s64 t = 1000;
    chain.Take({&main, &job, &idler}, t);
    for (int frame = 0; frame < 10; ++frame) {
        // Main works 100, wakes the job (which runs 5 later), works 20 more and waits for it. The
        // job takes 60. Then the GPU keeps main waiting for 500. A third thread works on its own.
        chain.Switch(0, nullptr, &main, t);
        chain.Switch(2, nullptr, &idler, t);
        chain.Switch(2, &idler, nullptr, t + 90);
        GuestChain::NoteRun(main, 70, 0);
        chain.Wake(&main, job, t + 100);
        chain.Switch(1, nullptr, &job, t + 105);
        chain.Switch(0, &main, nullptr, t + 120);
        chain.Wake(&job, main, t + 165);
        chain.Switch(1, &job, nullptr, t + 166);
        chain.Switch(0, nullptr, &main, t + 168);
        chain.Switch(0, &main, nullptr, t + 170);
        chain.Wake(nullptr, main, t + 670);
        t += 670;
    }
    const auto report = chain.Take({&main, &job, &idler}, t);
    CHECK(report.woken.length == 10 * 162);
    CHECK(TicksOf(report.woken, 1) == 10 * 102);
    CHECK(TicksOf(report.woken, 2) == 10 * 60);
    CHECK(TicksOf(report.woken, 3) == 0);
    CHECK(report.woken.kernel == 10 * 92);
    CHECK(report.woken.latency == 10 * 8);
    CHECK(report.shared.length == report.woken.length);
    CHECK(report.any_running == 10 * 168);
}

TEST_CASE("Guest chain: the time a wake-up takes is not work", "[nx2][kernel]") {
    GuestChain chain;
    GuestChain::Node a{1};
    s64 t = 1000;
    chain.Take({&a}, t);
    for (int frame = 0; frame < 10; ++frame) {
        chain.Wake(nullptr, a, t);
        chain.Switch(0, nullptr, &a, t + 20);
        chain.Switch(0, &a, nullptr, t + 120);
        t += 500;
    }
    const auto report = chain.Take({&a}, t);
    CHECK(report.woken.length == 10 * 100);
    CHECK(report.woken.latency == 10 * 20);
    CHECK(report.shared.length == 10 * 100);
    CHECK(report.any_running == 10 * 100);
}

TEST_CASE("Guest chain: sharing a core or a lock is not a dependency", "[nx2][kernel]") {
    GuestChain chain;
    GuestChain::Node x{1}, y{2}, z{3};
    s64 t = 1000;
    chain.Take({&x, &y, &z}, t);
    // X and Y are pinned to core 0, Z to core 1. The GPU wakes Y, Y wakes Z and Z wakes X.
    chain.Wake(nullptr, x, t);
    for (int frame = 0; frame < 10; ++frame) {
        chain.Switch(0, nullptr, &x, t);
        chain.Wake(nullptr, y, t + 1);
        chain.Switch(0, &x, &y, t + 50);
        chain.Wake(&y, z, t + 100);
        chain.Switch(0, &y, nullptr, t + 100);
        chain.Switch(1, nullptr, &z, t + 100);
        chain.Wake(&z, x, t + 150);
        chain.Switch(1, &z, nullptr, t + 150);
        t += 150;
    }
    const auto report = chain.Take({&x, &y, &z}, t);
    // Y's own runs already make 500; the best chain ends with a Z and an X.
    CHECK(report.woken.length <= 10 * 100);
    CHECK(report.shared.length == 10 * 150);
    CHECK(report.any_running == 10 * 150);

    chain.Switch(0, nullptr, &x, t);
    chain.Switch(1, nullptr, &y, t);
    chain.Switch(1, &y, nullptr, t + 10);
    chain.Wake(&x, y, t + 40, true);
    chain.Switch(0, &x, nullptr, t + 40);
    chain.Switch(1, nullptr, &y, t + 40);
    chain.Switch(1, &y, nullptr, t + 60);
    const auto lock = chain.Take({&x, &y, &z}, t + 60);
    CHECK(lock.woken.length == 40);
    CHECK(lock.shared.length == 60);
}

TEST_CASE("Guest chain: a migrating thread keeps its run when the new core reports first",
          "[nx2][kernel]") {
    GuestChain chain;
    GuestChain::Node a{1};
    s64 t = 1000;
    chain.Take({&a}, t);
    for (int frame = 0; frame < 10; ++frame) {
        chain.Switch(0, nullptr, &a, t);
        chain.Switch(1, nullptr, &a, t + 101);
        chain.Switch(0, &a, nullptr, t + 100);
        chain.Switch(1, &a, nullptr, t + 200);
        t += 500;
    }
    const auto report = chain.Take({&a}, t);
    CHECK(report.woken.length == 10 * 200);
    CHECK(report.any_running == 10 * 200);
}

TEST_CASE("Guest chain: waits inside a run are left out, and a window counts its own part",
          "[nx2][kernel]") {
    GuestChain chain;
    GuestChain::Node a{1};
    chain.Switch(0, nullptr, &a, 0);
    GuestChain::NoteRun(a, 90, 7);
    auto report = chain.Take({&a}, 100);
    CHECK(report.woken.length == 93);
    CHECK(report.woken.kernel == 10);
    CHECK(report.any_running == 100);
    chain.Switch(0, &a, nullptr, 130);
    report = chain.Take({&a}, 200);
    CHECK(report.woken.length == 30);
    CHECK(report.any_running == 30);
    CHECK(chain.Take({&a}, 300).woken.length == 0);
}
