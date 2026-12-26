// SPDX-License-Identifier: GPL-3.0-or-later
#include <array>
#include <bit>
#include <optional>
#include <catch2/catch_test_macros.hpp>
#include "core/hardware_properties.h"
#include "core/hle/kernel/k_affinity_mask.h"
#include "core/hle/kernel/k_priority_queue.h"
#include "core/hle/kernel/svc_types.h"
#include "core/hle/kernel/thread_startup_policy.h"

using namespace std::chrono_literals;
using namespace Kernel;

TEST_CASE("Startup grace is restricted to MTF same-core lower-priority workers", "[thread_startup]") {
    CHECK(NeedsStartupGrace(MarioTennisFeverProgramId, 0, 44, 0, 47));
    CHECK_FALSE(NeedsStartupGrace(0x0400C3F00006E000ULL, 0, 44, 0, 47));
    CHECK_FALSE(NeedsStartupGrace(0, 0, 44, 0, 47));
    CHECK_FALSE(NeedsStartupGrace(MarioTennisFeverProgramId, 0, 44, 1, 47));
    CHECK_FALSE(NeedsStartupGrace(MarioTennisFeverProgramId, 0, 44, 0, 44));
    CHECK_FALSE(NeedsStartupGrace(MarioTennisFeverProgramId, 0, 44, 0, 43));
    CHECK_FALSE(NeedsStartupGrace(MarioTennisFeverProgramId, -1, 44, -1, 47));
}

TEST_CASE("Startup grace waits through the SDK mutex but stops at other waits", "[thread_startup]") {
    CHECK(ShouldWaitForStartup(true, false, false, 0ns));
    CHECK(ShouldWaitForStartup(false, true, false, 0ns));
    CHECK_FALSE(ShouldWaitForStartup(false, false, false, 0ns));
    CHECK_FALSE(ShouldWaitForStartup(true, false, true, 0ns));
    CHECK_FALSE(ShouldWaitForStartup(false, true, true, 0ns));
}

TEST_CASE("Startup grace has one bounded budget across workers", "[thread_startup]") {
    CHECK(ShouldWaitForStartup(true, false, false, 19'999us));
    CHECK_FALSE(ShouldWaitForStartup(true, false, false, 20ms));
    CHECK_FALSE(ShouldWaitForStartup(false, true, false, 21ms));
    auto elapsed = 0ns;
    size_t sleeps = 0;
    // Model two workers that never block: the second cannot restart the budget.
    for (int worker = 0; worker < 2; ++worker) {
        while (ShouldWaitForStartup(true, false, false, elapsed)) {
            elapsed += std::chrono::nanoseconds{StartupSleepNanoseconds};
            ++sleeps;
        }
    }
    CHECK(sleeps == 400);
    CHECK(elapsed == StartupGraceLimit);
}

namespace {

struct FakeThread {
    class QueueEntry {
    public:
        constexpr void Initialize() {
            m_prev = nullptr;
            m_next = nullptr;
        }
        constexpr FakeThread* GetPrev() const {
            return m_prev;
        }
        constexpr FakeThread* GetNext() const {
            return m_next;
        }
        constexpr void SetPrev(FakeThread* thread) {
            m_prev = thread;
        }
        constexpr void SetNext(FakeThread* thread) {
            m_next = thread;
        }

    private:
        FakeThread* m_prev{};
        FakeThread* m_next{};
    };

    FakeThread(u64 id_, s32 priority_, u64 mask, bool spins_)
        : id{id_}, priority{priority_}, spins{spins_} {
        affinity.SetAffinityMask(mask);
        core = std::countr_zero(mask);
    }

    QueueEntry& GetPriorityQueueEntry(s32 index) {
        return entries[index];
    }
    const QueueEntry& GetPriorityQueueEntry(s32 index) const {
        return entries[index];
    }
    const KAffinityMask& GetAffinityMask() const {
        return affinity;
    }
    s32 GetActiveCore() const {
        return core;
    }
    s32 GetPriority() const {
        return priority;
    }
    bool IsDummyThread() const {
        return false;
    }
    u64 GetThreadId() const {
        return id;
    }
    bool IsStarvedWorkerOf(u64 creator_id) const {
        return starved_creator == creator_id;
    }

    u64 id;
    s32 priority;
    bool spins;
    s32 core{};
    KAffinityMask affinity;
    std::array<QueueEntry, Core::Hardware::NUM_CPU_CORES> entries{};
    u64 starved_creator{};
};

using FakeQueue = KPriorityQueue<FakeThread, Core::Hardware::NUM_CPU_CORES,
                                 Svc::LowestThreadPriority, Svc::HighestThreadPriority>;

// The #3207 state: Main (priority 44, core 0) polls without entering the kernel, a vibration thread
// and the save worker it started wait behind it at the same priority, pinned to core 0, and core 1
// is idle. Each preemption interrupt may slice; then core 0 runs its front thread, and every
// thread but Main runs until it blocks. Returns the tick the worker ran, or nullopt.
std::optional<int> RunUntilWorker(bool gated, int ticks) {
    FakeThread main{88, 44, 0b1, true};
    FakeThread vibration{97, 44, 0b1, false};
    FakeThread worker{134, 44, 0b1, false};
    FakeQueue queue;
    queue.PushBack(&main);
    queue.PushBack(&vibration);
    queue.PushBack(&worker);
    if (gated) {
        worker.starved_creator = main.GetThreadId();
    }
    for (int tick = 0; tick < ticks; ++tick) {
        // Core 1 has no thread of its own and only takes threads its affinity allows.
        REQUIRE(queue.GetScheduledFront(1) == nullptr);
        REQUIRE(queue.GetSuggestedFront(1) == nullptr);

        SliceStarvedWorker<FakeQueue, FakeThread>(queue, 0);
        while (FakeThread* running = queue.GetScheduledFront(0)) {
            if (running->spins) {
                break;
            }
            if (running == &worker) {
                return tick;
            }
            queue.Remove(running);
        }
    }
    return std::nullopt;
}

} // namespace

TEST_CASE("Sword/Shield 1.3.2 save workers get starved-worker slices", "[thread_startup]") {
    constexpr u64 Sword = PokemonSwordProgramId;
    constexpr u64 Shield = PokemonShieldProgramId;
    constexpr u64 SwordBuild = PokemonSword132BuildId;
    constexpr u64 ShieldBuild = PokemonShield132BuildId;
    CHECK(NeedsStarvedWorkerSlices(Sword, SwordBuild, 0, 44, 0, 44));
    CHECK(NeedsStarvedWorkerSlices(Shield, ShieldBuild, 0, 44, 0, 44));
    // Ungated titles and builds, and workers Horizon already lets run, are left alone.
    CHECK_FALSE(NeedsStarvedWorkerSlices(MarioTennisFeverProgramId, ShieldBuild, 0, 44, 0, 44));
    CHECK_FALSE(NeedsStarvedWorkerSlices(0x0100152000022000ULL, ShieldBuild, 0, 44, 0, 44));
    CHECK_FALSE(NeedsStarvedWorkerSlices(Shield, SwordBuild, 0, 44, 0, 44));
    CHECK_FALSE(NeedsStarvedWorkerSlices(Sword, ShieldBuild, 0, 44, 0, 44));
    CHECK_FALSE(NeedsStarvedWorkerSlices(Shield, 0xB56CA071216570E8ULL, 0, 44, 0, 44));
    CHECK_FALSE(NeedsStarvedWorkerSlices(Shield, ShieldBuild, 0, 44, 1, 44));
    CHECK_FALSE(NeedsStarvedWorkerSlices(Shield, ShieldBuild, 0, 44, 0, 45));
    CHECK_FALSE(NeedsStarvedWorkerSlices(Shield, ShieldBuild, 0, 44, 0, 43));
    CHECK_FALSE(NeedsStarvedWorkerSlices(Shield, ShieldBuild, -1, 44, -1, 44));
}

TEST_CASE("A same-priority worker pinned behind a spinning creator starves without slices",
          "[thread_startup]") {
    // One minute of preemption interrupts: the worker never runs, as on Horizon.
    CHECK_FALSE(RunUntilWorker(false, 6000).has_value());
}

TEST_CASE("Starved-worker slices run the worker at the next preemption interrupt",
          "[thread_startup]") {
    const auto ran = RunUntilWorker(true, 6000);
    REQUIRE(ran.has_value());
    CHECK(*ran == 0);
}

TEST_CASE("Starved-worker slices last as long as the worker keeps needing them",
          "[thread_startup]") {
    FakeThread main{88, 44, 0b1, true};
    FakeThread worker{134, 44, 0b1, false};
    worker.starved_creator = main.GetThreadId();
    FakeQueue queue;
    queue.PushBack(&main);
    // A minute-long save: the worker blocks after each slice and is ready again by the next tick.
    int slices = 0;
    for (int tick = 0; tick < 6000; ++tick) {
        queue.PushBack(&worker);
        SliceStarvedWorker<FakeQueue, FakeThread>(queue, 0);
        slices += queue.GetScheduledFront(0) == &worker;
        queue.Remove(&worker);
    }
    CHECK(slices == 6000);
}

TEST_CASE("Starved-worker slices serve every worker that waits", "[thread_startup]") {
    FakeThread main{88, 44, 0b1, true};
    FakeThread vibration{97, 44, 0b1, false};
    FakeThread worker{134, 44, 0b1, false};
    for (FakeThread* thread : {&vibration, &worker}) {
        thread->starved_creator = main.GetThreadId();
    }
    FakeQueue queue;
    queue.PushBack(&main);
    // Both wait behind Main for ten seconds, then only the save worker does.
    for (int tick = 0; tick < 1000; ++tick) {
        queue.PushBack(&vibration);
        queue.PushBack(&worker);
        REQUIRE(SliceStarvedWorker<FakeQueue, FakeThread>(queue, 0) == &main);
        queue.Remove(&vibration);
        queue.Remove(&worker);
    }
    queue.PushBack(&worker);
    CHECK(SliceStarvedWorker<FakeQueue, FakeThread>(queue, 0) == &main);
    CHECK(queue.GetScheduledFront(0) == &worker);
}

TEST_CASE("Starved-worker slices only move the worker's own creator", "[thread_startup]") {
    FakeThread other{90, 44, 0b1, true};
    FakeThread worker{134, 44, 0b1, false};
    worker.starved_creator = 88;
    FakeQueue queue;
    queue.PushBack(&other);
    queue.PushBack(&worker);
    CHECK(SliceStarvedWorker<FakeQueue, FakeThread>(queue, 0) == nullptr);
    CHECK(queue.GetScheduledFront(0) == &other);
}
