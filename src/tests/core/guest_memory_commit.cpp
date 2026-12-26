// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#ifdef _WIN32
#include <windows.h>
#endif

#include "common/alignment.h"
#include "common/host_memory.h"
#include "common/memory_detect.h"
#include "common/memory_numbers.h"
#include "common/scope_exit.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/hle/kernel/k_memory_manager.h"
#include "core/hle/kernel/k_page_buffer.h"
#include "core/hle/kernel/k_page_group.h"
#include "core/hle/kernel/k_shared_memory.h"
#include "core/hle/kernel/k_system_resource.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/svc_results.h"
#include "tests/common/host_memory_test_access.h"
#include "tests/core/kernel_start_commits.h"
#include "tests/core/system_test_context.h"

namespace {
constexpr size_t Backing = 0x100000;
constexpr size_t Virtual = 0x400000;

#ifdef _WIN32
constexpr auto ReadWrite = Common::MemoryPermission::ReadWrite;

MEMORY_BASIC_INFORMATION Query(const void* address) {
    MEMORY_BASIC_INFORMATION info{};
    REQUIRE(VirtualQuery(address, &info, sizeof(info)) == sizeof(info));
    return info;
}
#endif
} // namespace

TEST_CASE("CommitBacking refuses ranges that end past guest memory", "[host_memory_commit]") {
    Common::HostMemory memory{Backing, Virtual};
    REQUIRE(memory.BackingBasePointer() != nullptr);
    CHECK(memory.CommitBacking(0, 0));
    CHECK(memory.CommitBacking(0, Backing));
    const u64 committed = memory.CommittedBytes();
    CHECK_FALSE(memory.CommitBacking(Backing, 0x1000));
    CHECK_FALSE(memory.CommitBacking(Backing - 0x1000, 0x2000));
    CHECK_FALSE(memory.CommitBacking(0x1000, ~size_t{0}));
    CHECK_FALSE(memory.CommitBacking(~size_t{0} - 0xfff, 0x1000));
    CHECK(memory.CommittedBytes() == committed);
#ifdef _WIN32
    if (memory.VirtualBasePointer() != nullptr) {
        CHECK(committed == Backing);
    }
#endif
}

TEST_CASE("CommitBacking checks requests against the exact guest memory size",
          "[host_memory_commit]") {
    // The section's last page is only partly guest memory.
    constexpr size_t Unaligned = Backing + 0x1001;
    Common::HostMemory memory{Unaligned, Virtual};
    REQUIRE(memory.BackingBasePointer() != nullptr);
    CHECK(memory.CommitBacking(Unaligned - 1, 1));
    CHECK(memory.CommitBacking(Backing, 0x1001));
    CHECK_FALSE(memory.CommitBacking(Unaligned, 1));
    CHECK_FALSE(memory.CommitBacking(Backing + 0x1800, 1));
    CHECK_FALSE(memory.CommitBacking(Backing, 0x1002));
    CHECK(memory.CommitBacking(Unaligned, 0));
}

#ifdef _WIN32
TEST_CASE("Windows guest memory is committed as it is handed out or mapped",
          "[host_memory_commit]") {
    Common::HostMemory memory{Backing, Virtual};
    u8* const backing = memory.BackingBasePointer();
    REQUIRE(backing != nullptr);
    if (memory.VirtualBasePointer() == nullptr) {
        SKIP("no fastmem arena, or the section is committed whole");
    }
    CHECK(Query(backing).State == MEM_RESERVE);

    REQUIRE(memory.MarkUsed(0x10000, 0x1000));
    CHECK(Query(backing + 0x10000).State == MEM_COMMIT);
    CHECK(Query(backing + 0x1f000).State == MEM_COMMIT); // the whole 64 KiB
    CHECK(Query(backing + 0x20000).State == MEM_RESERVE);

    memory.Map(0x40000, 0x30000, 0x2000, ReadWrite, false);
    CHECK(Query(backing + 0x30000).State == MEM_COMMIT);
    u8* const view = memory.VirtualBasePointer() + 0x40000;
    view[0] = 0x5a;
    CHECK(backing[0x30000] == 0x5a);
    memory.Protect(0x40000, 0x1000, Common::MemoryPermission::Read);
    CHECK(Query(view).Protect == PAGE_READONLY);

    // Out of commit, Map leaves the range unmapped instead of a view over reserved pages.
    Common::HostMemoryTestAccess::FailCommits(memory, true);
    CHECK_FALSE(memory.MarkUsed(0x60000, 0x1000));
    memory.Map(0x80000, 0x70000, 0x1000, ReadWrite, false);
    CHECK(Query(backing + 0x70000).State == MEM_RESERVE);
    CHECK(Query(memory.VirtualBasePointer() + 0x80000).Type != MEM_MAPPED);
    Common::HostMemoryTestAccess::FailCommits(memory, false);
    CHECK(Query(backing + 0x60000).State == MEM_RESERVE);
}

TEST_CASE("Windows guest memory the fault handler can't track is committed whole",
          "[host_memory_commit]") {
    // The fault handler tracks 16 sections: past them a reserved one would fault with no handler.
    constexpr size_t Count = 17;
    std::vector<std::unique_ptr<Common::HostMemory>> memories;
    for (size_t i = 0; i < Count; ++i) {
        memories.push_back(std::make_unique<Common::HostMemory>(Backing, Virtual));
        REQUIRE(memories.back()->BackingBasePointer() != nullptr);
        if (memories.back()->VirtualBasePointer() == nullptr) {
            SKIP("no fastmem arena");
        }
    }
    size_t committed_whole = 0;
    for (const auto& memory : memories) {
        u8* const backing = memory->BackingBasePointer();
        if (Query(backing).State != MEM_COMMIT) {
            continue;
        }
        ++committed_whole;
        CHECK(Query(backing + Backing - 1).State == MEM_COMMIT);
        // Nothing handed this page out: a host access must not need the handler.
        backing[Backing - 1] = 0x5a;
        CHECK(backing[Backing - 1] == 0x5a);
        CHECK(memory->CommittedBytes() == 0);
    }
    CHECK(committed_whole >= 1);
    CHECK(Query(memories.front()->BackingBasePointer()).State == MEM_RESERVE);

    // Their slots come back once they are gone.
    memories.clear();
    Common::HostMemory memory{Backing, Virtual};
    REQUIRE(memory.BackingBasePointer() != nullptr);
    CHECK(Query(memory.BackingBasePointer()).State == MEM_RESERVE);
}

TEST_CASE("Windows guest memory is committed whole when the fault handler can't be installed",
          "[host_memory_commit]") {
    {
        Common::HostMemoryTestAccess access{false};
        access.AllowFastmem();
        access.FailFaultHandler();
        const size_t backing_size = access.BackingSize();
        // Every section, not only the first, while the registration keeps failing.
        std::vector<std::unique_ptr<Common::HostMemory>> memories;
        for (size_t i = 0; i < 2; ++i) {
            memories.push_back(std::make_unique<Common::HostMemory>(Backing, Virtual));
            REQUIRE(memories.back()->BackingBasePointer() != nullptr);
            if (memories.back()->VirtualBasePointer() == nullptr) {
                SKIP("no fastmem arena");
            }
        }
        CHECK(access.FastmemAttempts() == 2);
        for (const auto& memory : memories) {
            u8* const backing = memory->BackingBasePointer();
            CHECK(Query(backing).State == MEM_COMMIT);
            CHECK(Query(backing + backing_size - 1).State == MEM_COMMIT);
            // Nothing handed this page out: with no handler, the access must not need one.
            backing[backing_size - 1] = 0x5a;
            CHECK(backing[backing_size - 1] == 0x5a);
            CHECK(memory->CommittedBytes() == 0);
        }
    }
    // Once the injected failure is gone, a new section reserves again, and a write to a page
    // nothing handed out is committed by the fault handler.
    Common::HostMemory memory{Backing, Virtual};
    u8* const backing = memory.BackingBasePointer();
    REQUIRE(backing != nullptr);
    CHECK(Query(backing).State == MEM_RESERVE);
    backing[0] = 0x5a;
    CHECK(backing[0] == 0x5a);
    CHECK(Query(backing).State == MEM_COMMIT);
}

TEST_CASE("The fault handler commits a section's pages while other sections come and go",
          "[host_memory_commit]") {
    Common::HostMemory memory{Backing, Virtual};
    u8* const backing = memory.BackingBasePointer();
    REQUIRE(backing != nullptr);
    if (memory.VirtualBasePointer() == nullptr) {
        SKIP("no fastmem arena");
    }
    // Another thread registers and removes sections the whole time, reusing the handler's slots.
    // A handler that read a slot's range from two registrations, or committed in a view that went,
    // shows here as a missed or wrong commit, or as an access violation.
    // A jthread: a REQUIRE that throws below stops and joins it on the way out, where a joinable
    // std::thread would end the whole tests binary (std::terminate).
    std::atomic<size_t> churned{0};
    std::jthread churn{[&churned](std::stop_token stop) {
        while (!stop.stop_requested()) {
            const Common::HostMemory other{Backing, Virtual};
            churned.fetch_add(1, std::memory_order_relaxed);
        }
    }};
    // On a busy machine the rounds below could otherwise end before the thread starts.
    while (churned.load(std::memory_order_relaxed) == 0) {
        std::this_thread::yield();
    }
    for (size_t round = 0; round < 64; ++round) {
        Common::HostMemory section{Backing, Virtual};
        u8* const base = section.BackingBasePointer();
        REQUIRE(base != nullptr);
        for (size_t offset = 0; offset < Backing; offset += 0x10000) {
            if (Query(base + offset).State != MEM_RESERVE) {
                continue; // committed whole: past the tracked slots
            }
            base[offset] = static_cast<u8>(round);
            CHECK(base[offset] == static_cast<u8>(round));
            CHECK(Query(base + offset).State == MEM_COMMIT);
        }
    }
    for (size_t offset = 0; offset < Backing; offset += 0x10000) {
        backing[offset] = 0x5a;
        CHECK(backing[offset] == 0x5a);
    }
    churn.request_stop();
    churn.join();
    CHECK(churned.load() > 0);
}

#ifdef _MSC_VER
namespace {
// The fault handler's pause in the test below: says it stopped, waits to be let go, and records
// when it was, still holding the view (before the handler commits and lets go of it).
std::atomic<bool> g_handler_paused{false};
std::atomic<bool> g_handler_released{false};
std::atomic<int> g_order{0};
std::atomic<int> g_handler_resumed{0};
std::atomic<bool> g_teardown_entered{false};
void PauseHandler() {
    g_handler_paused.store(true);
    while (!g_handler_released.load()) {
        std::this_thread::yield();
    }
    g_handler_resumed = ++g_order;
}
void TeardownEntered() {
    g_teardown_entered.store(true);
}

/// VirtualQuery without Catch2's REQUIRE: for the interval in which the handler is paused, where a
/// throw would unwind into the threads' joins before the pause is released. False if it failed.
bool QueryQuiet(const void* address, MEMORY_BASIC_INFORMATION& info) {
    return VirtualQuery(address, &info, sizeof(info)) == sizeof(info);
}

// Writes the byte; false if the access still faulted after the vectored handler. That happens
// when the handler declined it, or when the teardown unmapped the view between the handler's
// return and the retried instruction (an access to a section while it is destroyed, which the
// hold does not cover). Kept apart from C++ objects with destructors, which __try does not allow
// beside it. SEH needs MSVC or clang-cl: MinGW builds leave the test out.
// clang only catches an access violation raised in a function called from the __try: with the store
// in the __try itself it drops the __except, and the fault ends the tests binary.
__declspec(noinline) void StoreByte(volatile u8* address, u8 value) {
    *address = value;
}
bool WriteByte(volatile u8* address, u8 value) {
    __try {
        StoreByte(address, value);
        return true;
    } __except (GetExceptionCode() == EXCEPTION_ACCESS_VIOLATION ? EXCEPTION_EXECUTE_HANDLER
                                                                 : EXCEPTION_CONTINUE_SEARCH) {
        return false;
    }
}
} // namespace

TEST_CASE("A write that still faults after the vectored handler is caught",
          "[host_memory_commit]") {
    void* const page = VirtualAlloc(nullptr, 0x1000, MEM_RESERVE, PAGE_NOACCESS);
    REQUIRE(page != nullptr);
    SCOPE_EXIT {
        VirtualFree(page, 0, MEM_RELEASE);
    };
    CHECK_FALSE(WriteByte(static_cast<u8*>(page), 0x5a));
}

TEST_CASE("A section's teardown waits for a fault handler that accepted it",
          "[host_memory_commit]") {
    auto memory = std::make_unique<Common::HostMemory>(Backing, Virtual);
    u8* const backing = memory->BackingBasePointer();
    REQUIRE(backing != nullptr);
    if (memory->VirtualBasePointer() == nullptr) {
        SKIP("no fastmem arena");
    }
    REQUIRE(Query(backing + 0x10000).State == MEM_RESERVE);
    g_handler_paused = false;
    g_handler_released = false;
    g_order = 0;
    g_handler_resumed = 0;
    g_teardown_entered = false;
    Common::HostMemoryTestAccess::SetFaultCommitPause(&PauseHandler);
    Common::HostMemoryTestAccess::SetRemoveRangeEntered(&TeardownEntered);
    SCOPE_EXIT {
        g_handler_released = true;
        Common::HostMemoryTestAccess::SetFaultCommitPause(nullptr);
        Common::HostMemoryTestAccess::SetRemoveRangeEntered(nullptr);
    };
    std::atomic<bool> written{false};
    std::jthread writer{[&] {
        // Faults: the handler accepts it and pauses before committing.
        written = WriteByte(backing + 0x10000, 0x5a);
    }};
    // Declared after the threads, so it runs before their joins: whatever leaves this scope, the
    // handler is let go first and the joins can't wait on it.
    SCOPE_EXIT {
        g_handler_released = true;
    };
    // A handler that declines the fault (or isn't the one that sees it) never pauses: the write
    // then fails in WriteByte and the writer ends. Give up after a deadline instead of waiting.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (!g_handler_paused.load() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::yield();
    }
    if (!g_handler_paused.load()) {
        g_handler_released = true;
        writer.join();
        FAIL("the fault handler never accepted the write (written: " << written.load() << ")");
    }
    // The handler holds the view, before its commit. A teardown now must not unmap it.
    std::atomic<int> teardown_done{0};
    std::jthread teardown{[&] {
        memory.reset();
        teardown_done = ++g_order;
    }};
    SCOPE_EXIT {
        g_handler_released = true; // before the teardown's join, as for the writer's
    };
    // Nothing in the interval until the handler is let go may throw (see QueryQuiet): the results
    // are recorded and checked after.
    const auto entered_deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (!g_teardown_entered.load() && std::chrono::steady_clock::now() < entered_deadline) {
        std::this_thread::yield();
    }
    const bool entered = g_teardown_entered.load();
    // The teardown is inside RemoveRange, waiting for the handler. Give it time to go on wrongly.
    std::this_thread::sleep_for(std::chrono::milliseconds{100});
    const int done_while_held = teardown_done.load();
    MEMORY_BASIC_INFORMATION view{};
    MEMORY_BASIC_INFORMATION page{};
    const bool queried = QueryQuiet(backing, view) && QueryQuiet(backing + 0x10000, page);
    // Let the handler go: it commits in the view that is still mapped, and only once it has let
    // go does the teardown remove the registration and unmap.
    g_handler_released = true;
    writer.join();
    teardown.join();
    CHECK(entered);
    CHECK(done_while_held == 0);
    REQUIRE(queried);
    CHECK(view.Type == MEM_MAPPED);
    CHECK(page.State == MEM_RESERVE);
    CHECK(g_handler_resumed.load() == 1);
    CHECK(teardown_done.load() == 2);
    // Once the handler let go, the teardown may unmap before the retried store runs: the order
    // above is what the hold guarantees, the store's fate is not.
    if (!written.load()) {
        WARN("the retried write ran after the teardown unmapped the view");
    }
}
#endif
#endif

TEST_CASE("Kernel allocations fail softly when guest memory can't be committed",
          "[core][kernel][host_memory_commit]") {
    ScopedSystemTestContext environment;
    Core::System system;
    system.Initialize();
    auto& kernel = system.Kernel();
    Kernel::KThread bootstrap{kernel};
    REQUIRE(Kernel::KThread::InitializeDummyThread(system, &bootstrap, nullptr).IsSuccess());
    kernel.SetCurrentEmuThread(&bootstrap);
    kernel.Initialize();

    using Manager = Kernel::KMemoryManager;
    auto& manager = kernel.MemoryManager();
    const u32 option = Manager::EncodeOption(Manager::Pool::Application,
                                             Manager::Direction::FromFront);
    const size_t free_before = manager.GetFreeSize(Manager::Pool::Application);
    auto& buffer = system.DeviceMemory().buffer;
    constexpr size_t Pages = 32;

    Common::HostMemoryTestAccess::FailCommits(buffer, true);
    CHECK(manager.AllocateAndOpenContinuous(Pages, 1, option) == 0);
    {
        Kernel::KPageGroup group{kernel,
                                 kernel.GetSystemSystemResource().GetBlockInfoManagerPointer()};
        CHECK(manager.AllocateAndOpen(&group, Pages, option) == Kernel::ResultOutOfMemory);
        CHECK(group.GetNumPages() == 0);
    }
    // Nothing leaked: every page went back to the pool.
    CHECK(manager.GetFreeSize(Manager::Pool::Application) == free_before);

    // A failure after the first blocks frees those too.
    for (size_t succeeded = 1; succeeded <= 3; ++succeeded) {
        Kernel::KPageGroup group{kernel,
                                 kernel.GetSystemSystemResource().GetBlockInfoManagerPointer()};
        Common::HostMemoryTestAccess::FailCommitsAfter(buffer, succeeded);
        CHECK(manager.AllocateAndOpen(&group, Pages * 4 + 1, option) ==
              Kernel::ResultOutOfMemory);
        CHECK(group.GetNumPages() == 0);
        CHECK(manager.GetFreeSize(Manager::Pool::Application) == free_before);
    }

    Common::HostMemoryTestAccess::FailCommits(buffer, false);
    const Kernel::KPhysicalAddress block = manager.AllocateAndOpenContinuous(Pages, 1, option);
    CHECK(block != 0);
    {
        Kernel::KPageGroup group{kernel,
                                 kernel.GetSystemSystemResource().GetBlockInfoManagerPointer()};
        REQUIRE(manager.AllocateAndOpen(&group, Pages, option).IsSuccess());
        CHECK(group.GetNumPages() == Pages);
        group.Close(kernel);
    }
    if (block != 0) {
        manager.Close(block, Pages);
    }
    CHECK(manager.GetFreeSize(Manager::Pool::Application) == free_before);

    system.CoreTiming().ClearPendingEvents();
    kernel.Shutdown();
    kernel.SetCurrentEmuThread(nullptr);
    kernel.UnregisterKernelObject(&bootstrap);
}

TEST_CASE("An allocation that doesn't fit in the host's commit takes none of it",
          "[core][kernel][host_memory_commit]") {
    ScopedSystemTestContext environment;
    Core::System system;
    system.Initialize();
    auto& kernel = system.Kernel();
    Kernel::KThread bootstrap{kernel};
    REQUIRE(Kernel::KThread::InitializeDummyThread(system, &bootstrap, nullptr).IsSuccess());
    kernel.SetCurrentEmuThread(&bootstrap);
    kernel.Initialize();

    using Manager = Kernel::KMemoryManager;
    using Access = Common::HostMemoryTestAccess;
    auto& manager = kernel.MemoryManager();
    auto& buffer = system.DeviceMemory().buffer;
    const u32 option = Manager::EncodeOption(Manager::Pool::Application,
                                             Manager::Direction::FromFront);
    const size_t free_before = manager.GetFreeSize(Manager::Pool::Application);
    const u64 committed_before = buffer.CommittedBytes();
    const u64 refused_before = Common::HostMemory::RefusedCommits();
    constexpr size_t Pages = 0x1000;

    const auto allocate = [&] {
        Kernel::KPageGroup group{kernel,
                                 kernel.GetSystemSystemResource().GetBlockInfoManagerPointer()};
        const Result result = manager.AllocateAndOpen(&group, Pages, option);
        if (result.IsSuccess()) {
            group.Close(kernel);
        }
        return result;
    };
    // Only a reserved section (Windows) has anything left to commit, so only there is it refused.
    if (committed_before != 0) {
        constexpr size_t Unlimited = size_t{1} << 40;
        Access::SetCommitRoom(buffer, Pages * 0x1000 / 2);
        Access::FailCommitsAfter(buffer, Unlimited);
        CHECK(allocate() == Kernel::ResultOutOfMemory);
        CHECK(manager.AllocateAndOpenContinuous(Pages, 1, option) == 0);
        CHECK(Access::CommitsLeft(buffer) == Unlimited);
        CHECK(buffer.CommittedBytes() == committed_before);
        CHECK(Common::HostMemory::RefusedCommits() == refused_before + 2);
        CHECK(manager.GetFreeSize(Manager::Pool::Application) == free_before);
        Access::FailCommits(buffer, false);
    } else {
        Access::SetCommitRoom(buffer, 0);
        CHECK(allocate().IsSuccess());
        CHECK(Common::HostMemory::RefusedCommits() == refused_before);
    }
    Access::SetCommitRoom(buffer, Access::UnlimitedCommitRoom);
    CHECK(allocate().IsSuccess());
    CHECK(manager.GetFreeSize(Manager::Pool::Application) == free_before);

    system.CoreTiming().ClearPendingEvents();
    kernel.Shutdown();
    kernel.SetCurrentEmuThread(nullptr);
    kernel.UnregisterKernelObject(&bootstrap);
}

TEST_CASE("What Lichii uses has the game's memory once", "[host_memory_commit]") {
    constexpr size_t Size = size_t{256} << 20;
    const auto used = [] { return Common::MemoryNumbers::Now().pc_lichii.value_or(0); };
    const u64 before = used();
#if defined(_WIN32) || defined(__linux__) || defined(__APPLE__)
    REQUIRE(before != 0);
    {
        Common::HostMemory memory{Size, Size * 2};
        REQUIRE(memory.BackingBasePointer() != nullptr);
        REQUIRE(memory.CommitBacking(0, Size));
        std::memset(memory.BackingBasePointer(), 1, Size);
        if (memory.VirtualBasePointer() != nullptr) {
            memory.Map(0, 0, Size, Common::MemoryPermission::ReadWrite, false);
            for (size_t at = 0; at < Size; at += 0x1000) {
                REQUIRE(memory.VirtualBasePointer()[at] == 1);
            }
        }
        const u64 added = used() - before;
        CHECK(added >= Size * 7 / 8);
        CHECK(added <= Size * 5 / 4);
    }
    CHECK(used() <= before + Size / 4);
#endif
}

TEST_CASE("Guest memory counts as still to be committed until it is committed or released",
          "[host_memory_commit]") {
    const u64 before = Common::HostMemory::UncommittedGuestBytes();
    {
        Common::HostMemory memory{Backing, Virtual};
        REQUIRE(memory.BackingBasePointer() != nullptr);
        const u64 reserved = Common::HostMemory::UncommittedGuestBytes() - before;
#ifdef _WIN32
        if (memory.VirtualBasePointer() != nullptr) {
            CHECK(reserved == Backing);
            CHECK(memory.UncommittedBytes(0x1000, 0x20000) == 0x20000);
        }
#else
        CHECK(reserved == 0);
        CHECK(memory.UncommittedBytes(0x1000, 0x20000) == 0);
#endif
        REQUIRE(memory.CommitBacking(0x10000, 0x1000));
        REQUIRE(memory.CommitBacking(0x10000, 0x10000));
        if (reserved != 0) {
            CHECK(Common::HostMemory::UncommittedGuestBytes() - before == Backing - 0x10000);
            CHECK(memory.UncommittedBytes(0x1000, 0x20000) == 0x10000);
        }
        Common::HostMemory moved{std::move(memory)};
        REQUIRE(moved.BackingBasePointer() != nullptr);
    }
    CHECK(Common::HostMemory::UncommittedGuestBytes() == before);
}

#ifdef _WIN32
TEST_CASE("Textures leave room for the guest memory still to be committed",
          "[host_memory_commit]") {
    const std::optional<u64> room = Common::GetProcessCommitRoom();
    REQUIRE(room.has_value());
    // More than Windows has left, with 1 GiB for what other programs give back meanwhile.
    const size_t size = Common::AlignUp(*room, size_t{1} << 30) + (size_t{1} << 30);
    Common::HostMemory memory{size, Virtual};
    if (memory.VirtualBasePointer() == nullptr) {
        SKIP("no fastmem arena");
    }
    CHECK(Common::HostMemory::SpareCommitRoom() == std::optional<u64>{0});
    // Windows itself refuses this, and nothing was taken.
    CHECK_FALSE(memory.HasCommitRoom(size_t{1} << 46));
    CHECK(memory.CommittedBytes() == 0);
    CHECK(memory.HasCommitRoom(0x10000));
}

namespace {
/// Bytes of the guest memory section that Windows holds committed.
size_t CommittedBytes(const Common::HostMemory& memory) {
    const u8* const base = memory.BackingBasePointer();
    const u8* const end = base + memory.BackingSize();
    size_t committed = 0;
    for (const u8* at = base; at < end;) {
        const MEMORY_BASIC_INFORMATION info = Query(at);
        const u8* const region_end =
            (std::min)(static_cast<const u8*>(info.BaseAddress) + info.RegionSize, end);
        if (info.State == MEM_COMMIT) {
            committed += size_t(region_end - at);
        }
        at = region_end;
    }
    return committed;
}
} // namespace
#endif

TEST_CASE("The kernel reports a refused commit of its own memory instead of starting on it",
          "[core][kernel][host_memory_commit]") {
    ScopedSystemTestContext environment;
    Core::System system;
    system.Initialize();
    auto& kernel = system.Kernel();
    Kernel::KThread bootstrap{kernel};
    REQUIRE(Kernel::KThread::InitializeDummyThread(system, &bootstrap, nullptr).IsSuccess());
    kernel.SetCurrentEmuThread(&bootstrap);
    auto& buffer = system.DeviceMemory().buffer;
#ifdef _WIN32
    // Whether pages of the section are still only reserved: only then can the committed bytes
    // show that nothing touched a refused page.
    const size_t committed_before = CommittedBytes(buffer);
    const bool reserved = committed_before < buffer.BackingSize();
#endif

    SECTION("Every commit refused") {
        // Persistent exhaustion: the first region outside the user pools is refused, and
        // Initialize must stop before the slab heaps write into it.
        Common::HostMemoryTestAccess::FailCommits(buffer, true);
        CHECK(kernel.Initialize().IsFailure());
#ifdef _WIN32
        if (reserved) {
            // A write to a refused page would have gone through the fault handler, which commits
            // it directly: nothing of the section became committed, so nothing touched it.
            CHECK(CommittedBytes(buffer) == committed_before);
        }
#endif
    }
    SECTION("A later region refused") {
        // The first region commits, the next is refused: Initialize fails, and what was
        // committed stays committed (it is reused by the next attempt).
        Common::HostMemoryTestAccess::FailCommitsAfter(buffer, 1);
        CHECK(kernel.Initialize().IsFailure());
#ifdef _WIN32
        if (reserved) {
            CHECK(CommittedBytes(buffer) > committed_before);
        }
#endif
    }

    // Once the host commits again, the same kernel starts.
    Common::HostMemoryTestAccess::FailCommits(buffer, false);
    REQUIRE(kernel.Initialize().IsSuccess());
    CHECK(kernel.MemoryManager().GetFreeSize(Kernel::KMemoryManager::Pool::Application) != 0);

    system.CoreTiming().ClearPendingEvents();
    kernel.Shutdown();
    kernel.SetCurrentEmuThread(nullptr);
    kernel.UnregisterKernelObject(&bootstrap);
}

TEST_CASE("A kernel start refused at any of its commits fails whole or starts on backed memory",
          "[core][kernel][host_memory_commit]") {
    ScopedSystemTestContext environment;
    Core::System system;
    system.Initialize();
    auto& kernel = system.Kernel();
    Kernel::KThread bootstrap{kernel};
    REQUIRE(Kernel::KThread::InitializeDummyThread(system, &bootstrap, nullptr).IsSuccess());
    kernel.SetCurrentEmuThread(&bootstrap);
    auto& buffer = system.DeviceMemory().buffer;
    // A failed REQUIRE throws: a kernel still up is shut down before System goes, and the
    // bootstrap thread is not left current for later cases.
    bool started = false;
    const auto stop = [&] {
        system.CoreTiming().ClearPendingEvents();
        kernel.Shutdown();
        started = false;
    };
    SCOPE_EXIT {
        if (started) {
            stop();
        }
        kernel.SetCurrentEmuThread(nullptr);
        kernel.UnregisterKernelObject(&bootstrap);
    };
    // What a started kernel must hold: the pools' first allocations, made after the kernel's own
    // regions are committed, each on memory of the section.
    const auto check_started = [&] {
        for (const Kernel::KSharedMemory* memory :
             {&kernel.GetFontSharedMem(), &kernel.GetIrsSharedMem(), &kernel.GetTimeSharedMem(),
              &kernel.GetHidBusSharedMem()}) {
            CHECK(memory->IsInitialized());
        }
        Kernel::KPageBuffer* const page = Kernel::KPageBuffer::Allocate(kernel);
        REQUIRE(page != nullptr);
        const u8* const at = reinterpret_cast<const u8*>(page);
        CHECK(at >= buffer.BackingBasePointer());
        CHECK(at < buffer.BackingBasePointer() + buffer.BackingSize());
        Kernel::KPageBuffer::Free(kernel, page);
    };

    // The commits a start makes: the kernel's regions, then the pools' allocations. How many
    // regions there are depends on the memory layout.
    constexpr size_t Unlimited = size_t{1} << 40;
    Common::HostMemoryTestAccess::FailCommitsAfter(buffer, Unlimited);
    started = kernel.Initialize().IsSuccess();
    REQUIRE(started);
    const size_t commits = Unlimited - Common::HostMemoryTestAccess::CommitsLeft(buffer);
    Common::HostMemoryTestAccess::FailCommits(buffer, false);
    check_started();
    stop();
    // At least one region and the page buffer slab heap, before the shared memories.
    REQUIRE(commits >= 10);

    // Each position of the start is refused in turn: the start fails, and the same kernel then
    // starts, or it starts holding only backed memory.
    const auto sweep = [&](auto&& refuse) {
        std::vector<bool> starts;
        for (size_t succeeded = 0; succeeded < commits; ++succeeded) {
            CAPTURE(succeeded);
            refuse(succeeded);
            started = kernel.Initialize().IsSuccess();
            Common::HostMemoryTestAccess::FailCommits(buffer, false);
            starts.push_back(started);
            if (!started) {
                // Nothing of the failed start is left queued: its preemption event, scheduled
                // before the pool allocations, was unscheduled. Time does not move here, so a
                // queued event shows as a next one.
                CHECK_FALSE(system.CoreTiming().Advance().has_value());
                // Once the host commits again, the same kernel starts.
                started = kernel.Initialize().IsSuccess();
                REQUIRE(started);
            }
            check_started();
            CHECK(kernel.MemoryManager().GetFreeSize(Kernel::KMemoryManager::Pool::Application) !=
                  0);
            stop();
        }
        return starts;
    };
    SECTION("Every commit from a point on refused") {
        const std::vector<bool> starts = sweep([&](size_t succeeded) {
            Common::HostMemoryTestAccess::FailCommitsAfter(buffer, succeeded);
        });
        CHECK(starts == Tests::ExpectedKernelStarts(commits, false));
    }
    SECTION("One commit refused") {
        const std::vector<bool> starts = sweep([&](size_t succeeded) {
            Common::HostMemoryTestAccess::FailOneCommitAfter(buffer, succeeded);
        });
        CHECK(starts == Tests::ExpectedKernelStarts(commits, true));
    }
}
