// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <chrono>
#include <memory>
#include <optional>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include "common/cpu_features.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/graphics_context.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_scoped_resource_reservation.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/k_worker_task_manager.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/service/am/applet_manager.h"
#include "tests/core/system_test_context.h"

namespace {

bool InThreadList(Kernel::KernelCore& kernel, Kernel::KProcess& process,
                  const Kernel::KThread* thread) {
    Kernel::KScopedLightLock lk{process.GetListLock()};
    for (const auto& listed : process.GetThreadList()) {
        if (&listed == thread) {
            return true;
        }
    }
    return false;
}

class HeadlessWindow final : public Core::Frontend::EmuWindow {
public:
    std::unique_ptr<Core::Frontend::GraphicsContext> CreateSharedContext() const override {
        return {};
    }

    bool IsShown() const override {
        return false;
    }
};

/// A game's kernel with one process. The cores never start, so all that runs is the worker thread
/// that finishes the termination of threads that exited.
class KernelSession {
public:
    explicit KernelSession(Core::System& system_) : system{system_}, kernel{system.Kernel()} {
        REQUIRE(Kernel::KThread::InitializeDummyThread(system, &host, nullptr).IsSuccess());
        kernel.SetCurrentEmuThread(&host);
        REQUIRE(kernel.Initialize().IsSuccess());
        process = Kernel::KProcess::Create(kernel);
        REQUIRE(process->Initialize(kernel, Kernel::Svc::CreateProcessParameter{},
                                    kernel.GetSystemResourceLimit(), false)
                    .IsSuccess());
        Kernel::KProcess::Register(kernel, process);
    }

    Kernel::KThread* CreateThread() {
        Kernel::KScopedResourceReservation reservation(kernel, process,
                                                       Kernel::LimitableResource::ThreadCountMax);
        REQUIRE(reservation.Succeeded());
        auto* const thread = Kernel::KThread::Create(kernel);
        REQUIRE(Kernel::KThread::InitializeDummyThread(system, thread, process).IsSuccess());
        reservation.Commit();
        Kernel::KThread::Register(kernel, thread);
        return thread;
    }

    /// Has the worker finish the thread's termination, as KThread::Exit does. That takes the
    /// process's list lock.
    void ExitThread(Kernel::KThread* thread) {
        Kernel::KWorkerTaskManager::AddTask(kernel, Kernel::KWorkerTaskManager::WorkerType::Exit,
                                            thread);
    }

    /// Has `owner` take the lock that a thread needs to finish its termination.
    void LockThreadList(Kernel::KThread* owner) {
        kernel.SetCurrentEmuThread(owner);
        process->GetListLock().Lock();
        kernel.SetCurrentEmuThread(&host);
    }

    bool Shutdown() {
        process->Close(kernel);
        system.CoreTiming().ClearPendingEvents();
        const bool done = kernel.Shutdown();
        kernel.SetCurrentEmuThread(nullptr);
        kernel.UnregisterKernelObject(&host);
        return done;
    }

    Core::System& system;
    Kernel::KernelCore& kernel;
    Kernel::KThread host{kernel};
    Kernel::KProcess* process{};
};

} // Anonymous namespace

// #1950: at shutdown KProcess::Terminate closes an exited thread's handle before the worker task
// finishes its termination, so the worker's Close destroyed the thread with the scheduler lock
// held. KThread::Finalize then took its process's light locks (thread list, page table for the
// TLS page) without blocking: on contention it went on without the lock, still registered as a
// waiter, and the owner's unlock ended a wait whose queue was gone (SIGSEGV in KThread::EndWait).
TEST_CASE("A thread destroyed by its termination waits for its process's locks",
          "[core][kernel]") {
    ScopedSystemTestContext environment;
    Core::System system;
    system.Initialize();
    auto& kernel = system.Kernel();
    Kernel::KThread bootstrap{kernel};
    REQUIRE(Kernel::KThread::InitializeDummyThread(system, &bootstrap, nullptr).IsSuccess());
    kernel.SetCurrentEmuThread(&bootstrap);
    kernel.Initialize();

    auto* process = Kernel::KProcess::Create(kernel);
    REQUIRE(process->Initialize(kernel, Kernel::Svc::CreateProcessParameter{},
                                kernel.GetSystemResourceLimit(), false)
                .IsSuccess());
    Kernel::KProcess::Register(kernel, process);

    const u32 process_references = process->GetReferenceCount();

    // Its only reference is the one termination closes, as once the process closed its handle.
    Kernel::KScopedResourceReservation reservation(kernel, process,
                                                   Kernel::LimitableResource::ThreadCountMax);
    REQUIRE(reservation.Succeeded());
    auto* thread = Kernel::KThread::Create(kernel);
    REQUIRE(Kernel::KThread::InitializeDummyThread(system, thread, process).IsSuccess());
    reservation.Commit();
    Kernel::KThread::Register(kernel, thread);

    {
        // TerminateChildren and RequestSuspendEmulation hold this lock too.
        Kernel::KScopedLightLock lk{process->GetListLock()};
        Kernel::KWorkerTaskManager::AddTask(kernel, Kernel::KWorkerTaskManager::WorkerType::Exit,
                                            thread);

        // The worker waits for the lock before it unregisters the thread.
        std::this_thread::sleep_for(std::chrono::milliseconds{200});
        bool listed = false;
        for (const auto& t : process->GetThreadList()) {
            listed |= &t == thread;
        }
        CHECK(listed);
    }

    // The thread's destruction ends with KThread::PostDestroy closing its process reference.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds{5};
    while (process->GetReferenceCount() != process_references &&
           std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds{1});
    }
    REQUIRE(process->GetReferenceCount() == process_references);
    CHECK_FALSE(InThreadList(kernel, *process, thread));

    process->Close(kernel);
    system.CoreTiming().ClearPendingEvents();
    kernel.Shutdown();
    kernel.SetCurrentEmuThread(nullptr);
    kernel.UnregisterKernelObject(&bootstrap);
}

// The worker went on with a thread of the closed game while shutdown freed the kernel under it, or
// while the next game's kernel took its place.
TEST_CASE("Kernel shutdown waits for threads that exited to finish", "[core][kernel]") {
    ScopedSystemTestContext environment;
    Core::System system;
    system.Initialize();
    KernelSession session{system};
    auto* const thread = session.CreateThread();

    std::atomic_bool locked{};
    std::atomic_bool released{};
    std::jthread holder{[&] {
        Kernel::KScopedLightLock lk{session.process->GetListLock()};
        locked = true;
        locked.notify_one();
        std::this_thread::sleep_for(std::chrono::milliseconds{300});
        released = true;
    }};
    locked.wait(false);
    session.ExitThread(thread);
    CHECK(session.Shutdown());
    CHECK(released);
}

TEST_CASE("A kernel that a thread still uses at shutdown stays up until it finishes",
          "[core][kernel]") {
    using namespace std::chrono_literals;
    ScopedSystemTestContext environment;
    const bool previous_switch2 = Settings::CurrentProgramIsSwitch2();
    const auto previous_frequency = Common::g_wall_clock.GetGuestCNTFRQ();
    SCOPE_EXIT {
        Settings::SetCurrentProgramIsSwitch2(previous_switch2);
        Common::g_wall_clock.SetGuestCNTFRQ(previous_frequency);
    };
    Core::System system;
    system.Initialize();
    KernelSession session{system};
    Kernel::KThread owner{session.kernel};
    REQUIRE(Kernel::KThread::InitializeDummyThread(system, &owner, nullptr).IsSuccess());
    auto* const thread = session.CreateThread();
    session.LockThreadList(&owner);
    session.ExitThread(thread);

    session.process->Close(session.kernel);
    session.kernel.SetCurrentEmuThread(nullptr);
    session.kernel.UnregisterKernelObject(&session.host);
    system.ShutdownMainProcess();

    HeadlessWindow window;
    Service::AM::FrontendAppletParameters params{};
    params.launch_type = Service::AM::LaunchType::ApplicationInitiated;
    CHECK(system.Load(window, "", params) == Core::SystemResultStatus::ErrorKernelBusy);

    session.kernel.SetCurrentEmuThread(&owner);
    session.process->GetListLock().Unlock();
    session.kernel.SetCurrentEmuThread(nullptr);
    session.kernel.UnregisterKernelObject(&owner);

    auto result = Core::SystemResultStatus::ErrorKernelBusy;
    for (const auto deadline = std::chrono::steady_clock::now() + 30s;
         result == Core::SystemResultStatus::ErrorKernelBusy &&
         std::chrono::steady_clock::now() < deadline;) {
        std::this_thread::sleep_for(1ms);
        result = system.Load(window, "", params);
    }
    CHECK(result == Core::SystemResultStatus::ErrorGetLoader);
}

TEST_CASE("A thread that never finishes exiting doesn't hang shutdown or exit",
          "[core][kernel]") {
    using namespace std::chrono_literals;
    ScopedSystemTestContext environment;
    std::optional<Core::System> system{std::in_place};
    system->Initialize();
    const auto start = std::chrono::steady_clock::now();
    {
        KernelSession session{*system};
        // Never unlocked, by a thread that is never destroyed, as the worker waits for it forever.
        auto* const owner = new Kernel::KThread{session.kernel};
        REQUIRE(Kernel::KThread::InitializeDummyThread(*system, owner, nullptr).IsSuccess());
        auto* const thread = session.CreateThread();
        session.LockThreadList(owner);
        session.ExitThread(thread);
        CHECK_FALSE(session.Shutdown());
    }
    system.reset();
    CHECK(std::chrono::steady_clock::now() - start < 30s);
}
