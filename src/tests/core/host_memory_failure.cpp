// SPDX-License-Identifier: GPL-3.0-or-later

#include <chrono>
#include <exception>
#include <functional>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "common/cpu_features.h"
#include "common/memory_numbers.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/device_memory.h"
#include "core/file_sys/vfs/vfs_vector.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/graphics_context.h"
#include "core/hle/kernel/k_memory_manager.h"
#include "core/hle/kernel/k_shared_memory.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/service/am/applet_manager.h"
#include "tests/common/host_memory_test_access.h"
#include "tests/core/kernel_start_commits.h"
#include "tests/core/system_test_context.h"

namespace Kernel {
class KMemoryManagerTestAccess {
public:
    explicit KMemoryManagerTestAccess(size_t successful_allocations)
        : countdown{successful_allocations},
          previous{KMemoryManager::continuous_allocation_failure_countdown} {
        KMemoryManager::continuous_allocation_failure_countdown = &countdown;
    }

    ~KMemoryManagerTestAccess() {
        KMemoryManager::continuous_allocation_failure_countdown = previous;
    }

    bool FailedAllocation() const {
        return KMemoryManager::continuous_allocation_failure_countdown == nullptr;
    }

private:
    size_t countdown;
    size_t* previous;
};
} // namespace Kernel

namespace {
class MemoryFailureWindow final : public Core::Frontend::EmuWindow {
public:
    std::unique_ptr<Core::Frontend::GraphicsContext> CreateSharedContext() const override {
        FAIL("Allocation failure must not initialize the renderer");
        return {};
    }

    bool IsShown() const override {
        return false;
    }
};

/// A game file whose reads run out of memory once `fails` returns true.
class FailingFile final : public FileSys::VectorVfsFile {
public:
    explicit FailingFile(std::function<bool()> fails_)
        : VectorVfsFile{std::vector<u8>(0x1000), "game.bin",
                        std::make_shared<FileSys::VectorVfsDirectory>()},
          fails{std::move(fails_)} {}

    std::size_t Read(u8* data, std::size_t length, std::size_t offset) const override {
        if (fails()) {
            throw std::bad_alloc{};
        }
        return VectorVfsFile::Read(data, length, offset);
    }

private:
    std::function<bool()> fails;
};
} // namespace

TEST_CASE("System rejects missing guest memory before kernel initialization and retries",
          "[host_memory_failure]") {
    ScopedSystemTestContext context;
    const bool previous_switch2 = Settings::CurrentProgramIsSwitch2();
    const auto previous_frequency = Common::g_wall_clock.GetGuestCNTFRQ();
    SCOPE_EXIT {
        Settings::SetCurrentProgramIsSwitch2(previous_switch2);
        Common::g_wall_clock.SetGuestCNTFRQ(previous_frequency);
    };
    Common::HostMemoryTestAccess allocations;
    Common::MemoryNumbers::ForgetRefused();
    Core::System system;
    SECTION("Initial allocation fails") {
        REQUIRE_FALSE(system.Initialize());
    }
    SECTION("A new memory layout cannot be allocated") {
        allocations.AllowFallback();
        REQUIRE(system.Initialize());
        allocations.FailFallback();
        Settings::values.memory_layout_mode.SetValue(Settings::MemoryLayout::Memory_6Gb);
    }
    REQUIRE(allocations.FallbackAttempts() == 1);

    MemoryFailureWindow window;
    Service::AM::FrontendAppletParameters params{};
    params.launch_type = Service::AM::LaunchType::ApplicationInitiated;
    CHECK(system.Load(window, "", params) == Core::SystemResultStatus::ErrorMemoryAllocation);
    CHECK_FALSE(system.IsPoweredOn());
    CHECK(allocations.FallbackAttempts() == 2);
    CHECK(system.Load(window, "", params) == Core::SystemResultStatus::ErrorMemoryAllocation);
    CHECK(allocations.FallbackAttempts() == 3);
    const auto refusal = Common::MemoryNumbers::LastRefusal();
    REQUIRE(refusal);
    CHECK(refusal->refused_pc == allocations.BackingSize());
    CHECK_FALSE(refusal->refused_graphics);

    allocations.AllowFallback();
    REQUIRE(system.Initialize());
    REQUIRE(system.DeviceMemory().buffer.BackingBasePointer() != nullptr);
    CHECK(allocations.FallbackAttempts() == 4);
}

TEST_CASE("System reports a refused kernel memory commit and boots once commits succeed",
          "[host_memory_failure][host_memory_commit]") {
    ScopedSystemTestContext context;
    const bool previous_switch2 = Settings::CurrentProgramIsSwitch2();
    const auto previous_frequency = Common::g_wall_clock.GetGuestCNTFRQ();
    SCOPE_EXIT {
        Settings::SetCurrentProgramIsSwitch2(previous_switch2);
        Common::g_wall_clock.SetGuestCNTFRQ(previous_frequency);
    };
    Core::System system;
    REQUIRE(system.Initialize());
    auto& buffer = system.DeviceMemory().buffer;

    MemoryFailureWindow window;
    Service::AM::FrontendAppletParameters params{};
    params.launch_type = Service::AM::LaunchType::ApplicationInitiated;

    // The kernel's own regions can't be committed: Load reports it before anything else starts.
    Common::MemoryNumbers::ForgetRefused();
    Common::HostMemoryTestAccess::FailCommits(buffer, true);
    CHECK(system.Load(window, "", params) == Core::SystemResultStatus::ErrorMemoryAllocation);
    CHECK_FALSE(system.IsPoweredOn());
    const auto refusal = Common::MemoryNumbers::LastRefusal();
    REQUIRE(refusal);
    CHECK(refusal->refused_pc.value_or(0) != 0);
    Common::MemoryNumbers::ForgetRefused();
    CHECK_FALSE(Common::MemoryNumbers::LastRefusal());
    CHECK_FALSE(Common::MemoryNumbers::Now().refused_pc);

    // With commits allowed again the kernel initializes on the same guest memory. The empty path
    // has no loader: Load reports that only once the kernel is up, and shuts it down again.
    Common::HostMemoryTestAccess::FailCommits(buffer, false);
    CHECK(system.Load(window, "", params) == Core::SystemResultStatus::ErrorGetLoader);
    CHECK_FALSE(system.IsPoweredOn());
}

TEST_CASE("Kernel allocation failure aborts boot and permits a retry", "[host_memory_failure]") {
    const size_t successful_allocations = GENERATE(0, 1, 2, 3, 4);
    CAPTURE(successful_allocations);
    ScopedSystemTestContext context;
    const bool previous_switch2 = Settings::CurrentProgramIsSwitch2();
    const auto previous_frequency = Common::g_wall_clock.GetGuestCNTFRQ();
    SCOPE_EXIT {
        Settings::SetCurrentProgramIsSwitch2(previous_switch2);
        Common::g_wall_clock.SetGuestCNTFRQ(previous_frequency);
    };
    Settings::SetCurrentProgramIsSwitch2(false);

    Core::System system;
    REQUIRE(system.Initialize());
    MemoryFailureWindow window;
    Service::AM::FrontendAppletParameters params{};
    params.launch_type = Service::AM::LaunchType::ApplicationInitiated;
    auto& kernel = system.Kernel();
    Common::MemoryNumbers::ForgetRefused();
    {
        Kernel::KMemoryManagerTestAccess allocation{successful_allocations};
        CHECK(system.Load(window, "", params) == Core::SystemResultStatus::ErrorMemoryAllocation);
        CHECK(allocation.FailedAllocation());
        CHECK_FALSE(system.IsPoweredOn());
        CHECK(kernel.GetSystemResourceLimit() == nullptr);
        // The guest memory was full, so no size is known.
        const auto refusal = Common::MemoryNumbers::LastRefusal();
        REQUIRE(refusal);
        CHECK_FALSE(refusal->refused_pc);
    }

    REQUIRE(kernel.Initialize().IsSuccess());
    SCOPE_EXIT {
        system.CoreTiming().ClearPendingEvents();
        kernel.Shutdown();
    };
    CHECK(kernel.GetFontSharedMem().IsInitialized());
    CHECK(kernel.GetIrsSharedMem().IsInitialized());
    CHECK(kernel.GetTimeSharedMem().IsInitialized());
    CHECK(kernel.GetHidBusSharedMem().IsInitialized());
}

TEST_CASE("System reports a commit refused at any position of the kernel's start and boots after",
          "[host_memory_failure][host_memory_commit]") {
    ScopedSystemTestContext context;
    const bool previous_switch2 = Settings::CurrentProgramIsSwitch2();
    const auto previous_frequency = Common::g_wall_clock.GetGuestCNTFRQ();
    SCOPE_EXIT {
        Settings::SetCurrentProgramIsSwitch2(previous_switch2);
        Common::g_wall_clock.SetGuestCNTFRQ(previous_frequency);
    };
    // Multicore, the host timing thread runs while the kernel starts and is abandoned, as in the
    // emulator. The context restores the setting.
    bool multicore = false;
    SECTION("Single core") {}
    SECTION("Multicore") {
        multicore = true;
    }
    Settings::values.use_multi_core.SetValue(multicore);
    Core::System system;
    REQUIRE(system.Initialize());
    auto& buffer = system.DeviceMemory().buffer;
    if (multicore) {
        // The thread starts asynchronously.
        for (int wait = 0; wait < 100 && !system.CoreTiming().HasStarted(); ++wait) {
            std::this_thread::sleep_for(std::chrono::milliseconds{10});
        }
        REQUIRE(system.CoreTiming().HasStarted());
    }

    MemoryFailureWindow window;
    Service::AM::FrontendAppletParameters params{};
    params.launch_type = Service::AM::LaunchType::ApplicationInitiated;

    // The commits a Load makes before it finds no loader for the empty path.
    constexpr size_t Unlimited = size_t{1} << 40;
    Common::HostMemoryTestAccess::FailCommitsAfter(buffer, Unlimited);
    REQUIRE(system.Load(window, "", params) == Core::SystemResultStatus::ErrorGetLoader);
    const size_t commits = Unlimited - Common::HostMemoryTestAccess::CommitsLeft(buffer);
    Common::HostMemoryTestAccess::FailCommits(buffer, false);
    // At least one kernel region and the page buffer slab heap, before the four shared memories'
    // eight commits.
    REQUIRE(commits >= 10);

    // Each refused alone: a start that fails is reported as ErrorMemoryAllocation, with nothing
    // powered on, and the next Load starts the kernel and shuts it down again in full
    // (ShutdownMainProcess, after the missing loader).
    std::vector<bool> starts;
    for (size_t succeeded = 0; succeeded < commits; ++succeeded) {
        CAPTURE(succeeded);
        Common::HostMemoryTestAccess::FailOneCommitAfter(buffer, succeeded);
        const Core::SystemResultStatus result = system.Load(window, "", params);
        Common::HostMemoryTestAccess::FailCommits(buffer, false);
        CHECK((result == Core::SystemResultStatus::ErrorMemoryAllocation ||
               result == Core::SystemResultStatus::ErrorGetLoader));
        starts.push_back(result == Core::SystemResultStatus::ErrorGetLoader);
        CHECK_FALSE(system.IsPoweredOn());
        CHECK(system.Load(window, "", params) == Core::SystemResultStatus::ErrorGetLoader);
        CHECK_FALSE(system.IsPoweredOn());
    }
    CHECK(starts == Tests::ExpectedKernelStarts(commits, true));
}

TEST_CASE("An exception while a game loads shuts the kernel down", "[host_memory_failure]") {
    ScopedSystemTestContext context;
    const bool previous_switch2 = Settings::CurrentProgramIsSwitch2();
    const auto previous_frequency = Common::g_wall_clock.GetGuestCNTFRQ();
    SCOPE_EXIT {
        Settings::SetCurrentProgramIsSwitch2(previous_switch2);
        Common::g_wall_clock.SetGuestCNTFRQ(previous_frequency);
    };

    std::optional<Core::System> system{std::in_place};
    REQUIRE(system->Initialize());
    auto& kernel = system->Kernel();
    const auto file = std::make_shared<FailingFile>(
        [&kernel] { return kernel.GetSystemResourceLimit() != nullptr; });
    system->SetFilesystem(std::make_shared<FileSys::VfsFilesystem>(
        std::make_shared<FileSys::VectorVfsDirectory>(std::vector<FileSys::VirtualFile>{file})));

    MemoryFailureWindow window;
    Service::AM::FrontendAppletParameters params{};
    params.launch_type = Service::AM::LaunchType::ApplicationInitiated;
    CHECK_THROWS_AS(system->Load(window, "game.bin", params), std::bad_alloc);
    CHECK(kernel.GetSystemResourceLimit() == nullptr);
    CHECK_FALSE(system->IsPoweredOn());

    // Lichii quits after such an exception, which crashed on the kernel that was still up.
    system.reset();
}

TEST_CASE("An exception while a game loads becomes an error and the next game loads",
          "[host_memory_failure]") {
    ScopedSystemTestContext context;
    const bool previous_switch2 = Settings::CurrentProgramIsSwitch2();
    const auto previous_frequency = Common::g_wall_clock.GetGuestCNTFRQ();
    SCOPE_EXIT {
        Settings::SetCurrentProgramIsSwitch2(previous_switch2);
        Common::g_wall_clock.SetGuestCNTFRQ(previous_frequency);
    };

    Core::System system;
    REQUIRE(system.Initialize());
    auto& kernel = system.Kernel();
    std::exception_ptr thrown;
    bool with_kernel = false;
    const auto file = std::make_shared<FailingFile>([&] {
        if (thrown && with_kernel == (kernel.GetSystemResourceLimit() != nullptr)) {
            std::rethrow_exception(std::exchange(thrown, nullptr));
        }
        return false;
    });
    system.SetFilesystem(std::make_shared<FileSys::VfsFilesystem>(
        std::make_shared<FileSys::VectorVfsDirectory>(std::vector<FileSys::VirtualFile>{file})));

    MemoryFailureWindow window;
    Service::AM::FrontendAppletParameters params{};
    params.launch_type = Service::AM::LaunchType::ApplicationInitiated;
    const auto check = [&](std::exception_ptr exception, Core::SystemResultStatus expected) {
        for (const bool up : {false, true}) {
            CAPTURE(up);
            thrown = exception;
            with_kernel = up;
            CHECK(system.TryLoad(window, "game.bin", params) == expected);
            CHECK_FALSE(thrown);
            CHECK(kernel.GetSystemResourceLimit() == nullptr);
            CHECK_FALSE(system.IsPoweredOn());
            CHECK(system.TryLoad(window, "game.bin", params) ==
                  Core::SystemResultStatus::ErrorGetLoader);
        }
    };
    check(std::make_exception_ptr(std::bad_alloc{}),
          Core::SystemResultStatus::ErrorMemoryAllocation);
    check(std::make_exception_ptr(std::runtime_error{"unreadable"}),
          Core::SystemResultStatus::ErrorUnknown);
}
