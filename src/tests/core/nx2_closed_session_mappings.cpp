// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <memory>

#include <catch2/catch_test_macros.hpp>

#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/file_sys/program_metadata.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/graphics_context.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/service/nvdrv/devices/nx2_stub_device.h"
#include "core/hle/service/nvdrv/nvdrv.h"
#include "tests/core/system_test_context.h"
#include "video_core/host1x/host1x.h"

namespace {

class MappingWindow final : public Core::Frontend::EmuWindow {
public:
    std::unique_ptr<Core::Frontend::GraphicsContext> CreateSharedContext() const override {
        return std::make_unique<Core::Frontend::GraphicsContext>();
    }
    bool IsShown() const override {
        return false;
    }
};

} // namespace

TEST_CASE("A closed session's address space hears of no more Switch 2 mappings",
          "[core][nvdrv][nx2_closed_session]") {
    using namespace Service::Nvidia;
    using Devices::Nx2GpuMemoryRegistry;
    ScopedSystemTestContext environment;
    const auto backend = Settings::values.renderer_backend.GetValue();
    SCOPE_EXIT { Settings::values.renderer_backend.SetValue(backend); };
    Settings::values.renderer_backend.SetValue(Settings::RendererBackend::Null);

    MappingWindow window;
    Core::System system;
    REQUIRE(system.Initialize());
    auto& kernel = system.Kernel();
    Kernel::KThread bootstrap{kernel};
    REQUIRE(Kernel::KThread::InitializeDummyThread(system, &bootstrap, nullptr).IsSuccess());
    kernel.SetCurrentEmuThread(&bootstrap);
    REQUIRE(system.InitializeForGpuReplay(window, 0) == Core::SystemResultStatus::Success);
    SCOPE_EXIT {
        system.ShutdownMainProcess();
        kernel.SetCurrentEmuThread(nullptr);
        kernel.UnregisterKernelObject(&bootstrap);
    };

    constexpr u64 size = 0x4000;
    struct Program {
        Kernel::KProcess* process{};
        u64 heap{};
    };
    const auto start = [&] {
        Program program{.process = Kernel::KProcess::Create(kernel)};
        REQUIRE(program.process);
        REQUIRE(program.process
                    ->LoadFromMetadata(kernel, FileSys::ProgramMetadata::GetDefault(), 0x1000, {}, 0)
                    .IsSuccess());
        Kernel::KProcess::Register(kernel, program.process);
        auto& table = program.process->GetPageTable();
        Kernel::KProcessAddress heap{};
        REQUIRE(table.SetMaxHeapSize(size).IsSuccess());
        REQUIRE(table.SetHeapSize(&heap, size).IsSuccess());
        program.heap = GetInteger(heap);
        return program;
    };
    const Program applet = start();
    const Program next = start();
    SCOPE_EXIT {
        applet.process->Close(kernel);
        next.process->Close(kernel);
    };

    auto module = std::make_unique<Module>(system);
    Devices::g_nx2_driver = true;
    SCOPE_EXIT {
        module.reset();
        Devices::g_nx2_driver = false;
        Nx2GpuMemoryRegistry::Get().Reset();
    };
    auto& container = module->GetContainer();
    auto& smmu = system.Host1x().MemoryManager();
    auto& registry = Nx2GpuMemoryRegistry::Get();

    const auto session = container.OpenSession(applet.process);
    const DeviceFD fd = module->Open("/dev/nvhost-as-gpu", session);
    Ioctl alloc_as_ex{};
    alloc_as_ex.group.Assign('A');
    alloc_as_ex.cmd.Assign(9);
    std::array<u8, 40> params{};
    REQUIRE(module->Ioctl1(fd, alloc_as_ex, params, params) == NvResult::Success);

    registry.Register(applet.heap, size / 2);
    const auto mapped = registry.DeviceAddressOf(applet.heap);
    REQUIRE(mapped);
    CHECK(smmu.GetPointer<u8>(*mapped) != nullptr);

    // The applet exits without closing its address space.
    container.CloseSession(session);

    SECTION("with no process in its place") {
        registry.Register(applet.heap + size / 2, size / 2);
    }
    SECTION("with another process in its place") {
        const auto reused = container.OpenSession(next.process);
        CHECK(reused.id == session.id);
        registry.Register(next.heap + size / 2, size / 2);
        CHECK_FALSE(registry.DeviceAddressOf(next.heap + size / 2));
        container.CloseSession(reused);
    }
}
