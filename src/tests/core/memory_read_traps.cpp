// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>
#include "common/page_table.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/device_memory.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/kernel.h"
#include "core/memory.h"
#ifdef LICHII_ENABLE_VTX_HLE
#include "core/memory/page_tracker.h"
#endif
#include "tests/core/system_test_context.h"

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace {

void SetupProcessMemory(Core::System& system, Kernel::KProcess& process, u64 vaddr, u64 size,
                        u64 dram_offset, bool enable_fastmem = false) {
    auto& table = process.GetPageTable().GetImpl();
    table.Resize(20, 12);
    auto& memory = process.GetMemory();
    memory.SetCurrentPageTable(process);
    if (enable_fastmem) {
        table.fastmem_arena = system.DeviceMemory().buffer.VirtualBasePointer();
    }
    memory.MapMemoryRegion(table, vaddr, size, Core::DramMemoryMap::Base + dram_offset,
                           Common::MemoryPermission::ReadWrite, false);
}

/// Whether the host protection of the page at `address` allows reads.
bool IsHostReadable(const u8* address) {
#ifdef _WIN32
    MEMORY_BASIC_INFORMATION info{};
    REQUIRE(VirtualQuery(address, &info, sizeof(info)) == sizeof(info));
    return (info.Protect & 0xFF) != PAGE_NOACCESS;
#else
    int fds[2];
    REQUIRE(pipe(fds) == 0);
    const bool readable = write(fds[1], address, 1) == 1;
    close(fds[0]);
    close(fds[1]);
    return readable;
#endif
}

} // namespace

#ifdef LICHII_ENABLE_VTX_HLE
TEST_CASE("PageTracker: fastmem access traps survive a rasterizer cache cycle",
          "[core][page_tracker]") {
    ScopedSystemTestContext context;
    Core::System system;
    system.Initialize();
    Kernel::KProcess process{system.Kernel()};
    SCOPE_EXIT { system.Kernel().UnregisterKernelObject(&process); };
    constexpr u64 base = 0x4000;
    constexpr u64 page_size = Core::Memory::LICHII_PAGESIZE;
    SetupProcessMemory(system, process, base, page_size, 0x30000, true);
    auto& memory = process.GetMemory();
    auto& table = process.GetPageTable().GetImpl();
    REQUIRE(table.fastmem_arena != nullptr);
    const auto* const fastmem = table.fastmem_arena + base;
    memory.EnablePageTracker();
    memory.Write32(base, 123);
    u32 value{};
    REQUIRE(memory.TryReadNormalPage(base, &value, sizeof(value)));
    REQUIRE(value == 123);
    REQUIRE_FALSE(memory.TryReadNormalPage(base + page_size - 1, &value, sizeof(value)));

    auto& tracker = memory.PageTracker();
    const u64 id = tracker.Register(base, page_size);
    REQUIRE(id != 0);
    REQUIRE_FALSE(memory.TryReadNormalPage(base, &value, sizeof(value)));
    REQUIRE(IsHostReadable(fastmem));
    tracker.ArmAccessTrap(id, base, page_size);
    REQUIRE_FALSE(IsHostReadable(fastmem));
    memory.RasterizerMarkRegionCached(base, page_size, true);
    memory.RasterizerMarkRegionCached(base, page_size, false);
    REQUIRE_FALSE(IsHostReadable(fastmem));
    REQUIRE(memory.Read32(base) == 123);
    REQUIRE(IsHostReadable(fastmem));
    REQUIRE_FALSE(memory.WriteExclusive32(base, 100, 321));
    REQUIRE_FALSE(tracker.AnyDirty(id, base, page_size));
    memory.Write32(base, 456);
    REQUIRE(tracker.AnyDirty(id, base, page_size));
    REQUIRE(memory.TryReadNormalPage(base, &value, sizeof(value)));
    REQUIRE(value == 456);
    const auto require_unmapped = [&] {
        REQUIRE_FALSE(memory.IsValidVirtualAddress(base));
#ifdef _WIN32
        // Unmapping returns a reserved placeholder, not a committed PAGE_NOACCESS view.
        MEMORY_BASIC_INFORMATION info{};
        REQUIRE(VirtualQuery(fastmem, &info, sizeof(info)) == sizeof(info));
        REQUIRE(info.State == MEM_RESERVE);
#else
        REQUIRE_FALSE(IsHostReadable(fastmem));
#endif
    };
    memory.UnmapRegion(table, base, page_size, false);
    require_unmapped();
    tracker.Arm(id, base, page_size);
    require_unmapped();
    tracker.Unregister(id);
    require_unmapped();
}
#endif

TEST_CASE("Memory keeps the protection of pages that are cached over and over", "[core]") {
    if (Common::HostPageSize != Core::Memory::LICHII_PAGESIZE) {
        SKIP("Needs host pages of the guest's page size");
    }
    ScopedSystemTestContext context;
    const bool prev_reactive = Settings::values.use_reactive_flushing.GetValue();
    SCOPE_EXIT { Settings::values.use_reactive_flushing.SetValue(prev_reactive); };
    Settings::values.use_reactive_flushing.SetValue(true);

    Core::System system;
    system.Initialize();
    Kernel::KProcess process{system.Kernel()};
    SCOPE_EXIT { system.Kernel().UnregisterKernelObject(&process); };

    constexpr u64 base = 0x4000;
    constexpr u64 page_size = Core::Memory::LICHII_PAGESIZE;
    SetupProcessMemory(system, process, base, page_size * 3, 0x30000, true);
    auto& memory = process.GetMemory();
    auto& table = process.GetPageTable().GetImpl();
    REQUIRE(table.fastmem_arena != nullptr);
    const auto readable = [&](u64 page) {
        return IsHostReadable(table.fastmem_arena + base + page * page_size);
    };

    // Uncaching a page now and then gives its protection back.
    memory.RasterizerMarkRegionCached(base, page_size * 3, true);
    REQUIRE_FALSE(readable(1));
    memory.RasterizerMarkRegionCached(base, page_size * 3, false);
    REQUIRE(readable(1));

    // The middle page alternates until it stays protected. Its neighbours still change.
    for (int i = 0; i < 32; ++i) {
        memory.RasterizerMarkRegionCached(base + page_size, page_size, true);
        memory.RasterizerMarkRegionCached(base + page_size, page_size, false);
    }
    REQUIRE_FALSE(readable(1));
    memory.RasterizerMarkRegionCached(base, page_size * 3, true);
    REQUIRE_FALSE(readable(0));
    REQUIRE_FALSE(readable(1));
    REQUIRE_FALSE(readable(2));
    memory.RasterizerMarkRegionCached(base, page_size * 3, false);
    REQUIRE(readable(0));
    REQUIRE_FALSE(readable(1));
    REQUIRE(readable(2));

    // Guest accesses to it take the normal path of an uncached page.
    memory.Write32(base + page_size, 0x12345678);
    REQUIRE(memory.Read32(base + page_size) == 0x12345678);
    REQUIRE(table.entries[(base + page_size) >> 12].Type() == Common::PageType::Memory);

    // Changing the guest protection or the mapping replaces the host protection.
    memory.ProtectRegion(table, base, page_size * 3, Common::MemoryPermission::ReadWrite);
    REQUIRE(readable(1));
    for (int i = 0; i < 32; ++i) {
        memory.RasterizerMarkRegionCached(base + page_size, page_size, true);
        memory.RasterizerMarkRegionCached(base + page_size, page_size, false);
    }
    REQUIRE_FALSE(readable(1));
    memory.UnmapRegion(table, base, page_size * 3, false);
    memory.MapMemoryRegion(table, base, page_size * 3, Core::DramMemoryMap::Base + 0x30000,
                           Common::MemoryPermission::ReadWrite, false);
    REQUIRE(readable(1));
    memory.RasterizerMarkRegionCached(base + page_size, page_size, true);
    REQUIRE_FALSE(readable(1));

    // So does removing a watchpoint, unless the page is cached.
    memory.MarkRegionDebug(base + page_size, page_size, true);
    memory.MarkRegionDebug(base + page_size, page_size, false);
    REQUIRE_FALSE(readable(1));
    memory.RasterizerMarkRegionCached(base + page_size, page_size, false);
    memory.MarkRegionDebug(base + page_size, page_size, true);
    REQUIRE_FALSE(readable(1));
    memory.MarkRegionDebug(base + page_size, page_size, false);
    REQUIRE(readable(1));
}

TEST_CASE("Memory protects a cached page again after it was uncached twice", "[core]") {
    ScopedSystemTestContext context;
    const bool prev_reactive = Settings::values.use_reactive_flushing.GetValue();
    SCOPE_EXIT { Settings::values.use_reactive_flushing.SetValue(prev_reactive); };
    Settings::values.use_reactive_flushing.SetValue(true);

    Core::System system;
    system.Initialize();
    Kernel::KProcess process{system.Kernel()};
    SCOPE_EXIT { system.Kernel().UnregisterKernelObject(&process); };

    constexpr u64 base = 0x4000;
    constexpr u64 page_size = Core::Memory::LICHII_PAGESIZE;
    SetupProcessMemory(system, process, base, page_size, 0x40000, true);
    auto& memory = process.GetMemory();
    const u8* const page = process.GetPageTable().GetImpl().fastmem_arena + base;

    memory.RasterizerMarkRegionCached(base, page_size, true);
    memory.RasterizerMarkRegionCached(base, page_size, false);
    // Two GPU mappings of one guest page can both stop caching it.
    for (int i = 0; i < 32; ++i) {
        memory.RasterizerMarkRegionCached(base, page_size, true);
        REQUIRE_FALSE(IsHostReadable(page));
        memory.RasterizerMarkRegionCached(base, page_size, false);
        memory.RasterizerMarkRegionCached(base, page_size, false);
    }
}

TEST_CASE("Memory preserves armed software read traps across uncache and recache", "[core]") {
    ScopedSystemTestContext context;
    const bool prev_reactive = Settings::values.use_reactive_flushing.GetValue();
    const bool prev_force = Settings::values.force_reactive_flushing;
    const auto prev_backend = Settings::values.cpu_backend.GetValue();
    SCOPE_EXIT {
        Settings::values.use_reactive_flushing.SetValue(prev_reactive);
        Settings::values.force_reactive_flushing = prev_force;
        Settings::values.cpu_backend.SetValue(prev_backend);
    };
    Settings::values.use_reactive_flushing.SetValue(true);
    Settings::values.force_reactive_flushing = false;
    Settings::values.cpu_backend.SetValue(Settings::CpuBackend::Dynarmic);

    Core::System system;
    system.Initialize();
    Kernel::KProcess process{system.Kernel()};
    SCOPE_EXIT { system.Kernel().UnregisterKernelObject(&process); };

    constexpr u64 base = 0x4000;
    constexpr u64 page_size = Core::Memory::LICHII_PAGESIZE;
    SetupProcessMemory(system, process, base, page_size * 2, 0x10000);
    auto& memory = process.GetMemory();
    auto& table = process.GetPageTable().GetImpl();

    memory.RasterizerMarkRegionCached(base, page_size * 2, true);
    memory.RasterizerArmReadTraps(base + page_size, page_size);
    REQUIRE_FALSE(memory.IsReadTrapArmed(base, page_size));
    REQUIRE(memory.IsReadTrapArmed(base + page_size, page_size));

    // Temporarily uncaching (e.g. when a CPU write untracks the page) must not discard armed read
    // traps for GPU-modified data that has not been downloaded yet.
    memory.RasterizerMarkRegionCached(base, page_size * 2, false);
    memory.RasterizerMarkRegionCached(base, page_size * 2, true);
    REQUIRE_FALSE(memory.IsReadTrapArmed(base, page_size));
    REQUIRE(memory.IsReadTrapArmed(base + page_size, page_size));

    // Unmapping the guest VMA itself still forgets armed read traps.
    memory.UnmapRegion(table, base, page_size * 2, false);
    REQUIRE_FALSE(memory.IsReadTrapArmed(base + page_size, page_size));
}

TEST_CASE("Memory preserves armed hardware read traps and page protection across uncache/recache",
          "[core]") {
    ScopedSystemTestContext context;
    const bool prev_reactive = Settings::values.use_reactive_flushing.GetValue();
    const bool prev_force = Settings::values.force_reactive_flushing;
    const auto prev_backend = Settings::values.cpu_backend.GetValue();
    const bool prev_fastmem = Settings::values.cpuopt_fastmem.GetValue();
    SCOPE_EXIT {
        Settings::values.use_reactive_flushing.SetValue(prev_reactive);
        Settings::values.force_reactive_flushing = prev_force;
        Settings::values.cpu_backend.SetValue(prev_backend);
        Settings::values.cpuopt_fastmem.SetValue(prev_fastmem);
    };
    Settings::values.use_reactive_flushing.SetValue(false);
    Settings::values.force_reactive_flushing = false;
    Settings::values.cpu_backend.SetValue(Settings::CpuBackend::Dynarmic);
    Settings::values.cpuopt_fastmem.SetValue(true);

    Core::System system;
    system.Initialize();
    Kernel::KProcess process{system.Kernel()};
    SCOPE_EXIT { system.Kernel().UnregisterKernelObject(&process); };

    constexpr u64 base = 0x4000;
    constexpr u64 page_size = Core::Memory::LICHII_PAGESIZE;
    SetupProcessMemory(system, process, base, page_size * 2, 0x20000, true);
    auto& memory = process.GetMemory();
    auto& table = process.GetPageTable().GetImpl();
    REQUIRE(table.fastmem_arena != nullptr);

    memory.RasterizerMarkRegionCached(base, page_size * 2, true);
    memory.RasterizerArmReadTraps(base + page_size, page_size);
    REQUIRE_FALSE(memory.IsReadTrapArmed(base, page_size));
    REQUIRE(memory.IsReadTrapArmed(base + page_size, page_size));
    REQUIRE_FALSE(memory.CanBridgeCachedProtection());

    memory.RasterizerMarkRegionCached(base, page_size * 2, false);
    memory.RasterizerMarkRegionCached(base, page_size * 2, true);
    REQUIRE_FALSE(memory.IsReadTrapArmed(base, page_size));
    REQUIRE(memory.IsReadTrapArmed(base + page_size, page_size));

#ifdef _WIN32
    MEMORY_BASIC_INFORMATION mbi0{};
    MEMORY_BASIC_INFORMATION mbi1{};
    REQUIRE(VirtualQuery(table.fastmem_arena + base, &mbi0, sizeof(mbi0)) == sizeof(mbi0));
    REQUIRE(VirtualQuery(table.fastmem_arena + base + page_size, &mbi1, sizeof(mbi1)) ==
            sizeof(mbi1));
    REQUIRE((mbi0.Protect & 0xFF) == PAGE_READONLY);
    REQUIRE((mbi1.Protect & 0xFF) == PAGE_NOACCESS);
#endif

    memory.UnmapRegion(table, base, page_size * 2, false);
    REQUIRE_FALSE(memory.IsReadTrapArmed(base + page_size, page_size));
    REQUIRE(memory.CanBridgeCachedProtection());
}

#ifdef LICHII_ENABLE_VTX_HLE
TEST_CASE("PageTracker: reads past the traps and remaps reach their callbacks",
          "[core][page_tracker]") {
    ScopedSystemTestContext context;
    Core::System system;
    system.Initialize();
    Kernel::KProcess process{system.Kernel()};
    SCOPE_EXIT { system.Kernel().UnregisterKernelObject(&process); };
    constexpr u64 base = 0x4000;
    constexpr u64 page_size = Core::Memory::LICHII_PAGESIZE;
    SetupProcessMemory(system, process, base, page_size * 2, 0x30000, true);
    auto& memory = process.GetMemory();
    auto& table = process.GetPageTable().GetImpl();
    memory.EnablePageTracker();
    auto& tracker = memory.PageTracker();
    const u64 id = tracker.Register(base, page_size * 2);
    u32 accesses{};
    u32 remaps{};
    tracker.SetAccessCallback(id, [&](u64, u64) {
        ++accesses;
        const u32 owed = 77;
        memory.WriteBlockUntracked(base, &owed, sizeof(owed));
    });
    tracker.SetRemapCallback(id, [&](u64, u64) { ++remaps; });

    u32 value{};
    tracker.ArmAccessTrap(id, base, page_size);
    memory.ReadBlockUntracked(base, &value, sizeof(value));
    REQUIRE(accesses == 0);
    memory.ReadBlockUnsafe(base, &value, sizeof(value));
    REQUIRE(accesses == 1);
    REQUIRE(value == 77);
    REQUIRE_FALSE(tracker.AnyDirty(id, base, page_size));
    tracker.ArmAccessTrap(id, base, page_size);
    REQUIRE(memory.GetPointer(base) != nullptr);
    REQUIRE(accesses == 2);
    tracker.ArmAccessTrap(id, base, page_size);
    REQUIRE(memory.GetSpan(base, page_size) != nullptr);
    REQUIRE(accesses == 3);

    // Once before the change and once after it.
    REQUIRE(remaps == 0);
    memory.ProtectRegion(table, base + page_size, page_size, Common::MemoryPermission::Read);
    REQUIRE(remaps == 2);
    memory.UnmapRegion(table, base + page_size, page_size, false);
    REQUIRE(remaps == 4);
    memory.MapMemoryRegion(table, base + page_size, page_size,
                           Core::DramMemoryMap::Base + 0x40000,
                           Common::MemoryPermission::ReadWrite, false);
    REQUIRE(remaps == 6);
    tracker.Unregister(id);
    memory.UnmapRegion(table, base, page_size * 2, false);
    REQUIRE(remaps == 6);
}
#endif
