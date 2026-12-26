// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <fmt/format.h>

#include "common/page_table.h"
#include "common/scope_exit.h"
#include "core/core.h"
#include "core/device_memory.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/kernel.h"
#include "core/memory.h"
#include "tests/core/system_test_context.h"
#include "tests/video_core/null_rasterizer.h"
#include "video_core/control/channel_state.h"
#include "video_core/dma_pusher.h"
#include "video_core/gpu_split.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/video_core.h"

namespace Tegra {

struct BadCommandsTestAccess {
    static bool Step(DmaPusher& pusher) {
        return pusher.Step();
    }
    static const std::vector<std::string>& Report() {
        return DmaPusher::bad_commands_report;
    }
    static bool KeptAnything(const DmaPusher& pusher) {
        return pusher.parse_count != 0 || pusher.acquire_count != 0;
    }
};

} // namespace Tegra

TEST_CASE("Bad commands are reported once with what led to them", "[video_core][dma_pusher]") {
    REQUIRE_FALSE(VideoCommon::GpuSplit::Get().Active());
    ScopedSystemTestContext context;
    Core::System system;
    system.Initialize();
    Core::DeviceMemory physical;
    Tegra::MaxwellDeviceMemoryManager device_memory{physical};
    NullRasterizer rasterizer;
    auto process = std::make_unique<Kernel::KProcess>(system.Kernel());
    auto& table = process->GetPageTable().GetImpl();
    table.Resize(24, 12);
    u8* const backing = physical.GetPointerFromRaw<u8>(0x10000);
    std::memset(backing, 0, 0x4000);
    for (u64 page = 0; page < 4; ++page) {
        table.entries.GetAndFault(0x10 + page)
            .Store(false, Common::PageType::Memory, 1,
                   reinterpret_cast<uintptr_t>(backing) - 0x10000);
    }
    process->GetMemory().SetCurrentPageTable(*process);
    const Core::Asid asid = device_memory.RegisterProcess(&process->GetMemory());
    device_memory.BindInterface(&rasterizer);
    device_memory.Map(0x10000, 0x10000, 0x4000, asid);
    SCOPE_EXIT {
        device_memory.Unmap(0x10000, 0x4000);
        device_memory.UnregisterProcess(asid);
        system.Kernel().UnregisterKernelObject(process.get());
    };
    Tegra::MemoryManager memory{system, device_memory, 32, 1ULL << 31};
    memory.BindRasterizer(&rasterizer);
    memory.Map(0x100000, 0x10000, 0x4000, Tegra::PTEKind::PITCH, false);
    Tegra::Control::ChannelState channel{0};
    Tegra::DmaPusher pusher{system, memory, channel};
    pusher.BindRasterizer(&rasterizer);
    const bool ampere = Tegra::g_nx2_ampere.exchange(true);
    const bool enabled = VideoCore::g_reports_bad_commands.exchange(true);
    SCOPE_EXIT {
        Tegra::g_nx2_ampere.store(ampere);
        VideoCore::g_reports_bad_commands.store(enabled);
    };
    using Access = Tegra::BadCommandsTestAccess;
    Tegra::DmaPusher::ResetBadCommandsReport();
    SCOPE_EXIT {
        Tegra::DmaPusher::ResetBadCommandsReport();
    };

    constexpr GPUVAddr base = 0x100000;
    constexpr GPUVAddr commands = 0x101000;
    constexpr GPUVAddr semaphore = 0x102000;
    const auto write = [&](GPUVAddr address, std::span<const u32> words) {
        std::memcpy(backing + (address - base), words.data(), words.size_bytes());
    };
    const auto header = [](u32 method, u32 count, u32 subchannel = 0) {
        return Tegra::BuildCommandHeader(static_cast<Tegra::BufferMethods>(method), count,
                                         Tegra::SubmissionMode::Increasing)
                   .argument |
               subchannel << 13;
    };
    // As nvhost_gpu::SubmitGPFIFOImpl: the entry with a copy of its words.
    const auto submit = [&](GPUVAddr address, u32 size) {
        Tegra::CommandList list{1};
        list.command_lists[0].addr.Assign(address);
        list.command_lists[0].size.Assign(size);
        list.snapshot_suspensions = pusher.suspensions.load();
        list.submitted_at = list.copied_at = std::chrono::steady_clock::now();
        list.submitted_offsets.push_back(0);
        list.submitted_words.resize(size);
        memory.ReadBlockUnsafe(address, list.submitted_words.data(), size * sizeof(u32));
        pusher.Push(std::move(list));
    };
    const auto run = [&] {
        while (Access::Step(pusher)) {
        }
    };
    const auto reports = [](std::string_view text) {
        return std::ranges::any_of(Access::Report(), [&](const std::string& line) {
            return line.find(text) != std::string::npos;
        });
    };
    const u32 nop = header(0x2, 1);
    const u32 unbound = header(0x1d8, 1, 5);

    // Waits for the semaphore to reach 1, then does nothing.
    const std::array wait{header(0x4, 4), 0U, static_cast<u32>(semaphore), 1U, 4U, nop, 0U};
    write(commands, wait);

    SECTION("not for commands that make sense") {
        submit(commands, static_cast<u32>(wait.size()));
        run();
        REQUIRE(pusher.HasPendingAcquire());
        write(semaphore, std::array{1U});
        run();
        REQUIRE_FALSE(pusher.HasPendingAcquire());
        CHECK(Access::Report().empty());
    }
    SECTION("when a list changes while its channel waits inside it") {
        submit(commands, static_cast<u32>(wait.size()));
        run();
        REQUIRE(pusher.HasPendingAcquire());
        write(commands + 5 * sizeof(u32), std::array{unbound, 0x1234U});
        write(semaphore, std::array{1U});
        run();
        CHECK(reports("unbound subchannel, method 0x1d8 subchannel 5"));
        CHECK(reports("at word 0x6 of list 0x101000+0x7"));
        CHECK(reports("read, parsed from word 0x5)"));
        CHECK(reports("copied before the channel's last wait"));
        CHECK(reports("Words that ran against memory now: none differ"));
        CHECK(reports("Copy against memory now: 2 differ, first word 0x5"));
        CHECK(reports("Semaphore 0x102000 for 0x1 (now 0x1)"));
        CHECK(reports("waited until"));
        CHECK(reports("Before it: list 0x101000+0x7 (snapshot, from word 0x0"));

        const auto first = Access::Report();
        submit(commands + 5 * sizeof(u32), 2);
        run();
        CHECK(Access::Report() == first);
        Tegra::DmaPusher::ResetBadCommandsReport();
        submit(commands + 5 * sizeof(u32), 2);
        run();
        CHECK(reports("of list 0x101014+0x2 (snapshot"));
    }
    SECTION("not in a stable build, which keeps nothing for it either") {
        const bool stable = GENERATE(true, false);
        VideoCore::g_reports_bad_commands.store(!stable);
        submit(commands, static_cast<u32>(wait.size()));
        run();
        write(commands + 5 * sizeof(u32), std::array{unbound, 0x1234U});
        write(semaphore, std::array{1U});
        run();
        REQUIRE_FALSE(pusher.HasPendingAcquire());
        CHECK(Access::Report().empty() == stable);
        CHECK(Access::KeptAnything(pusher) != stable);

        Tegra::CommandList list{1};
        list.command_lists[0].addr.Assign(commands);
        list.command_lists[0].size.Assign(2);
        list.submitted_offsets = {0};
        list.submitted_words.resize(2);
        list.deferred_entries = {0};
        pusher.RefreshDeferredEntries(list);
        pusher.RefreshSnapshot(list, 0);
        const std::chrono::steady_clock::time_point never{};
        CHECK((list.copied_at == never) == stable);
        CHECK((list.mapped_copied_at == never) == stable);
        CHECK(list.mapped_entries.empty() == stable);
        CHECK(list.deferred_entries.empty());
    }
    SECTION("when an old copy runs") {
        write(commands, std::array{unbound, 0x1234U});
        submit(commands, 2);
        write(commands, std::array{nop, 0U});
        run();
        CHECK(reports("Words that ran against memory now: 2 differ, first word 0x0"));
        CHECK(reports("copy against what ran: none differ"));
    }
    SECTION("with the time each entry was copied") {
        // The second entry waited for a GPU map: Push copies only that one.
        write(commands, std::array{unbound, 0x1234U});
        const bool first_is_bad = GENERATE(true, false);
        Tegra::CommandList list{2};
        list.command_lists[0].addr.Assign(first_is_bad ? commands : commands + 0x100);
        list.command_lists[0].size.Assign(2);
        list.command_lists[1].addr.Assign(commands);
        list.command_lists[1].size.Assign(2);
        list.submitted_at = list.copied_at = std::chrono::steady_clock::now();
        list.submitted_offsets = {0, 2};
        list.submitted_words = {{.argument = first_is_bad ? unbound : nop}, {}, {}, {}};
        list.deferred_entries = {1};
        pusher.Push(std::move(list));
        run();
        CHECK(reports(first_is_bad ? "List 1 of 2" : "List 2 of 2"));
        CHECK(reports("after its GPU map") != first_is_bad);
    }
    SECTION("with the headers that led there") {
        const std::array words{nop, 0U, nop, 0U, unbound, 0x1234U};
        write(commands, words);
        submit(commands, static_cast<u32>(words.size()));
        run();
        CHECK(reports(fmt::format("(word:value) 0x0:{:08x} 0x2:{:08x} 0x4:{:08x}", nop, nop,
                                  unbound)));
    }
}
