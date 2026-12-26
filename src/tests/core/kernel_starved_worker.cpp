// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/common_funcs.h"
#include "common/fs/path_util.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/cpu_manager.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/graphics_context.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/service/am/applet_manager.h"
#include "core/memory.h"
#include "tests/core/system_test_context.h"
#include "video_core/gpu.h"

namespace {

using namespace std::chrono_literals;

class HeadlessWindow final : public Core::Frontend::EmuWindow {
public:
    HeadlessWindow() {
        UpdateCurrentFramebufferLayout(1280, 720);
    }
    std::unique_ptr<Core::Frontend::GraphicsContext> CreateSharedContext() const override {
        return std::make_unique<Core::Frontend::GraphicsContext>();
    }
    bool IsShown() const override {
        return true;
    }
};

constexpr u32 DataOffset = 0x2000;
constexpr u32 DoneOffset = 8;
constexpr u32 WaitsOffset = 12; // the waits left

// Sword/Shield's forced save (#3207), without the game: Main starts a worker on its own core at
// its own priority, holds the lock the worker takes first, releases it, then polls for the
// worker's result without entering the kernel. The worker sleeps between steps, as a save does.
constexpr std::array<u32, 32> SaveProgram{
    0x2A0103F4, //         mov w20, w1            Main's handle
    0x1000FFF3, //         adr x19, data
    0x32020282, //         orr w2, w20, #0x40000000
    0xB9000262, //         str w2, [x19]          the lock: held by Main, with a waiter
    0x100001C1, //         adr x1, worker
    0xAA1403E2, //         mov x2, x20
    0x91400663, //         add x3, x19, #0x1000   the worker's stack
    0x52800584, //         mov w4, #44            priority
    0x52800005, //         mov w5, #0             core
    0xD4000101, //         svc CreateThread
    0xB9000661, //         str w1, [x19, #4]
    0x2A0103E0, //         mov w0, w1
    0xD4000121, //         svc StartThread
    0xAA1303E0, //         mov x0, x19
    0xD4000361, //         svc ArbitrateUnlock
    0xB9400A60, // poll:   ldr w0, [x19, #8]
    0x34FFFFE0, //         cbz w0, poll
    0x14000000, //         b .
    0x1000FDD3, // worker: adr x19, data
    0xB9400662, //         ldr w2, [x19, #4]
    0xAA1303E1, //         mov x1, x19
    0xD4000341, //         svc ArbitrateLock
    0xB9400E74, //         ldr w20, [x19, #12]
    0x52884800, // step:   mov w0, #1000000
    0x72A001E0, //
    0xD4000161, //         svc SleepThread
    0x71000694, //         subs w20, w20, #1
    0xB9000E74, //         str w20, [x19, #12]
    0x54FFFF61, //         b.ne step
    0x52800020, //         mov w0, #1
    0xB9000A60, //         str w0, [x19, #8]
    0x17FFFFF8, //         b step             sleeps until the game stops
};

void Put32(std::vector<u8>& out, std::size_t offset, u32 value) {
    std::memcpy(out.data() + offset, &value, sizeof(value));
}

std::vector<u8> MakeMain(const std::array<u8, 8>& build_id, u32 waits) {
    constexpr u32 SegmentSize[]{0x1000, 0x1000, 0x2000};
    std::vector<u8> nso(0x100 + 0x4000);
    Put32(nso, 0, Common::MakeMagic('N', 'S', 'O', '0'));
    for (u32 i = 0; i < 3; ++i) {
        Put32(nso, 0x10 + i * 0x10, 0x100 + i * 0x1000);
        Put32(nso, 0x14 + i * 0x10, i * 0x1000);
        Put32(nso, 0x18 + i * 0x10, SegmentSize[i]);
        Put32(nso, 0x60 + i * 4, SegmentSize[i]);
    }
    std::ranges::copy(build_id, nso.begin() + 0x40);
    std::memcpy(nso.data() + 0x100, SaveProgram.data(), sizeof(SaveProgram));
    Put32(nso, 0x100 + DataOffset + WaitsOffset, waits);
    return nso;
}

std::vector<u8> MakeNpdm(u64 program_id) {
    std::vector<u8> npdm(0x470);
    std::memcpy(npdm.data(), "META", 4);
    npdm[0x0C] = 0x7;            // 64-bit, 39-bit address space
    npdm[0x0E] = 44;             // main thread priority
    Put32(npdm, 0x1C, 0x100000); // main thread stack size
    Put32(npdm, 0x70, 0x400);    // aci_offset
    Put32(npdm, 0x74, 0x40);
    Put32(npdm, 0x78, 0x100);    // acid_offset
    Put32(npdm, 0x7C, 0x240);
    std::memcpy(npdm.data() + 0x300, "ACID", 4);
    Put32(npdm, 0x320, 0x240); // file access control
    Put32(npdm, 0x324, 0x2C);
    std::memcpy(npdm.data() + 0x400, "ACI0", 4);
    std::memcpy(npdm.data() + 0x410, &program_id, sizeof(program_id));
    Put32(npdm, 0x420, 0x40); // file access header
    Put32(npdm, 0x424, 0x1C);
    Put32(npdm, 0x430, 0x60); // kernel capabilities
    Put32(npdm, 0x434, 4);
    Put32(npdm, 0x460, 0x30043F7); // cores 0 to 3, priorities 16 to 63
    return npdm;
}

template <typename Condition>
bool WaitUntil(std::chrono::milliseconds limit, Condition condition) {
    const auto deadline = std::chrono::steady_clock::now() + limit;
    while (!condition()) {
        if (std::chrono::steady_clock::now() >= deadline) {
            return false;
        }
        std::this_thread::sleep_for(5ms);
    }
    return true;
}

// Boots the program as the given title and build. Returns whether the worker finished in time or,
// given a pause, whether it went on after one that long.
bool WorkerFinishes(u64 program_id, const std::array<u8, 8>& build_id, bool multicore, u32 waits,
                    std::chrono::milliseconds limit, std::chrono::milliseconds pause = 0ms) {
    REQUIRE_FALSE(Settings::IsGdbStubEnabled()); // the program would wait for a debugger
    ScopedSystemTestContext environment;
    const auto exefs = environment.Directory() / "exefs";
    std::filesystem::create_directory(exefs);
    const auto write = [&exefs](const char* name, const std::vector<u8>& bytes) {
        std::ofstream{exefs / name, std::ios::binary}.write(
            reinterpret_cast<const char*>(bytes.data()),
            static_cast<std::streamsize>(bytes.size()));
    };
    write("main", MakeMain(build_id, waits));
    write("main.npdm", MakeNpdm(program_id));
    Settings::values.use_multi_core.SetValue(multicore);
    Settings::values.renderer_backend.SetValue(Settings::RendererBackend::Null);
    Settings::values.sink_id.SetValue(Settings::AudioEngine::Null);

    Core::System system;
    REQUIRE(system.Initialize());
    HeadlessWindow window;
    Service::AM::FrontendAppletParameters params{
        .applet_id = Service::AM::AppletId::Application,
        .applet_type = Service::AM::AppletType::Application,
    };
    REQUIRE(system.Load(window, Common::FS::PathToUTF8String(exefs / "main"), params) ==
            Core::SystemResultStatus::Success);
    auto* const process = system.Kernel().ApplicationProcess();
    REQUIRE(process != nullptr);
    SCOPE_EXIT {
        system.ShutdownMainProcess();
    };
    REQUIRE(process->GetProgramId() == program_id);
    REQUIRE(std::ranges::equal(build_id,
                               std::span{system.GetApplicationProcessBuildID()}.first(8)));
    system.GPU().Start();
    system.GetCpuManager().OnGpuReady();
    system.Run();

    const auto data = GetInteger(process->GetEntryPoint()) + DataOffset;
    const auto read = [&](u32 offset) { return process->GetMemory().Read32(data + offset); };
    if (pause != 0ms) {
        REQUIRE(WaitUntil(limit, [&] { return read(WaitsOffset) < waits; }));
        system.Pause();
        const u32 left = read(WaitsOffset);
        std::this_thread::sleep_for(pause);
        system.Run();
        return WaitUntil(limit, [&] { return left - read(WaitsOffset) >= 10; });
    }
    return WaitUntil(limit, [&] { return read(DoneOffset) != 0; });
}

constexpr u64 Sword = 0x0100ABF008968000;
constexpr u64 Shield = 0x01008DB008C2C000;
constexpr std::array<u8, 8> Sword132{0xA3, 0xB7, 0x5B, 0xCD, 0x33, 0x11, 0x38, 0x5A};
constexpr std::array<u8, 8> Shield132{0xA1, 0x68, 0x02, 0x62, 0x5E, 0x78, 0x26, 0xBF};

} // namespace

TEST_CASE("Sword/Shield 1.3.2's save worker finishes behind a polling Main", "[core][kernel]") {
    CHECK(WorkerFinishes(Sword, Sword132, true, 20, 60s));
    CHECK(WorkerFinishes(Shield, Shield132, true, 20, 60s));
}

TEST_CASE("Pausing Sword/Shield during a save does not strand its worker", "[core][kernel]") {
    CHECK(WorkerFinishes(Sword, Sword132, true, 1'000'000, 60s, 6s));
}

// Horizon never runs the worker either, so other programs keep its scheduling.
TEST_CASE("Other builds' workers still wait for a polling Main", "[core][kernel]") {
    CHECK_FALSE(WorkerFinishes(Sword, Shield132, true, 20, 1s));
}
