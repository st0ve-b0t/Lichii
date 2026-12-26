// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>

#include "common/code_module.h"
#include "common/nx2_activity.h"
#include "common/nx2_sampler.h"
#include "common/scope_exit.h"
#include "common/thread.h"
#include "core/core.h"
#include "core/debugger/nx2_bug_bundle.h"
#include "core/debugger/nx2_report_parts.h"
#include "core/debugger/nx2_session_use.h"
#include "core/debugger/nx2_stall_watch.h"
#include "core/debugger/nx2_timed_part.h"
#include "core/file_sys/patch_manager.h"
#include "core/file_sys/vfs/vfs_real.h"
#include "core/file_sys/vfs/vfs_vector.h"
#include "core/hle/kernel/k_event.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_scoped_resource_reservation.h"
#include "core/hle/kernel/k_session.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/service/kernel_helpers.h"
#include "core/memory.h"
#include "tests/audio_core/sysmix_test_context.h"
#include "tests/common/temp_dir.h"
#include "tests/core/system_test_context.h"
#include "video_core/nx2_refused_shaders.h"

using namespace std::chrono_literals;
using Core::Nx2Debug::FrameHistory;
using Core::Nx2Debug::ReportState;
using Core::Nx2Debug::TimedPart;
namespace Activity = Common::Nx2Activity;

namespace {

constexpr s64 Second = 1'000'000'000;

/// A thread stuck in a lock until it is let go.
class StuckThread {
public:
    explicit StuckThread(const char* name)
        : thread{[this, name] {
              Common::SetCurrentThreadName(name);
              const Activity::WorkScope work{Activity::Work::GpuWait, 4242};
              started = true;
              std::scoped_lock lock{gate};
          }} {
        while (!started) {
            std::this_thread::yield();
        }
        std::this_thread::sleep_for(50ms);
    }
    ~StuckThread() {
        held.unlock();
        thread.join();
    }

private:
    std::mutex gate;
    std::unique_lock<std::mutex> held{gate};
    std::atomic<bool> started{};
    std::thread thread;
};

void WriteFile(const std::filesystem::path& path, size_t bytes) {
    std::filesystem::create_directories(path.parent_path());
    std::ofstream{path, std::ios::binary} << std::string(bytes, 'x');
}

FileSys::Patch Mod(std::string name, bool enabled, std::string location) {
    return {.enabled = enabled,
            .name = std::move(name),
            .version = "LayeredFS",
            .type = FileSys::PatchType::Mod,
            .program_id = 1,
            .title_id = 1,
            .source = FileSys::PatchSource::Unknown,
            .location = std::move(location)};
}

/// A guest thread, in a process of its own, that runs one function.
class ReportedThread {
public:
    ReportedThread(Kernel::KernelCore& kernel_, std::function<void()> func)
        : kernel{kernel_}, host{kernel.RunOnHostCoreProcess("report-test", [this, func] {
              thread = Kernel::GetCurrentThreadPointer(kernel);
              id = thread->GetThreadId();
              Kernel::KProcess* const process = thread->GetOwnerProcess();
              // An address space with nothing in it: the report looks for names and stacks there.
              process->GetPageTable().GetImpl().Resize(20, 12);
              process->GetMemory().SetCurrentPageTable(*process);
              kernel.AppendNewProcess(process);
              ready = true;
              func();
              kernel.RemoveProcess(process);
          })} {
        while (!ready) {
            std::this_thread::yield();
        }
    }

    void AwaitWait() const {
        while (thread->GetState() != Kernel::ThreadState::Waiting) {
            std::this_thread::yield();
        }
    }

    /// Only while it waits: the thread goes with its function.
    Kernel::KThread* Thread() const {
        return thread;
    }

    u64 Id() const {
        return id;
    }

    /// The thread's own lines of a report, without its call stack.
    std::string Lines(const std::string& report) const {
        const size_t begin = report.find(fmt::format("\nt{} ", id));
        REQUIRE(begin != std::string::npos);
        const size_t wait = report.find("\n    waits for ", begin + 1);
        size_t end = report.find('\n', begin + 1);
        if (end == wait) {
            end = report.find('\n', wait + 1);
        }
        return report.substr(begin + 1, end - begin);
    }

private:
    Kernel::KernelCore& kernel;
    Kernel::KThread* thread{};
    u64 id{};
    std::atomic<bool> ready{};
    std::jthread host;
};

} // Anonymous namespace

TEST_CASE("A stuck part of a report is left behind when its time is up", "[core][nx2_report]") {
    const auto gate = std::make_shared<std::mutex>();
    std::unique_lock held{*gate};
    const std::atomic<bool> stop{false};
    const auto begin = std::chrono::steady_clock::now();
    TimedPart<std::string> stuck{200ms, [gate](const TimedPart<std::string>::Early& early) {
                                     early("early");
                                     std::scoped_lock lock{*gate};
                                     return std::string{"whole"};
                                 }};
    TimedPart<std::string> quick{10s, [](const auto&) { return std::string{"quick"}; }};
    TimedPart<std::string> failing{
        10s, [](const auto&) -> std::string { throw std::runtime_error{"broken"}; }};

    const auto outcome = stuck.Take(stop);
    REQUIRE(std::chrono::steady_clock::now() - begin < 5s);
    REQUIRE(outcome.value == "early");
    REQUIRE_FALSE(outcome.error.empty());
    REQUIRE(quick.Take(stop).value == "quick");
    REQUIRE(quick.Take(stop).error.empty());
    REQUIRE_FALSE(failing.Take(stop).value);
    REQUIRE(failing.Take(stop).error == "broken");

    REQUIRE_FALSE(stuck.State()->WaitEnded(std::chrono::steady_clock::now()));
    held.unlock();
    REQUIRE(stuck.State()->WaitEnded(std::chrono::steady_clock::now() + 10s));
    REQUIRE(stuck.Take(stop).value == "whole");
}

TEST_CASE("The end of the game stops the wait for a part", "[core][nx2_report]") {
    const auto gate = std::make_shared<std::mutex>();
    const std::scoped_lock held{*gate};
    std::atomic<bool> stop{false};
    TimedPart<int> stuck{1h, [gate](const auto&) {
                             std::scoped_lock lock{*gate};
                             return 1;
                         }};
    std::jthread stopper{[&stop] {
        std::this_thread::sleep_for(100ms);
        stop = true;
    }};
    REQUIRE_FALSE(stuck.Take(stop).value);
}

TEST_CASE("A report tells a stuck game from a loading one", "[core][nx2_report]") {
    const s64 now = 1000 * Second;
    REQUIRE(ReportState({false, false, now, 0, 0, 0}) == "menu");
    REQUIRE(ReportState({true, true, now, now - 90 * Second, 0, 0}) == "paused");
    REQUIRE(ReportState({true, false, now, now - 90 * Second, now - Second, 0}) == "running");
    REQUIRE(ReportState({true, false, now, now - 90 * Second, now - 6 * Second, 0}) == "stuck");
    REQUIRE(ReportState({true, false, now, now - 90 * Second, 0, now - Second}) == "loading");
    REQUIRE(ReportState({true, false, now, now - 90 * Second, 0, now - 61 * Second}) == "stuck");
    REQUIRE(ReportState({true, false, now, now - 30 * Second, 0, 0}) == "loading");
}

TEST_CASE("Frame history shows when frames stopped", "[core][nx2_report]") {
    std::vector<s64> frames;
    for (s64 ns = 0; ns < 2 * Second; ns += Second / 50) {
        frames.push_back(100 * Second + ns);
    }
    frames.push_back(102 * Second + Second / 2);
    const auto history = FrameHistory(frames, 105 * Second);
    REQUIRE(history["seconds"] == 6);
    u64 total = 0;
    for (const auto& fps : history["fps"]) {
        total += fps.get<u64>();
    }
    REQUIRE(total == frames.size());
    REQUIRE(history["fps"].back() == 0);
    REQUIRE(history["slow_frames"].size() == 1);
    REQUIRE(history["slow_frames"][0]["ms"] == 520);
    REQUIRE(FrameHistory({}, 0)["seconds"] == 0);
}

TEST_CASE("A report tells graphics load from no measurement", "[core][nx2_report]") {
    // Ahead of anything another test measured.
    const s64 begin = Activity::NowNs() + 1000 * Second;
    REQUIRE(Core::Nx2Debug::GpuLoadReport(begin, begin + 10 * Second) == "not available");

    constexpr s64 Ms = 1'000'000;
    const auto sample = [&](s64 at, s64 frame, s64 busy) {
        Activity::NoteGpuSample({begin + at - frame, begin + at, busy});
    };
    sample(1 * Second, 20 * Ms, 10 * Ms);
    // Work the driver ran into the next frame is no more than the whole frame.
    sample(2 * Second, 10 * Ms, 12 * Ms);
    sample(11 * Second, 10 * Ms, 1 * Ms);
    const auto load = Core::Nx2Debug::GpuLoadReport(begin, begin + 10 * Second);
    REQUIRE(load["percent"] == 75.0);
    REQUIRE(load["busy_ms"] == 11.0);
    REQUIRE(load["frame_ms"] == 15.0);
    REQUIRE(load["samples"].size() == 2);
    REQUIRE(load["samples"][0]["percent"] == 50.0);
    REQUIRE(load["samples"][0]["s_ago"] == 9.0);
}

TEST_CASE("A report has each frame's wait for the display", "[core][nx2_report]") {
    using Activity::DisplayWait;
    using Core::Nx2Debug::DisplayWaitReport;
    const auto wait = [](DisplayWait kind, std::chrono::milliseconds ms) {
        std::this_thread::sleep_for(1ms);
        Activity::NoteDisplayWait(kind, std::chrono::steady_clock::now() - ms);
        std::this_thread::sleep_for(1ms);
    };
    wait(DisplayWait::Acquire, 500ms);
    std::vector<s64> presents{Activity::NowNs()};
    REQUIRE(DisplayWaitReport(presents) == "not available");
    presents.push_back(presents[0] + 1);
    REQUIRE(DisplayWaitReport(presents) == "not available");
    presents.pop_back();

    wait(DisplayWait::Acquire, 10ms);
    wait(DisplayWait::Acquire, 20ms);
    wait(DisplayWait::Present, 4ms);
    presents.push_back(Activity::NowNs());
    std::this_thread::sleep_for(1ms);
    presents.push_back(Activity::NowNs());
    wait(DisplayWait::Present, 500ms);

    const auto report = DisplayWaitReport(presents);
    REQUIRE(report["acquire_ms"].size() == 2);
    REQUIRE(report["acquire_ms"][0].get<double>() >= 30.0);
    REQUIRE(report["acquire_ms"][0].get<double>() < 500.0);
    REQUIRE(report["acquire_ms"][1].is_null());
    REQUIRE(report["present_ms"][0].get<double>() >= 4.0);
    REQUIRE(report["present_ms"][0].get<double>() < 500.0);
    REQUIRE(report["mean"]["acquire_ms"].get<double>() >= 15.0);
    REQUIRE(report["free_frame_ms"] == "not available");
    REQUIRE(report["mean"]["free_frame_ms"] == "not available");
}

TEST_CASE("A report lists the files of enabled mods only", "[core][nx2_report]") {
    const Tests::TempDir directory{"lichii-mod-files"};
    const auto mods = directory / "mods";
    WriteFile(mods / "On" / "romfs" / "Actor" / "Link.pack", 12);
    WriteFile(mods / "On" / "exefs" / "main.pchtxt", 0);
    WriteFile(mods / "Off" / "romfs" / "secret.bin", 3);
    WriteFile(mods / "cheat_fps.txt", 7);
    WriteFile(directory / "sd" / "romfs" / "a.bin", 5);
    FileSys::RealVfsFilesystem files;
    const auto open = [&](const std::filesystem::path& path) {
        return files.OpenDirectory(path.generic_string(), FileSys::OpenMode::Read);
    };
    FileSys::Patch update = Mod("Update", true, "somewhere");
    update.type = FileSys::PatchType::Update;
    const std::vector<FileSys::Patch> patches{
        update,
        Mod("On", true, (mods / "On").generic_string()),
        Mod("Off", false, (mods / "Off").generic_string()),
        Mod("cheat_fps.txt", true, (mods / "cheat_fps.txt").generic_string()),
        Mod("SDMC", true, ""),
        Mod("Built into Lichii", true, ""),
    };
    const auto report = Core::Nx2Debug::ModFilesReport(patches, open(mods), open(directory / "sd"));
    REQUIRE(report ==
            nlohmann::json::array({
                {{"name", "On"},
                 {"files", {{"exefs/main.pchtxt", 0}, {"romfs/Actor/Link.pack", 12}}},
                 {"complete", true}},
                {{"name", "cheat_fps.txt"}, {"files", {{"cheat_fps.txt", 7}}}, {"complete", true}},
                {{"name", "SDMC"}, {"files", {{"romfs/a.bin", 5}}}, {"complete", true}},
            }));
    REQUIRE(Core::Nx2Debug::ModFilesReport(patches, nullptr, nullptr).empty());

    // A link inside a mod doesn't bring in the files of another folder, but the mod itself may be
    // one.
    WriteFile(directory / "private" / "diary.txt", 9);
    std::error_code error;
    std::filesystem::create_directory_symlink(directory / "private", mods / "On" / "romfs" / "out",
                                              error);
    std::filesystem::create_directory_symlink(directory / "sd", mods / "Linked", error);
    if (error) {
        return;
    }
    const std::vector<FileSys::Patch> linked{Mod("On", true, "somewhere"),
                                             Mod("Linked", true, "somewhere")};
    const auto links = Core::Nx2Debug::ModFilesReport(linked, open(mods), nullptr);
    REQUIRE(links[0]["files"].size() == 2);
    REQUIRE(links[0]["complete"] == false);
    REQUIRE(links[1]["files"] == nlohmann::json{{"romfs/a.bin", 5}});
    REQUIRE(links[1]["complete"] == true);
}

TEST_CASE("A report's mod file list is capped", "[core][nx2_report]") {
    std::vector<FileSys::VirtualDir> mods;
    std::vector<FileSys::Patch> patches;
    for (int mod = 0; mod < 7; ++mod) {
        std::vector<FileSys::VirtualFile> files;
        for (int file = 0; file < (mod == 0 ? 2000 : 2001); ++file) {
            files.push_back(
                std::make_shared<FileSys::VectorVfsFile>(std::vector<u8>{}, std::to_string(file)));
        }
        const std::string name = "mod " + std::to_string(mod);
        mods.push_back(std::make_shared<FileSys::VectorVfsDirectory>(
            std::move(files), std::vector<FileSys::VirtualDir>{}, name));
        patches.push_back(Mod(name, true, "somewhere"));
    }
    // A folder inside itself, as a link can make one, ends too.
    const auto loop = std::make_shared<FileSys::VectorVfsDirectory>(
        std::vector<FileSys::VirtualFile>{}, std::vector<FileSys::VirtualDir>{}, "loop");
    loop->AddDirectory(loop);
    SCOPE_EXIT {
        loop->DeleteSubdirectory("loop");
    };
    patches.push_back(Mod("cheat_late.txt", true, "somewhere"));
    const auto root = std::make_shared<FileSys::VectorVfsDirectory>(
        std::vector<FileSys::VirtualFile>{
            std::make_shared<FileSys::VectorVfsFile>(std::vector<u8>{}, "cheat_late.txt")},
        std::move(mods));
    const auto report = Core::Nx2Debug::ModFilesReport(patches, root, nullptr);
    REQUIRE(report.size() == 8);
    size_t total = 0;
    for (const auto& mod : report) {
        total += mod["files"].size();
    }
    REQUIRE(total == 10000);
    REQUIRE(report[0]["complete"] == true);
    REQUIRE(report[1]["files"].size() == 2000);
    REQUIRE(report[1]["complete"] == false);
    REQUIRE(report[6]["files"].empty());
    REQUIRE(report[6]["complete"] == false);
    REQUIRE(report[7]["files"].empty());
    REQUIRE(report[7]["complete"] == false);

    const std::vector<FileSys::Patch> looped{Mod("loop", true, "somewhere")};
    const auto holder = std::make_shared<FileSys::VectorVfsDirectory>(
        std::vector<FileSys::VirtualFile>{}, std::vector<FileSys::VirtualDir>{loop});
    REQUIRE(Core::Nx2Debug::ModFilesReport(looped, holder, nullptr)[0]["complete"] == false);
}

TEST_CASE("A host stack snapshot shows the thread that is stuck", "[core][nx2_report]") {
    const StuckThread stuck{"StuckGPU"};
    std::string unnamed;
    const std::string text =
        Nx2Sampler::StackSnapshot(2, 50, [&unnamed](const std::string& early) { unnamed = early; });
    for (const std::string& report : {text, unnamed}) {
        const size_t at = report.find("thread \"StuckGPU\"");
        INFO(report);
        REQUIRE(at != std::string::npos);
        const std::string own = report.substr(at, report.find("\nthread ", at + 1) - at);
        REQUIRE(own.find("2 of 2 samples") != std::string::npos);
        REQUIRE(own.find("#0 ") != std::string::npos);
        REQUIRE(own.find("tests") != std::string::npos);
    }
}

TEST_CASE("Work that never returns is in the activity report", "[core][nx2_report]") {
    const StuckThread stuck{"StuckGPU"};
    const auto report = Core::Nx2Debug::ActivityReport(Activity::NowNs());
    bool found = false;
    for (const auto& work : report["working_now"]) {
        found |= work["what"] == "waiting for a GPU tick" && work["tick"] == 4242 &&
                 work["for_s"].get<double>() >= 0.04;
    }
    REQUIRE(found);
}

TEST_CASE("Refused shaders are listed with their hash, stage and reason", "[core][nx2_report]") {
    auto& refused = VideoCore::Nx2RefusedShaders::Get();
    refused.Clear();
    SCOPE_EXIT {
        refused.Clear();
    };
    refused.Note({.native_key = 0x12ab, .stage = Shader::Stage::Compute}, "unsupported opcode");
    refused.Note({.native_key = 0x12ab, .stage = Shader::Stage::Compute}, "at another address");
    refused.Note({.shader_hash = 0x34cd, .stage = Shader::Stage::Fragment}, "too many textures");
    const nlohmann::json expected = {{"complete", true},
                                     {"shaders",
                                      {{{"stage", "fragment"},
                                        {"native_key", nullptr},
                                        {"hash", "00000000000034cd"},
                                        {"reason", "too many textures"}},
                                       {{"stage", "compute"},
                                        {"native_key", "00000000000012ab"},
                                        {"hash", nullptr},
                                        {"reason", "unsupported opcode"}}}}};
    REQUIRE(Core::Nx2Debug::RefusedShadersReport() == expected);

    for (u64 key = 1; key <= VideoCore::Nx2RefusedShaders::MaxShaders; ++key) {
        refused.Note({.native_key = key, .stage = Shader::Stage::VertexB}, "x");
    }
    const auto full = Core::Nx2Debug::RefusedShadersReport();
    REQUIRE(full["shaders"].size() == VideoCore::Nx2RefusedShaders::MaxShaders);
    REQUIRE_FALSE(full["complete"].get<bool>());
}

TEST_CASE("The guest threads of a report name what they wait for", "[core][nx2_report]") {
    SysmixTests::Context context;
    Kernel::KernelCore& kernel = context.system.Kernel();
    Service::KernelHelpers::ServiceContext service{context.system, "report-test"};
    Kernel::KEvent* const named = service.CreateEvent("nx2:vdecsvc:Ready");
    Kernel::KEvent* const unnamed = Kernel::KEvent::Create(kernel);
    unnamed->Initialize(kernel, nullptr);
    Kernel::KEvent::Register(kernel, unnamed);

    const auto wait_for = [&kernel](std::vector<Kernel::KSynchronizationObject*> objects) {
        return [&kernel, objects]() mutable {
            s32 index = -1;
            Kernel::KSynchronizationObject::Wait(kernel, &index, objects.data(),
                                                 static_cast<s32>(objects.size()), -1);
        };
    };
    const ReportedThread both{kernel,
                              wait_for({&unnamed->GetReadableEvent(), &named->GetReadableEvent()})};
    both.AwaitWait();
    const ReportedThread one{kernel, wait_for({&named->GetReadableEvent()})};
    one.AwaitWait();
    const ReportedThread joining{kernel, wait_for({one.Thread()})};
    joining.AwaitWait();

    std::string early;
    const std::string report = Core::Nx2Debug::GuestThreadsReport(
        context.system, [&early](std::string text) { early = std::move(text); });

    joining.Thread()->WaitCancel(kernel);
    unnamed->Signal(kernel);
    named->Signal(kernel);

    for (const std::string& text : {early, report}) {
        INFO(text);
        const auto id = [](const std::string& lines, const std::string& after) {
            const size_t at = lines.find(after);
            REQUIRE(at != std::string::npos);
            return std::stoul(lines.substr(at + after.size()));
        };
        const std::string both_lines = both.Lines(text);
        const std::string one_lines = one.Lines(text);
        const std::string joining_lines = joining.Lines(text);
        const auto shared = id(one_lines, "waits for KReadableEvent #");
        const auto other = id(both_lines, "waits for KReadableEvent #");
        CHECK(one_lines.ends_with(
            fmt::format("KReadableEvent #{} \"nx2:vdecsvc:Ready\"\n", shared)));
        CHECK(other != shared);
        CHECK(both_lines.ends_with(fmt::format("    waits for KReadableEvent #{} or KReadableEvent "
                                               "#{} \"nx2:vdecsvc:Ready\"\n",
                                               other, shared)));
        const auto thread = id(joining_lines, "waits for KThread #");
        CHECK(thread != shared);
        CHECK(thread != other);
        CHECK(joining_lines.ends_with(
            fmt::format("KThread #{} (exit of t{})\n", thread, one.Id())));
    }
    service.CloseEvent(named);
    unnamed->GetReadableEvent().Close(kernel);
    unnamed->Close(kernel);
}

TEST_CASE("A guest thread that waits for a reply is reported as such", "[core][nx2_report]") {
    SysmixTests::Context context;
    Kernel::KernelCore& kernel = context.system.Kernel();
    std::atomic<Kernel::KSession*> session{};
    const ReportedThread client{kernel, [&] {
        Kernel::KScopedResourceReservation reservation{
            kernel, Kernel::GetCurrentProcessPointer(kernel),
            Kernel::LimitableResource::SessionCountMax};
        ASSERT(reservation.Succeeded());
        auto* const created = Kernel::KSession::Create(kernel);
        created->Initialize(kernel, nullptr, 0);
        reservation.Commit();
        Kernel::KSession::Register(kernel, created);
        session = created;
        (void)created->GetClientSession().SendSyncRequest(kernel, 0, 0);
        created->GetClientSession().Close(kernel);
    }};
    client.AwaitWait();
    const std::string report =
        Core::Nx2Debug::GuestThreadsReport(context.system, [](std::string) {});
    session.load()->GetServerSession().Close(kernel);
    CHECK(client.Lines(report).find("Waiting (IPC)") != std::string::npos);
}

TEST_CASE("Threads are looked at once in a stall and at most every 30 s", "[core][nx2_report]") {
    Core::Nx2Debug::StallDetector detector;
    s64 now = 100 * Second;
    s64 present = now;
    /// Reads four times a second, and counts how often the threads are looked at.
    const auto run = [&](double seconds, bool frames, bool shows = true) {
        int looks = 0;
        for (int i = 0; i < static_cast<int>(seconds * 4); ++i) {
            now += Second / 4;
            present = frames ? now : present;
            looks += detector.Update({now, present, shows}) ? 1 : 0;
        }
        return looks;
    };
    CHECK(run(5, true) == 0);
    CHECK(run(0.75, false) == 0);
    CHECK(run(0.25, false) == 1);
    CHECK(run(600, false) == 0);
    CHECK(run(1, true) == 0);
    CHECK(run(2.5, false) == 1);
    CHECK(run(1, true) == 0);
    CHECK(run(2.5, false) == 0);
    CHECK(run(30, true) == 0);

    CHECK(run(60, false, false) == 0);
    CHECK(run(0.75, false) == 0);
    CHECK(run(0.25, false) == 1);
    CHECK(run(40, true) == 0);
    now += 3600 * Second;
    CHECK(run(1, false) == 0);
    CHECK(run(0.25, false) == 1);
}

TEST_CASE("A stall that is over is in the report with every thread", "[core][nx2_report]") {
    SysmixTests::Context context;
    Kernel::KernelCore& kernel = context.system.Kernel();
    Service::KernelHelpers::ServiceContext service{context.system, "report-test"};
    Kernel::KEvent* const event = service.CreateEvent("report-test:Frame");
    const ReportedThread guest{kernel, [&] {
        Kernel::KSynchronizationObject* object = &event->GetReadableEvent();
        s32 index = -1;
        Kernel::KSynchronizationObject::Wait(kernel, &index, &object, 1, -1);
    }};
    guest.AwaitWait();
    const StuckThread host{"StuckGPU"};
    Activity::BeginSession("A test starts");
    Activity::SetPhase(Activity::Phase::Running);
    SCOPE_EXIT {
        Activity::SetPhase(Activity::Phase::None);
    };
    std::this_thread::sleep_for(1ms);
    std::string report;
    {
        const Core::Nx2Debug::StallWatch watch{context.system};
        Activity::NoteGuestPresent(Activity::NowNs());
        const auto until = std::chrono::steady_clock::now() + 15s;
        while (report.empty() && std::chrono::steady_clock::now() < until) {
            std::this_thread::sleep_for(50ms);
            report = Core::Nx2Debug::StallsReport(Activity::NowNs());
        }
        INFO(report);
        CHECK(report.find("next frame at never") != std::string::npos);
        Activity::NoteGuestPresent(Activity::NowNs());
        std::this_thread::sleep_for(500ms);
        report = Core::Nx2Debug::StallsReport(Activity::NowNs());
    }
    event->Signal(kernel);
    INFO(report);
    CHECK(report.find("next frame at never") == std::string::npos);
    CHECK(report.find("thread \"StuckGPU\"") != std::string::npos);
    CHECK(guest.Lines(report).find("\"report-test:Frame\"") != std::string::npos);
    service.CloseEvent(event);
}

TEST_CASE("A bug report works with no game running", "[core][nx2_report]") {
    const ScopedSystemTestContext context;
    const Tests::TempDir directory{"lichii-bug-report"};
    const auto abandoned = directory.Path() / ".work-20260101-120000-1";
    const auto recent = directory.Path() / ".work-20260102-120000-1";
    std::filesystem::create_directories(abandoned / "frame");
    std::filesystem::create_directories(recent);
    std::filesystem::last_write_time(abandoned, std::filesystem::file_time_type::clock::now() -
                                                    std::chrono::hours{25});
    Core::System system;
    system.Initialize();
    Core::Nx2Debug::BugBundle bundle{system, {.trigger = "ui", .directory = directory.Path()}};
    REQUIRE_FALSE(std::filesystem::exists(abandoned));
    REQUIRE(std::filesystem::exists(recent));
    const std::atomic<bool> stop{false};
    auto& refused = VideoCore::Nx2RefusedShaders::Get();
    refused.Note({.native_key = 1, .stage = Shader::Stage::Compute}, "of a game that has ended");
    SCOPE_EXIT {
        refused.Clear();
    };
    bundle.Capture(stop);
    const auto small = bundle.Write("It never starts");
    REQUIRE(std::filesystem::exists(small.path));
    REQUIRE(small.manifest["state"] == "menu");
    REQUIRE(small.manifest["game"].is_null());
    const std::string date = small.manifest["build"]["date"];
    REQUIRE(date.size() == 20);
    REQUIRE(date[10] == 'T');
    REQUIRE(date.back() == 'Z');
    const auto program = Common::MainCodeModule();
    REQUIRE(program);
    REQUIRE(program->name.starts_with("tests"));
    if (!program->build_id.empty()) {
        REQUIRE(small.manifest["build"]["build_id"] == program->build_id);
        REQUIRE(program->build_id.find_first_not_of("0123456789abcdef") == std::string::npos);
        REQUIRE(program->build_id.size() >= 32);
    }
    REQUIRE(small.manifest["description"] == "It never starts");
    REQUIRE_FALSE(small.frame_error.empty());
    REQUIRE(small.manifest["frame_times"]["gpu_load_percent"] == "not available");
    const auto large = bundle.Write("", Core::Nx2Debug::BugBundle::UPLOAD_SIZE_LIMIT);
    REQUIRE(large.manifest["size_limit"] == Core::Nx2Debug::BugBundle::UPLOAD_SIZE_LIMIT);
    std::vector<std::string> paths;
    for (const auto& part : large.manifest["parts"]) {
        paths.push_back(part["path"]);
    }
    for (const char* const wanted :
         {"activity.json", "memory.json", "threads-host.txt", "settings.txt", "mod_files.json"}) {
        INFO(wanted);
        REQUIRE(std::ranges::find(paths, wanted) != paths.end());
    }
    REQUIRE(std::ranges::find(paths, "refused_shaders.json") == paths.end());
}

TEST_CASE("The teardown of a game waits for a report that still reads it", "[core][nx2_report]") {
    using Core::Nx2Debug::SessionUse;
    const auto gate = std::make_shared<std::mutex>();
    std::unique_lock held{*gate};
    const std::atomic<bool> stop{false};
    auto use = SessionUse::Begin();
    REQUIRE(use);
    TimedPart<int> stuck{50ms, [gate, use](const auto&) {
                             std::scoped_lock lock{*gate};
                             return 1;
                         }};
    use.reset();
    REQUIRE_FALSE(stuck.Take(stop).value);

    std::atomic<bool> freed{false};
    SessionUse::BeginTeardown();
    REQUIRE(SessionUse::Ending());
    REQUIRE_FALSE(SessionUse::Begin());
    std::jthread teardown{[&freed] {
        SessionUse::WaitForAll();
        freed = true;
    }};
    std::this_thread::sleep_for(100ms);
    REQUIRE_FALSE(freed);
    held.unlock();
    teardown.join();
    REQUIRE(freed);
    SessionUse::EndTeardown();
    REQUIRE(SessionUse::Begin());
}
