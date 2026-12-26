// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <iterator>
#include <list>
#include <optional>
#include <unordered_map>
#include <vector>

#include <fmt/chrono.h>
#include <fmt/format.h>

#include "common/fs/fs_util.h"
#include "common/memory_detect.h"
#include "common/nx2_activity.h"
#include "core/arm/debug.h"
#include "core/core.h"
#include "core/debugger/nx2_report_parts.h"
#include "core/debugger/nx2_report_text.h"
#include "core/file_sys/patch_manager.h"
#include "core/file_sys/vfs/vfs.h"
#include "core/hardware_properties.h"
#include "core/hle/kernel/k_light_lock.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_readable_event.h"
#include "core/hle/kernel/k_scheduler.h"
#include "core/hle/kernel/k_synchronization_object.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/service/kernel_helpers.h"
#include "video_core/nx2_refused_shaders.h"

namespace Core::Nx2Debug {
namespace {

using nlohmann::json;
namespace Activity = Common::Nx2Activity;

constexpr s64 Second = 1'000'000'000;
constexpr std::string_view NotAvailable = "not available";
constexpr size_t MaxFilesPerMod = 2000;
constexpr size_t MaxModFiles = 10000;
constexpr size_t MaxModFolderDepth = 32;

double Rounded(double value, double steps) {
    return std::round(value * steps) / steps;
}

/// Whether folder is a link to a place outside parent, whose files are not the mod's own.
bool LeadsElsewhere(const FileSys::VfsDirectory& folder, const FileSys::VfsDirectory& parent) {
    std::error_code error;
    const auto path = [&error](const FileSys::VfsDirectory& dir) {
        return std::filesystem::canonical(Common::FS::ToU8String(dir.GetFullPath()), error);
    };
    const auto inner = path(folder);
    const auto outer = path(parent);
    return !error && inner.parent_path() != outer;
}

/// Adds the files under folder to files, with prefix before their names. False when some are left
/// out: room, which folders use up too, ran out, the folders go too deep or a link leads out of the
/// mod.
bool AddFiles(json& files, const FileSys::VfsDirectory& folder, const std::string& prefix,
              size_t depth, size_t& room) {
    bool complete = true;
    for (const FileSys::VirtualFile& file : folder.GetFiles()) {
        if (room == 0) {
            return false;
        }
        --room;
        // Two names can become the same one.
        complete &= files.emplace(Redact(prefix + file->GetName()), file->GetSize()).second;
    }
    for (const FileSys::VirtualDir& inner : folder.GetSubdirectories()) {
        if (room == 0 || depth == MaxModFolderDepth) {
            return false;
        }
        --room;
        complete &= !LeadsElsewhere(*inner, folder) &&
                    AddFiles(files, *inner, prefix + inner->GetName() + '/', depth + 1, room);
    }
    return complete;
}

/// Seconds before now with milliseconds, or null for never.
json Ago(s64 now_ns, s64 ns) {
    return ns == 0 ? json{} : json(static_cast<double>((now_ns - ns) / 1'000'000) / 1000.0);
}

json BuildList(const std::vector<Activity::Build>& builds, s64 now_ns) {
    json list = json::array();
    for (const Activity::Build& build : builds) {
        list.push_back(
            {{"kind", build.work == Activity::Work::ComputeBuild ? "compute" : "graphics"},
             {"hash", fmt::format("{:016x}", build.hash)},
             {"ms", static_cast<double>(static_cast<s64>(build.ms * 100.0)) / 100.0},
             {"finished_s_ago", Ago(now_ns, build.end_ns)}});
    }
    return list;
}

/// A kernel object that a guest thread waits for.
struct WaitObject {
    u32 id; ///< The same for every thread of the report that waits for this object
    const char* type;
    std::string name;
    std::optional<u64> thread; ///< The thread whose exit signals it
};

struct GuestThread {
    Kernel::KThread* thread;
    u64 id;
    s32 priority;
    s32 core;
    bool running;
    std::string state;
    u64 wait_key;
    u64 wait_address;
    std::optional<u64> lock_owner;
    std::vector<WaitObject> objects;
};

using ObjectIds = std::unordered_map<const Kernel::KSynchronizationObject*, u32>;

/// Needs the scheduler lock, which keeps the waiting thread and so its objects in place. The lock
/// of the event names is only ever held to look one up or change it, so no stuck thread has it.
std::vector<WaitObject> WaitObjects(Kernel::KernelCore& kernel, const Kernel::KThread& thread,
                                    ObjectIds& ids) {
    std::vector<WaitObject> objects;
    for (const Kernel::KSynchronizationObject* const object :
         thread.GetWaitObjectsForDebugging(kernel)) {
        const u32 id = ids.try_emplace(object, static_cast<u32>(ids.size() + 1)).first->second;
        WaitObject& wait = objects.emplace_back();
        wait.id = id;
        wait.type = object->GetTypeName();
        if (const auto* const event = object->DynamicCast<const Kernel::KReadableEvent*>()) {
            wait.name = Service::KernelHelpers::ServiceContext::GetEventName(event->GetParent());
        } else if (const auto* const target = object->DynamicCast<const Kernel::KThread*>()) {
            wait.thread = target->GetThreadId();
        } else if (const auto* const process = object->DynamicCast<const Kernel::KProcess*>()) {
            wait.name = process->GetName();
        }
    }
    return objects;
}

std::string Describe(const GuestThread& guest) {
    std::string text = fmt::format("t{} prio {} core {}: {}{}", guest.id, guest.priority,
                                   guest.core, guest.state, guest.running ? ", on a core now" : "");
    if (guest.wait_key != 0) {
        text += fmt::format(", key {:#x}", guest.wait_key);
    }
    if (guest.lock_owner) {
        text += fmt::format(", lock {:#x} held by t{}", guest.wait_address, *guest.lock_owner);
    }
    return text;
}

/// A line with the objects a thread waits for, or nothing.
std::string DescribeWait(const GuestThread& guest) {
    std::string text;
    for (const WaitObject& object : guest.objects) {
        text += fmt::format("{}{} #{}", text.empty() ? "    waits for " : " or ", object.type,
                            object.id);
        if (!object.name.empty()) {
            text += fmt::format(" \"{}\"", object.name);
        }
        if (object.thread) {
            text += fmt::format(" (exit of t{})", *object.thread);
        }
    }
    return text.empty() ? text : text + '\n';
}

} // Anonymous namespace

std::string_view ReportState(const Liveness& live) {
    if (!live.powered) {
        return "menu";
    }
    if (live.paused) {
        return "paused";
    }
    if (live.last_present_ns != 0) {
        return live.now_ns - live.last_present_ns > 5 * Second ? "stuck" : "running";
    }
    const s64 last_step = (std::max)(live.last_load_step_ns, live.session_start_ns);
    return live.now_ns - last_step > 60 * Second ? "stuck" : "loading";
}

json FrameHistory(std::span<const s64> present_ns, s64 now_ns) {
    json fps = json::array();
    json longest = json::array();
    json slow = json::array();
    if (present_ns.empty()) {
        return {{"seconds", 0}, {"fps", fps}, {"longest_ms", longest}, {"slow_frames", slow}};
    }
    const auto seconds =
        static_cast<size_t>((std::max<s64>)(now_ns - present_ns.front(), 0) / Second) + 1;
    std::vector<u32> count(seconds);
    std::vector<double> worst(seconds);
    // Second 0 is the oldest one; the last one ends now.
    const auto second_of = [&](s64 ns) {
        return seconds - 1 - static_cast<size_t>((std::max<s64>)(now_ns - ns, 0) / Second);
    };
    for (size_t i = 0; i < present_ns.size(); ++i) {
        ++count[second_of(present_ns[i])];
        if (i == 0) {
            continue;
        }
        const double ms = static_cast<double>(present_ns[i] - present_ns[i - 1]) / 1e6;
        double& second_worst = worst[second_of(present_ns[i])];
        second_worst = (std::max)(second_worst, ms);
        if (ms > 50.0) {
            slow.push_back({{"s_ago", Ago(now_ns, present_ns[i])}, {"ms", static_cast<s64>(ms)}});
        }
    }
    for (size_t i = 0; i < seconds; ++i) {
        fps.push_back(count[i]);
        longest.push_back(static_cast<double>(static_cast<s64>(worst[i] * 10.0)) / 10.0);
    }
    return {{"seconds", seconds},
            {"fps", std::move(fps)},
            {"longest_ms", std::move(longest)},
            {"slow_frames", std::move(slow)}};
}

json GpuLoadReport(s64 begin_ns, s64 now_ns) {
    json samples = json::array();
    double percent = 0;
    double busy_ms = 0;
    double frame_ms = 0;
    for (const Activity::GpuSample& sample : Activity::GpuSamplesSince(begin_ns)) {
        const s64 frame_ns = sample.end_ns - sample.begin_ns;
        if (frame_ns <= 0 || sample.end_ns > now_ns) {
            continue;
        }
        const double load = (std::min)(100.0, static_cast<double>(sample.busy_ns) * 100.0 /
                                                  static_cast<double>(frame_ns));
        percent += load;
        busy_ms += static_cast<double>(sample.busy_ns) / 1e6;
        frame_ms += static_cast<double>(frame_ns) / 1e6;
        samples.push_back({{"s_ago", Ago(now_ns, sample.end_ns)},
                           {"percent", Rounded(load, 10)},
                           {"busy_ms", Rounded(static_cast<double>(sample.busy_ns) / 1e6, 100)},
                           {"frame_ms", Rounded(static_cast<double>(frame_ns) / 1e6, 100)}});
    }
    if (samples.empty()) {
        return NotAvailable;
    }
    const auto count = static_cast<double>(samples.size());
    return {{"percent", Rounded(percent / count, 10)},
            {"busy_ms", Rounded(busy_ms / count, 100)},
            {"frame_ms", Rounded(frame_ms / count, 100)},
            {"samples", std::move(samples)}};
}

json DisplayWaitReport(std::span<const s64> presents_ns) {
    using Activity::DisplayWait;
    if (presents_ns.size() < 2) {
        return NotAvailable;
    }
    const std::span<const s64> frame_ends = presents_ns.subspan(1);
    json report = json::object();
    json mean = json::object();
    bool any = false;
    for (const auto& [wait, name] : {std::pair{DisplayWait::FreeFrame, "free_frame_ms"},
                                     std::pair{DisplayWait::Acquire, "acquire_ms"},
                                     std::pair{DisplayWait::Present, "present_ms"}}) {
        std::vector<std::optional<double>> frames(frame_ends.size());
        double total = 0;
        bool measured = false;
        for (const Activity::Span& span :
             Activity::DisplayWaitsSince(wait, presents_ns.front() + 1)) {
            const auto frame = std::ranges::lower_bound(frame_ends, span.end_ns);
            if (frame == frame_ends.end()) {
                continue;
            }
            auto& ms = frames[static_cast<size_t>(frame - frame_ends.begin())];
            ms = ms.value_or(0.0) + static_cast<double>(span.ns) / 1e6;
            total += static_cast<double>(span.ns) / 1e6;
            measured = true;
        }
        if (!measured) {
            report[name] = NotAvailable;
            mean[name] = NotAvailable;
            continue;
        }
        any = true;
        json list = json::array();
        for (const auto& ms : frames) {
            list.push_back(ms ? json(Rounded(*ms, 10)) : json{});
        }
        report[name] = std::move(list);
        mean[name] = Rounded(total / static_cast<double>(frames.size()), 100);
    }
    if (!any) {
        return NotAvailable;
    }
    report["mean"] = std::move(mean);
    return report;
}

json ModFilesReport(std::span<const FileSys::Patch> patches, const FileSys::VirtualDir& mods,
                    const FileSys::VirtualDir& sd_card_mod) {
    json report = json::array();
    const auto folders = mods ? mods->GetSubdirectories() : std::vector<FileSys::VirtualDir>{};
    const auto cheats = mods ? mods->GetFiles() : std::vector<FileSys::VirtualFile>{};
    size_t room = MaxModFiles;
    for (const FileSys::Patch& patch : patches) {
        if (!patch.enabled || patch.type != FileSys::PatchType::Mod) {
            continue;
        }
        json files = json::object();
        bool complete = true;
        const auto add_folder = [&](const FileSys::VfsDirectory& folder) {
            const size_t allowed = (std::min)(room, MaxFilesPerMod);
            size_t left = allowed;
            complete = AddFiles(files, folder, {}, 0, left);
            room -= allowed - left;
        };
        if (patch.location.empty()) {
            // Lichii's own patches have no files.
            if (patch.name != "SDMC" || !sd_card_mod) {
                continue;
            }
            add_folder(*sd_card_mod);
        } else if (const auto folder =
                       std::ranges::find(folders, patch.name, &FileSys::VfsDirectory::GetName);
                   folder != folders.end()) {
            add_folder(**folder);
        } else if (const auto cheat =
                       std::ranges::find(cheats, patch.name, &FileSys::VfsFile::GetName);
                   cheat != cheats.end()) {
            complete = room != 0;
            if (complete) {
                --room;
                files[Redact(patch.name)] = (*cheat)->GetSize();
            }
        } else {
            continue;
        }
        report.push_back(
            {{"name", Redact(patch.name)}, {"files", std::move(files)}, {"complete", complete}});
    }
    return report;
}

json RefusedShadersReport() {
    const auto stage_name = [](Shader::Stage stage) {
        switch (stage) {
        case Shader::Stage::VertexA:
        case Shader::Stage::VertexB:
            return "vertex";
        case Shader::Stage::TessellationControl:
            return "tessellation control";
        case Shader::Stage::TessellationEval:
            return "tessellation evaluation";
        case Shader::Stage::Geometry:
            return "geometry";
        case Shader::Stage::Fragment:
            return "fragment";
        case Shader::Stage::Compute:
            return "compute";
        case Shader::Stage::Task:
            return "task";
        case Shader::Stage::Mesh:
            return "mesh";
        }
        return "unknown";
    };
    const auto hash = [](u64 value) {
        return value != 0 ? json(fmt::format("{:016x}", value)) : json{};
    };
    const auto list = VideoCore::Nx2RefusedShaders::Get().Snapshot();
    json shaders = json::array();
    for (const auto& [key, reason] : list.shaders) {
        shaders.push_back({{"stage", stage_name(key.stage)},
                           {"native_key", hash(key.native_key)},
                           {"hash", hash(key.shader_hash)},
                           {"reason", reason}});
    }
    return {{"complete", list.complete}, {"shaders", std::move(shaders)}};
}

json ActivityReport(s64 now_ns) {
    const auto& gpu = Activity::g_gpu;
    const auto load = [](const auto& value) { return value.load(std::memory_order_relaxed); };
    const auto ago = [&](const std::atomic<s64>& time) { return Ago(now_ns, load(time)); };

    json submits = json::array();
    for (const Activity::Submit& submit : Activity::RecentSubmits()) {
        submits.push_back({{"tick", submit.tick},
                           {"s_ago", Ago(now_ns, submit.ns)},
                           {"present", submit.present},
                           {"done", submit.tick <= load(gpu.completed_tick)}});
    }
    json working = json::array();
    for (const Activity::RunningWork& work : Activity::RunningWorkNow()) {
        json entry = {{"what", Activity::WorkName(work.work)},
                      {"thread", work.thread},
                      {"for_s", Ago(now_ns, work.since_ns)}};
        if (work.work == Activity::Work::GpuWait) {
            entry["tick"] = work.id;
        } else if (work.id != 0) {
            entry["id"] = fmt::format("{:016x}", work.id);
        }
        working.push_back(std::move(entry));
    }
    const Activity::Builds builds = Activity::PipelineBuilds();
    json meters = json::array();
    for (const Activity::MeterValues& meter : Activity::Meters()) {
        json counters = json::object();
        for (const auto& [name, value] : meter.counters) {
            counters[name] = value;
        }
        meters.push_back({{"kind", meter.kind},
                          {"name", meter.name},
                          {"last_active_s_ago", Ago(now_ns, meter.last_ns)},
                          {"counters", std::move(counters)}});
    }
    const Activity::LoadStage stage = Activity::CurrentLoadStage();
    return {
        {"session_s", Ago(now_ns, Activity::SessionStartNs())},
        {"last_game_frame_s_ago", Ago(now_ns, Activity::LastGuestPresentNs())},
        {"loading",
         {{"stage", stage.stage},
          {"done", stage.value},
          {"total", stage.total},
          {"last_step_s_ago", Ago(now_ns, stage.ns)}}},
        {"gpu_queue",
         {{"submitted_tick", load(gpu.submitted_tick)},
          {"submitted_s_ago", ago(gpu.submitted_ns)},
          {"completed_tick", load(gpu.completed_tick)},
          {"completed_s_ago", ago(gpu.completed_ns)},
          {"recent_submits", std::move(submits)}}},
        {"display",
         {{"presents", load(gpu.presents)}, {"last_present_s_ago", ago(gpu.present_ns)}}},
        {"gpu_thread",
         {{"commands_queued", load(gpu.commands_queued)},
          {"last_queued_s_ago", ago(gpu.command_queued_ns)},
          {"commands_done", load(gpu.commands_done)},
          {"last_done_s_ago", ago(gpu.command_done_ns)}}},
        {"working_now", std::move(working)},
        {"pipeline_builds",
         {{"finished", builds.finished},
          {"total_ms", static_cast<u64>(builds.total_ms)},
          {"recent", BuildList(builds.recent, now_ns)},
          {"slowest", BuildList(builds.slowest, now_ns)}}},
        {"audio_and_video", std::move(meters)},
    };
}

std::string EventsReport(s64 now_ns) {
    std::string text;
    for (const Activity::Event& event : Activity::Events()) {
        const std::time_t time = std::chrono::system_clock::to_time_t(event.time);
        text += fmt::format("{:%Y-%m-%dT%H:%M:%S}Z ({:.1f} s before the report): {}\n",
                            fmt::gmtime(time), static_cast<double>(now_ns - event.ns) / 1e9,
                            event.text);
    }
    return text;
}

json HostMemoryReport() {
    const Common::ProcessMemoryUsage usage = Common::GetProcessMemoryUsage();
    const auto available = Common::GetAvailablePhysicalMemory();
    const auto commit_room = Common::GetProcessCommitRoom();
    return {
        {"process",
         {{"commit_mib", usage.commit >> 20},
          {"resident_mib", usage.working_set >> 20},
          {"private_resident_mib", usage.private_working_set >> 20},
          {"page_faults", Common::GetProcessPageFaults()}}},
        {"host",
         {{"ram_mib", Common::GetMemInfo().TotalPhysicalMemory >> 20},
          {"swap_mib", Common::GetMemInfo().TotalSwapMemory >> 20},
          {"available_mib", available ? json(*available >> 20) : json{}},
          {"commit_mib", usage.system_commit >> 20},
          {"commit_limit_mib", usage.system_commit_limit >> 20},
          {"commit_room_mib", commit_room ? json(*commit_room >> 20) : json{}}}},
    };
}

std::string GuestThreadsReport(System& system, const std::function<void(std::string)>& early) {
    Kernel::KernelCore& kernel = system.Kernel();
    system.RegisterHostThread();

    std::string text = "Guest threads. A thread that is on a core now shows where it was when it "
                       "last left one.\n";
    auto processes = kernel.GetProcessList();
    std::vector<std::pair<Kernel::KProcess*, std::vector<GuestThread>>> groups;
    for (auto& entry : processes) {
        Kernel::KProcess* const process = entry.GetPointerUnsafe();
        if (process == nullptr) {
            continue;
        }
        auto& [owner, threads] = groups.emplace_back(process, std::vector<GuestThread>{});
        Kernel::KScopedLightLock list_lock{process->GetListLock()};
        for (Kernel::KThread& thread : process->GetThreadList()) {
            if (thread.Open(kernel)) {
                threads.push_back({.thread = &thread});
            }
        }
    }
    {
        Kernel::KScopedSchedulerLock scheduler_lock{kernel};
        ObjectIds object_ids;
        for (auto& [process, threads] : groups) {
            for (GuestThread& guest : threads) {
                const Kernel::KThread& thread = *guest.thread;
                guest.id = thread.GetThreadId();
                guest.priority = thread.GetPriority();
                guest.core = thread.GetActiveCore();
                guest.state = GetThreadState(&thread);
                for (size_t core = 0; core < Core::Hardware::NUM_CPU_CORES; ++core) {
                    guest.running |= kernel.Scheduler(core).GetSchedulerCurrentThread() == &thread;
                }
                if (thread.IsWaitingForConditionVariable()) {
                    guest.wait_key = thread.GetConditionVariableKey();
                }
                if (const Kernel::KThread* const holder = thread.GetLockOwner(kernel)) {
                    guest.lock_owner = holder->GetThreadId();
                    guest.wait_address = GetInteger(thread.GetAddressKey());
                }
                guest.objects = WaitObjects(kernel, thread, object_ids);
            }
        }
    }
    const auto process_line = [](const Kernel::KProcess& process) {
        return fmt::format("\nprocess {} \"{}\" {:016X}\n", process.GetProcessId(),
                           process.GetName(), process.GetProgramId());
    };
    std::string without_stacks = text;
    for (const auto& [process, threads] : groups) {
        without_stacks += process_line(*process);
        for (const GuestThread& guest : threads) {
            without_stacks += Describe(guest) + '\n' + DescribeWait(guest);
        }
    }
    early(std::move(without_stacks));

    for (const auto& [process, threads] : groups) {
        text += process_line(*process);
        std::vector<const Kernel::KThread*> pointers;
        for (const GuestThread& guest : threads) {
            pointers.push_back(guest.thread);
        }
        const auto backtraces = GetBacktraces(process, pointers);
        for (size_t i = 0; i < threads.size(); ++i) {
            text += fmt::format("{} \"{}\"\n", Describe(threads[i]),
                                GetThreadName(threads[i].thread).value_or(""));
            text += DescribeWait(threads[i]);
            for (size_t frame = 0; frame < backtraces[i].size() && frame < 32; ++frame) {
                const BacktraceEntry& entry = backtraces[i][frame];
                text += fmt::format("    #{} {}+{:#x}{}{}\n", frame, entry.module, entry.offset,
                                    entry.name.empty() ? "" : " ", entry.name.substr(0, 160));
            }
            threads[i].thread->Close(kernel);
        }
    }
    return text;
}

} // namespace Core::Nx2Debug
