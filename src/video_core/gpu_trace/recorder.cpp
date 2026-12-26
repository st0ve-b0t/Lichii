// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <chrono>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_set>
#include <vector>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "common/logging.h"
#include "common/nx2_activity.h"
#include "common/scm_rev.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/device_memory.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/framebuffer_layout.h"
#include "core/hle/service/nvdrv/nvdata.h"
#include "video_core/control/channel_state.h"
#include "video_core/dma_pusher.h"
#include "video_core/framebuffer_config.h"
#include "video_core/gpu.h"
#include "video_core/gpu_split.h"
#include "video_core/gpu_trace/guest_order.h"
#include "video_core/gpu_trace/recorder.h"
#include "video_core/gpu_trace/state.h"
#include "video_core/gpu_trace/trace_file.h"
#include "video_core/gpu_trace/written_words.h"
#include "video_core/host1x/host1x.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/renderer_base.h"

namespace VideoCommon::GpuTrace {
namespace {
using Clock = std::chrono::steady_clock;

struct PendingPresent {
    std::vector<PresentLayer> layers;
    std::vector<PresentFence> fences;
};

/// Guest order: what guest threads and the thread that queues commands use. Apart from the
/// recorder's mutex, which the GPU thread holds while it takes the snapshot.
struct Picture {
    PictureRecord header;
    std::vector<u8> pixels;
};

struct GuestSide {
    std::atomic<bool> on{false};
    GuestOrder order;
    std::mutex mutex; ///< Guards the rest
    std::vector<PendingPresent> presents;
    /// Before the recording: when presents came.
    std::vector<Clock::time_point> measured;
    u32 presents_seen{};
    /// Taken, and not written yet.
    std::shared_ptr<Picture> picture;
    std::array<u32, Tegra::Host1x::SyncpointManager::NUM_MAX_SYNCPOINTS> syncpoints{};
};

struct Recorder {
    /// Guards everything below but the written words and the guest side, and the writer.
    std::mutex mutex;
    RecordOptions options;
    bool stop = false;
    Core::System* system = nullptr;
    std::unique_ptr<Writer> writer;
    Clock::time_point start;
    u32 presents = 0;
    std::vector<PendingPresent> pending_presents;
    std::unordered_set<size_t> address_spaces;
    std::unordered_set<s32> channels;
    /// Device pages whose SMMU mapping and content are in the trace.
    std::unordered_set<u64> device_pages;
    /// Physical pages whose content is in the trace.
    std::vector<bool> physical_pages;
    /// Device ranges the recording holds a cached-page reference on, so that every CPU write to
    /// them reaches NoteCpuWrite.
    std::vector<std::pair<DAddr, u64>> cached;
    std::string last_trace;
    std::string last_error;
    Clock::time_point last_file_check;
    Clock::time_point asked; ///< Guest order: since when the frame time is measured
    u64 next_space_check = 0;

    const u8* backing = nullptr;
    size_t backing_size = 0;
    /// What the CPU wrote to pages in the trace. Kept after a recording ended: a guest thread may
    /// still be noting a store.
    std::atomic<WrittenWords*> written{nullptr};
    std::vector<std::unique_ptr<WrittenWords>> written_storage;
    GuestSide guest;
};

Recorder& Get() {
    static Recorder recorder;
    return recorder;
}

std::span<const u8> Bytes(const auto& value) {
    return {reinterpret_cast<const u8*>(&value), sizeof(value)};
}

template <typename T>
std::span<const u8> ArrayBytes(std::span<const T> values) {
    return {reinterpret_cast<const u8*>(values.data()), values.size_bytes()};
}

PresentLayer ToLayer(const Tegra::FramebufferConfig& config) {
    PresentLayer layer{};
    layer.address = config.address;
    layer.offset = config.offset;
    layer.width = config.width;
    layer.height = config.height;
    layer.stride = config.stride;
    layer.pixel_format = static_cast<u32>(config.pixel_format);
    layer.transform_flags = static_cast<u32>(config.transform_flags);
    layer.crop_left = config.crop_rect.left;
    layer.crop_top = config.crop_rect.top;
    layer.crop_right = config.crop_rect.right;
    layer.crop_bottom = config.crop_rect.bottom;
    layer.blending = static_cast<u32>(config.blending);
    layer.native_tiling = config.native_tiling ? 1 : 0;
    layer.layer_stack_mask = config.layer_stack_mask;
    layer.color_space = static_cast<u32>(config.color_space);
    layer.linear_unit_luminance = config.linear_unit_luminance;
    return layer;
}

PendingPresent ToPending(std::span<const Tegra::FramebufferConfig> layers,
                         std::span<const Service::Nvidia::NvFence> fences) {
    PendingPresent present;
    for (const auto& layer : layers) {
        present.layers.push_back(ToLayer(layer));
    }
    for (const auto& fence : fences) {
        present.fences.push_back({fence.id, fence.value});
    }
    return present;
}

u64 SinceStart(const Recorder& r) {
    return static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - r.start).count());
}

bool IsZero(std::span<const u8> bytes) {
    return std::ranges::all_of(bytes, [](u8 byte) { return byte == 0; });
}

/// The SMMU runs behind [device, device + size) not in the trace yet.
std::vector<SmmuMapRecord> NewDeviceRuns(Recorder& r, DAddr device, u64 size) {
    auto& smmu = r.system->Host1x().MemoryManager();
    std::vector<SmmuMapRecord> runs;
    const u64 end = device + size;
    for (u64 page = device & ~(PageSize - 1); page < end; page += PageSize) {
        if (!r.device_pages.insert(page >> PageBits).second) {
            continue;
        }
        const u64 physical = smmu.GetPhysicalRawAddressFromDAddr(page);
        if (physical == 0) {
            continue;
        }
        if (!runs.empty() && runs.back().device_address + runs.back().size == page &&
            runs.back().physical_address + runs.back().size == physical) {
            runs.back().size += PageSize;
        } else {
            runs.push_back({page, physical, PageSize});
        }
    }
    return runs;
}

/// Holds cached-page references on the runs and returns the physical pages that are new to the
/// trace. A CPU write that lands while they are copied is recorded again with the next writes.
std::vector<u64> TrackRuns(Recorder& r, std::span<const SmmuMapRecord> runs) {
    auto& smmu = r.system->Host1x().MemoryManager();
    for (const SmmuMapRecord& run : runs) {
        smmu.UpdatePagesCachedCount(run.device_address, run.size, 1);
        r.cached.emplace_back(run.device_address, run.size);
    }
    std::vector<u64> pages;
    for (const SmmuMapRecord& run : runs) {
        for (u64 offset = 0; offset < run.size; offset += PageSize) {
            const u64 physical = run.physical_address + offset;
            const u64 page = physical >> PageBits;
            if (physical + PageSize > r.backing_size || r.physical_pages[page]) {
                continue;
            }
            r.physical_pages[page] = true;
            r.written.load(std::memory_order_relaxed)->Track(page);
            pages.push_back(page);
        }
    }
    return pages;
}

/// Writes a record at this point of the stream: in guest order, with the command that runs now.
void Emit(Recorder& r, RecordType type, std::span<const std::span<const u8>> parts) {
    if (r.options.guest_order) {
        const u64 running =
            Common::Nx2Activity::g_gpu.commands_done.load(std::memory_order_acquire) + 1;
        r.guest.order.AddTo(running, MakeRecord(type, parts));
    } else {
        r.writer->Write(type, parts);
    }
}

template <typename T>
void EmitPod(Recorder& r, RecordType type, const T& record) {
    const std::array parts{Bytes(record)};
    Emit(r, type, parts);
}

/// A Writes record of guest memory as it is now.
Record WritesOf(const Recorder& r, std::span<const WrittenRange> ranges) {
    u64 words = 0;
    for (const WrittenRange& range : ranges) {
        words += range.words;
    }
    const WritesRecord header{static_cast<u32>(ranges.size()), static_cast<u32>(words)};
    std::vector<std::span<const u8>> parts{Bytes(header), ArrayBytes(ranges)};
    parts.reserve(ranges.size() + 2);
    for (const WrittenRange& range : ranges) {
        parts.emplace_back(r.backing + u64{range.word} * sizeof(u32),
                           u64{range.words} * sizeof(u32));
    }
    return MakeRecord(RecordType::Writes, parts);
}

/// Maps made after the snapshot: the SMMU runs and what their pages hold.
void EmitRuns(Recorder& r, std::span<const SmmuMapRecord> runs) {
    const std::vector<u64> pages = TrackRuns(r, runs);
    for (const SmmuMapRecord& run : runs) {
        EmitPod(r, RecordType::SmmuMap, run);
    }
    std::vector<WrittenRange> ranges;
    for (const u64 page : pages) {
        if (!IsZero({r.backing + (page << PageBits), PageSize})) {
            ranges.push_back({static_cast<u32>(page * WrittenWords::WordsPerPage),
                              static_cast<u32>(WrittenWords::WordsPerPage)});
        }
    }
    if (!ranges.empty()) {
        const Record record = WritesOf(r, ranges);
        const std::array parts{std::span<const u8>{record.payload}};
        Emit(r, record.type, parts);
    }
}

GmmuMapRecord ToRecord(const Tegra::MemoryManager& manager, const MapLog::Entry& entry) {
    return {static_cast<u32>(manager.GetID()),
            entry.kind,
            entry.gpu_address,
            entry.device_address,
            entry.end - entry.gpu_address,
            static_cast<u8>(entry.big_pages ? 1 : 0),
            static_cast<u8>(entry.sparse ? 1 : 0)};
}

void WriteGmmuMap(Recorder& r, const Tegra::MemoryManager& manager, const MapLog::Entry& entry) {
    r.writer->WritePod(RecordType::GmmuMap, ToRecord(manager, entry));
}

/// The CPU writes since the last call, as they are now: only the words written, so GPU results
/// next to them stay the replay's own.
std::optional<Record> TakeWrites(Recorder& r) {
    WrittenWords* const written = r.written.load(std::memory_order_acquire);
    if (written == nullptr || written->Empty()) {
        return std::nullopt;
    }
    const auto ranges = written->Take();
    if (ranges.empty()) {
        return std::nullopt;
    }
    return WritesOf(r, ranges);
}

Record SubmitOf(const Tegra::CommandList& list, s32 channel) {
    if (list.copy_job != 0) {
        Tegra::DmaPusher::WaitForSnapshotCopies();
    }
    std::vector<u64> entries;
    entries.reserve(list.command_lists.size());
    for (const auto& entry : list.command_lists) {
        entries.push_back(entry.raw);
    }
    std::vector<u32> prefetch;
    prefetch.reserve(list.prefetch_command_list.size());
    for (const auto& word : list.prefetch_command_list) {
        prefetch.push_back(word.argument);
    }
    const std::span<const u32> words{reinterpret_cast<const u32*>(list.submitted_words.data()),
                                     list.submitted_words.size()};
    const SubmitRecord header{channel,
                              static_cast<u32>(entries.size()),
                              static_cast<u32>(prefetch.size()),
                              static_cast<u32>(list.submitted_offsets.size()),
                              words.size(),
                              static_cast<u32>(list.deferred_entries.size()),
                              static_cast<u32>(list.gate_values.size())};
    std::vector<GateValueRecord> gates;
    gates.reserve(list.gate_values.size());
    for (const auto& gate : list.gate_values) {
        gates.push_back({static_cast<u32>(gate.address), static_cast<u32>(gate.address >> 32),
                         gate.value});
    }
    const std::array<std::span<const u8>, 7> parts{
        Bytes(header),
        ArrayBytes(std::span<const u64>{entries}),
        ArrayBytes(std::span<const u32>{prefetch}),
        ArrayBytes(std::span<const u32>{list.submitted_offsets}),
        ArrayBytes(words),
        ArrayBytes(std::span<const u32>{list.deferred_entries}),
        ArrayBytes(std::span<const GateValueRecord>{gates})};
    return MakeRecord(RecordType::Submit, parts);
}

Record PresentOf(const Recorder& r, const PendingPresent& present) {
    const PresentRecord header{SinceStart(r), static_cast<u32>(present.layers.size()),
                               static_cast<u32>(present.fences.size())};
    const std::array<std::span<const u8>, 3> parts{
        Bytes(header), ArrayBytes(std::span<const PresentLayer>{present.layers}),
        ArrayBytes(std::span<const PresentFence>{present.fences})};
    return MakeRecord(RecordType::Present, parts);
}

void Write(Recorder& r, const Record& record) {
    r.writer->Write(record.type, std::span<const u8>{record.payload});
    if (record.type == RecordType::Present) {
        ++r.presents;
    }
}

void WritePresents(Recorder& r) {
    for (const PendingPresent& present : r.pending_presents) {
        Write(r, PresentOf(r, present));
    }
    r.pending_presents.clear();
}

/// Guest order: how far the GPU is, for what the guest does now.
Record MarkOf(Recorder& r) {
    const auto& syncpoints = r.system->Host1x().GetSyncpointManager();
    std::vector<PresentFence> moved;
    std::scoped_lock lock{r.guest.mutex};
    for (u32 id = 0; id < r.guest.syncpoints.size(); ++id) {
        const u32 value = syncpoints.GetGuestSyncpointValue(id);
        if (value != r.guest.syncpoints[id]) {
            r.guest.syncpoints[id] = value;
            moved.push_back({static_cast<s32>(id), value});
        }
    }
    const u64 done = Common::Nx2Activity::g_gpu.commands_done.load(std::memory_order_acquire);
    const GuestMarkRecord header{SinceStart(r), r.guest.order.SubmitsDone(done),
                                 static_cast<u32>(moved.size())};
    const std::array<std::span<const u8>, 2> parts{
        Bytes(header), ArrayBytes(std::span<const PresentFence>{moved})};
    return MakeRecord(RecordType::GuestMark, parts);
}

/// Guest order: the guest's writes so far come next, behind a mark.
void AddWrites(Recorder& r, bool always_mark) {
    auto writes = TakeWrites(r);
    if (writes || always_mark) {
        r.guest.order.AddEvent(MarkOf(r));
    }
    if (writes) {
        r.guest.order.AddEvent(std::move(*writes));
    }
}

/// Too little room for the rest of a recording, or a file as large as allowed. Asks the file system
/// every 64 MiB.
bool OutOfRoom(Recorder& r, std::string& reason) {
    constexpr u64 Reserve = u64{2} << 30;
    const u64 size = r.writer->BytesOut();
    if (r.options.max_bytes != 0 && size >= r.options.max_bytes) {
        reason = fmt::format("the file has its largest size ({} MiB)", r.options.max_bytes >> 20);
        return true;
    }
    if (size < r.next_space_check) {
        return false;
    }
    r.next_space_check = size + (u64{64} << 20);
    const u64 free = r.writer->FreeSpace();
    if (free != 0 && free < Reserve) {
        reason = fmt::format("only {} MiB are free on the disk", free >> 20);
        return true;
    }
    return false;
}

void Release(Recorder& r) {
    r.guest.on = false;
    g_recording = false;
    // Another recording gets its own: r.written stays readable for a thread in NoteCpuWrite.
    r.written = nullptr;
    r.guest.order.Clear();
    {
        std::scoped_lock lock{r.guest.mutex};
        r.guest.presents.clear();
        r.guest.measured.clear();
        r.guest.picture.reset();
        r.guest.presents_seen = 0;
    }
    r.next_space_check = 0;
    if (r.system != nullptr) {
        auto& smmu = r.system->Host1x().MemoryManager();
        for (const auto& [address, size] : r.cached) {
            smmu.UpdatePagesCachedCount(address, size, -1);
        }
    }
    r.cached.clear();
    r.writer.reset();
    r.pending_presents.clear();
    r.address_spaces.clear();
    r.channels.clear();
    r.device_pages.clear();
    r.physical_pages = {};
    r.presents = 0;
    r.stop = false;
    g_requested = false;
}

void Finish(Recorder& r) {
    const u64 bytes = r.writer->BytesIn();
    if (r.writer->Finish()) {
        r.last_trace = r.options.path.string();
        LOG_INFO(HW_GPU,
                 "GPU trace: DONE, wrote {} ({} presents in {:.1f} s, {} MiB, {} MiB before "
                 "compression). It holds game data: keep it on this computer",
                 r.last_trace, r.presents, static_cast<double>(SinceStart(r)) / 1e9,
                 r.writer->BytesOut() >> 20, bytes >> 20);
    } else {
        r.last_error = "writing " + r.options.path.string() + " failed, the file is deleted";
        LOG_ERROR(HW_GPU, "GPU trace: FAILED: {}", r.last_error);
    }
    Release(r);
    // A script waits for the line.
    Common::Log::Flush();
}

/// On the GPU thread at a command boundary with no suspended channel.
bool Snapshot(Recorder& r, Core::System& system) {
    if (Settings::IsNceEnabled()) {
        r.last_error = "GPU traces need the JIT CPU backend: NCE notes CPU writes before their store";
        return false;
    }
    auto& gpu = system.GPU();
    const auto channels = gpu.Channels();
    auto& split = GpuSplit::Get();
    if (split.Active()) {
        split.Drain();
    }
    for (const auto& channel : channels) {
        if (channel->initialized) {
            StateAccess::Settle(*channel);
        }
    }
    r.writer = std::make_unique<Writer>(r.options.path);
    if (!r.writer->IsOpen()) {
        r.last_error = "can't create " + r.options.path.string();
        return false;
    }
    r.system = &system;
    r.start = Clock::now();

    std::vector<Tegra::MemoryManager*> managers;
    u64 program_id = 0;
    for (const auto& channel : channels) {
        if (channel->initialized && channel->memory_manager != nullptr &&
            r.address_spaces.insert(channel->memory_manager->GetID()).second) {
            managers.push_back(channel->memory_manager);
        }
        if (channel->initialized) {
            program_id = channel->program_id;
        }
    }
    // The renderer's settings, for a replay that is timed. No text ones: those can be paths.
    nlohmann::json settings = nlohmann::json::object();
    for (const auto category :
         {Settings::Category::Renderer, Settings::Category::RendererAdvanced,
          Settings::Category::RendererHacks, Settings::Category::RendererExtensions}) {
        for (const auto* const setting : Settings::values.linkage.by_category[category]) {
            if (setting->TypeId() != "string") {
                settings[setting->GetLabel()] = setting->ToString();
            }
        }
    }
    double measured_ms = 0.0;
    size_t measured_frames = 0;
    {
        std::scoped_lock lock{r.guest.mutex};
        if (const auto& times = r.guest.measured; times.size() > 30) {
            measured_frames = times.size() - 1;
            measured_ms =
                std::chrono::duration<double, std::milli>(times.back() - times.front()).count() /
                static_cast<double>(measured_frames);
        }
    }
    // What the picture is scaled to for the screen.
    const auto& layout = gpu.Renderer().GetRenderWindow().GetFramebufferLayout();
    const nlohmann::json config{
        {"build", std::string{Common::g_build_fullname}},
        {"program_id", fmt::format("{:016X}", program_id)},
        {"switch2", Tegra::g_nx2_ampere.load()},
        {"memory_layout", static_cast<u32>(Settings::values.memory_layout_mode.GetValue())},
        {"width", layout.width != 0 ? layout.width : 1920},
        {"height", layout.height != 0 ? layout.height : 1080},
        {"presents", r.options.presents},
        {"guest_order", r.options.guest_order},
        {"settings", settings},
        {"game_frame_ms", measured_ms},
        {"game_frames", measured_frames},
    };
    const std::string text = config.dump();
    r.writer->Write(RecordType::Config, {reinterpret_cast<const u8*>(text.data()), text.size()});

    std::vector<SmmuMapRecord> runs;
    for (Tegra::MemoryManager* manager : managers) {
        r.writer->WritePod(RecordType::AddressSpace, StateAccess::AddressSpace(*manager));
        for (const MapLog::Entry& entry : StateAccess::Maps(*manager)) {
            WriteGmmuMap(r, *manager, entry);
            if (!entry.sparse) {
                auto more = NewDeviceRuns(r, entry.device_address, entry.end - entry.gpu_address);
                runs.insert(runs.end(), more.begin(), more.end());
            }
        }
    }
    // GPU-written data the caches hold goes to guest memory first, so the copy below has it.
    split.Run([&] {
        auto* const rasterizer = gpu.Renderer().ReadRasterizer();
        for (const SmmuMapRecord& run : runs) {
            rasterizer->FlushRegion(run.device_address, run.size);
        }
        if (r.options.guest_order) {
            // Releases that wait for the host GPU have landed: nothing makes them in a replay.
            rasterizer->ReleaseFences(true);
            // GPURender may have got that wait as a packet: until it played it.
            split.LendRender([] {});
        }
    });
    if (r.options.guest_order) {
        split.Drain();
    }
    {
        auto& memory = system.DeviceMemory().buffer;
        r.backing = memory.BackingBasePointer();
        r.backing_size = memory.BackingSize();
        r.written_storage.push_back(std::make_unique<WrittenWords>(r.backing_size));
        r.written = r.written_storage.back().get();
    }
    r.physical_pages.assign(r.backing_size >> PageBits, false);
    if (r.options.guest_order) {
        r.guest.order.Clear();
        {
            // One that a recording before this asked for may have come after its end.
            std::scoped_lock lock{r.guest.mutex};
            r.guest.picture.reset();
            r.guest.presents_seen = 0;
        }
        for (u32 id = 0; id < r.guest.syncpoints.size(); ++id) {
            r.guest.syncpoints[id] =
                system.Host1x().GetSyncpointManager().GetGuestSyncpointValue(id);
        }
        r.guest.on = true;
    }
    g_recording = true;
    for (const u64 page : TrackRuns(r, runs)) {
        const std::span<const u8> bytes{r.backing + (page << PageBits), PageSize};
        if (!IsZero(bytes)) {
            r.writer->WriteMemory(page << PageBits, bytes);
        }
        if (!r.writer->IsOpen()) {
            r.last_error = "writing the file failed";
            return false;
        }
        if (std::string reason; OutOfRoom(r, reason)) {
            r.last_error = reason + " in the middle of the snapshot";
            return false;
        }
    }
    for (const SmmuMapRecord& run : runs) {
        r.writer->WritePod(RecordType::SmmuMap, run);
    }

    Tegra::Control::ChannelState* any_channel = nullptr;
    for (const auto& channel : channels) {
        if (!channel->initialized || channel->memory_manager == nullptr) {
            continue;
        }
        r.writer->WritePod(RecordType::Channel,
                           ChannelRecord{channel->bind_id,
                                         static_cast<u32>(channel->memory_manager->GetID()),
                                         channel->program_id});
        r.channels.insert(channel->bind_id);
        StateAccess::CaptureChannel(*r.writer, *channel);
        any_channel = channel.get();
    }
    StateAccess::CaptureGlobals(*r.writer, any_channel, system.Host1x().GetSyncpointManager());
    r.writer->Write(RecordType::SnapshotEnd, std::span<const u8>{});
    LOG_INFO(HW_GPU, "GPU trace: recording {} presents to {}", r.options.presents,
             r.options.path.string());
    return true;
}

void CheckFileTrigger(Recorder& r) {
    const auto now = Clock::now();
    if (now - r.last_file_check < std::chrono::seconds{1}) {
        return;
    }
    r.last_file_check = now;
    const std::filesystem::path directory{std::getenv("EDEN_NX2_GPU_TRACE")};
    std::error_code error;
    if (!std::filesystem::remove(directory / "record.now", error)) {
        return;
    }
    RecordOptions options;
    options.path = directory / fmt::format("trace-{}.lxtrace",
                                           std::chrono::duration_cast<std::chrono::seconds>(
                                               std::chrono::system_clock::now().time_since_epoch())
                                               .count());
    if (const char* presents = std::getenv("EDEN_NX2_GPU_TRACE_PRESENTS")) {
        options.presents = std::max(1u, static_cast<u32>(std::strtoul(presents, nullptr, 10)));
    }
    if (const char* megabytes = std::getenv("EDEN_NX2_GPU_TRACE_MAX_MB")) {
        options.max_bytes = std::strtoull(megabytes, nullptr, 10) << 20;
    }
    const char* const guest_order = std::getenv("EDEN_NX2_GPU_TRACE_GUEST_ORDER");
    options.guest_order = guest_order != nullptr && guest_order[0] == '1';
    if (options.guest_order) {
        options.measured_presents = 200;
        options.picture = std::min(20u, options.presents / 2);
    }
    r.options = options;
    r.stop = false;
    r.last_error.clear();
    r.asked = now;
    g_requested = true;
}

/// Guest order: takes this present's picture, as shown on the way to the screen.
void TakePicture(Recorder& r, const PendingPresent& present) {
    u32 width = 0;
    u32 height = 0;
    for (const PresentLayer& layer : present.layers) {
        const auto extent = [](s32 low, s32 high, u32 whole) {
            return high > low ? static_cast<u32>(high - low) : whole;
        };
        width = std::max(width, extent(layer.crop_left, layer.crop_right, layer.width));
        height = std::max(height, extent(layer.crop_top, layer.crop_bottom, layer.height));
    }
    auto& renderer = r.system->GPU().Renderer();
    if (width == 0 || height == 0 || renderer.IsScreenshotPending()) {
        return;
    }
    auto picture = std::make_shared<Picture>();
    picture->header = {*r.options.picture, width, height};
    picture->pixels.resize(size_t{width} * height * 4);
    renderer.RequestScreenshot(
        picture->pixels.data(),
        [&r, picture](bool) {
            std::scoped_lock lock{r.guest.mutex};
            r.guest.picture = picture;
        },
        Layout::DefaultFrameLayout(width, height));
}
} // Anonymous namespace

bool RequestRecording(const RecordOptions& options, std::string& error) {
    auto& r = Get();
    std::scoped_lock lock{r.mutex};
    if (g_requested) {
        error = "a GPU trace is already being recorded";
        return false;
    }
    if (options.path.empty() || options.presents == 0) {
        error = "a GPU trace needs a path and at least one present";
        return false;
    }
    r.options = options;
    r.stop = false;
    r.last_error.clear();
    r.asked = Clock::now();
    g_requested = true;
    return true;
}

void StopRecording() {
    auto& r = Get();
    std::scoped_lock lock{r.mutex};
    if (g_requested) {
        r.stop = true;
    }
}

RecorderStatus GetRecorderStatus() {
    auto& r = Get();
    std::scoped_lock lock{r.mutex};
    return {
        .requested = g_requested,
        .recording = g_recording,
        .presents = r.presents,
        .presents_wanted = r.options.presents,
        .bytes = r.writer ? r.writer->BytesIn() : 0,
        .path = r.options.path.string(),
        .last_trace = r.last_trace,
        .last_error = r.last_error,
    };
}

void NoteCpuWrite(const u8* pointer, size_t size) {
    if (!g_recording.load(std::memory_order_relaxed)) {
        return;
    }
    auto& r = Get();
    WrittenWords* const written = r.written.load(std::memory_order_acquire);
    if (written == nullptr || pointer < r.backing || pointer >= r.backing + r.backing_size) {
        return;
    }
    written->Note(static_cast<u64>(pointer - r.backing), size);
}

void NoteDeviceWrite(DAddr address, u64 size) {
    if (!g_recording.load(std::memory_order_relaxed) || size == 0) {
        return;
    }
    auto& r = Get();
    Core::System* const system = r.system;
    if (system == nullptr) {
        return;
    }
    auto& smmu = system->Host1x().MemoryManager();
    const u64 end = address + size;
    for (u64 page = address & ~(PageSize - 1); page < end; page += PageSize) {
        const u64 physical = smmu.GetPhysicalRawAddressFromDAddr(page);
        if (physical == 0) {
            continue;
        }
        const u64 begin = std::max<u64>(address, page);
        const u64 stop = std::min(end, page + PageSize);
        NoteCpuWrite(r.backing + physical + (begin - page), stop - begin);
    }
}

void OnGpuShutdown() {
    auto& r = Get();
    std::scoped_lock lock{r.mutex};
    if (r.writer) {
        LOG_INFO(HW_GPU, "GPU trace: the GPU stopped, ending the recording");
        Finish(r);
    } else if (g_requested) {
        Release(r);
    }
}

void NoteGmmuMap(const Tegra::MemoryManager& memory_manager, const MapLog::Entry& entry) {
    if (!g_recording.load(std::memory_order_relaxed)) {
        return;
    }
    auto& r = Get();
    std::scoped_lock lock{r.mutex};
    if (!r.writer || !r.address_spaces.contains(memory_manager.GetID())) {
        return;
    }
    if (!entry.sparse) {
        EmitRuns(r, NewDeviceRuns(r, entry.device_address, entry.end - entry.gpu_address));
    }
    EmitPod(r, RecordType::GmmuMap, ToRecord(memory_manager, entry));
}

void NoteGmmuUnmap(const Tegra::MemoryManager& memory_manager, GPUVAddr gpu_address, u64 size) {
    if (!g_recording.load(std::memory_order_relaxed)) {
        return;
    }
    auto& r = Get();
    std::scoped_lock lock{r.mutex};
    if (!r.writer || !r.address_spaces.contains(memory_manager.GetID())) {
        return;
    }
    EmitPod(r, RecordType::GmmuUnmap,
            GmmuUnmapRecord{static_cast<u32>(memory_manager.GetID()), 0, gpu_address, size});
}

void NoteQueued(u64 fence, const Tegra::CommandList* submit, s32 channel, bool tick) {
    auto& r = Get();
    if (!g_recording.load(std::memory_order_acquire) || !r.guest.on) {
        return;
    }
    AddWrites(r, submit != nullptr);
    GuestOrder::Records records;
    if (submit != nullptr) {
        records.push_back(SubmitOf(*submit, channel));
    } else if (tick) {
        std::vector<PendingPresent> presents;
        {
            std::scoped_lock lock{r.guest.mutex};
            presents.swap(r.guest.presents);
        }
        for (const PendingPresent& present : presents) {
            records.push_back(MarkOf(r));
            records.push_back(PresentOf(r, present));
        }
    }
    r.guest.order.Queue(fence, std::move(records), submit != nullptr);
}

void NoteGuestWaitBegins() {
    auto& r = Get();
    if (!g_recording.load(std::memory_order_acquire) || !r.guest.on) {
        return;
    }
    AddWrites(r, false);
}

void NoteGuestWaited(u32 syncpoint, u32 value) {
    auto& r = Get();
    if (!g_recording.load(std::memory_order_acquire) || !r.guest.on) {
        return;
    }
    const GuestWaitRecord record{SinceStart(r), syncpoint, value};
    const std::array parts{Bytes(record)};
    r.guest.order.AddEvent(MakeRecord(RecordType::GuestWait, parts));
}

void NoteGuestRead(DAddr address, u64 size) {
    auto& r = Get();
    if (!g_recording.load(std::memory_order_acquire) || !r.guest.on) {
        return;
    }
    NoteGuestWaitBegins();
    const GuestReadRecord record{SinceStart(r), address, size};
    const std::array parts{Bytes(record)};
    r.guest.order.AddEvent(MakeRecord(RecordType::GuestRead, parts));
}

void NotePresent(std::span<const Tegra::FramebufferConfig> layers,
                 std::span<const Service::Nvidia::NvFence> fences) {
    if (!g_requested.load(std::memory_order_relaxed)) {
        return;
    }
    auto& r = Get();
    if (!g_recording.load(std::memory_order_acquire)) {
        // An empty composite shows nothing new.
        if (!layers.empty()) {
            std::scoped_lock lock{r.guest.mutex};
            r.guest.measured.push_back(Clock::now());
        }
        return;
    }
    PendingPresent present = ToPending(layers, fences);
    if (r.guest.on) {
        if (!present.layers.empty() && r.options.picture == r.guest.presents_seen++) {
            TakePicture(r, present);
        }
        std::scoped_lock lock{r.guest.mutex};
        r.guest.presents.push_back(std::move(present));
        return;
    }
    std::scoped_lock lock{r.mutex};
    if (r.writer) {
        r.pending_presents.push_back(std::move(present));
    }
}

void OnCommand(Core::System& system, bool channels_pending, const Tegra::CommandList* submit,
               s32 channel, bool tick, u64 fence) {
    auto& r = Get();
    std::scoped_lock lock{r.mutex};
    if (!r.writer) {
        if (g_file_trigger && tick && !g_requested) {
            CheckFileTrigger(r);
        }
        if (!g_requested) {
            return;
        }
        if (r.stop) {
            Release(r);
            return;
        }
        if (r.options.guest_order && r.options.measured_presents != 0 &&
            Clock::now() - r.asked < std::chrono::seconds{20}) {
            std::scoped_lock measured_lock{r.guest.mutex};
            if (r.guest.measured.size() <= r.options.measured_presents) {
                return;
            }
        }
        if (channels_pending) {
            return;
        }
        if (!Snapshot(r, system)) {
            LOG_ERROR(HW_GPU, "GPU trace: FAILED: {}", r.last_error);
            Release(r);
            Common::Log::Flush();
            return;
        }
    }
    const auto unknown_channel = [&r](s32 id) {
        if (r.channels.contains(id)) {
            return false;
        }
        LOG_WARNING(HW_GPU, "GPU trace: channel {} began after the snapshot, ending the recording",
                    id);
        return true;
    };
    if (r.options.guest_order) {
        std::shared_ptr<Picture> picture;
        {
            std::scoped_lock picture_lock{r.guest.mutex};
            picture = std::exchange(r.guest.picture, nullptr);
        }
        if (picture) {
            const std::array parts{Bytes(picture->header), std::span<const u8>{picture->pixels}};
            r.writer->Write(RecordType::Picture, parts);
        }
        if (!r.guest.order.Known(fence)) {
            // Queued before the snapshot, or while it was made and before the guest side was on.
            GuestOrder::Records records;
            if (submit != nullptr) {
                records.push_back(SubmitOf(*submit, channel));
            }
            r.guest.order.Late(fence, std::move(records), submit != nullptr);
        }
        const u64 done = Common::Nx2Activity::g_gpu.commands_done.load(std::memory_order_acquire);
        for (const Record& record : r.guest.order.Take(done)) {
            if ((record.type == RecordType::Submit &&
                 unknown_channel(record.As<SubmitRecord>().channel)) ||
                r.presents >= r.options.presents) {
                Finish(r);
                return;
            }
            Write(r, record);
        }
    } else {
        if (submit != nullptr && unknown_channel(channel)) {
            WritePresents(r);
            Finish(r);
            return;
        }
        if (const auto writes = TakeWrites(r)) {
            Write(r, *writes);
        }
        if (submit != nullptr) {
            Write(r, SubmitOf(*submit, channel));
        }
        if (tick) {
            WritePresents(r);
        }
    }
    std::string reason;
    const bool full = OutOfRoom(r, reason);
    if (full) {
        LOG_WARNING(HW_GPU, "GPU trace: {}, ending after {} presents", reason, r.presents);
    }
    if (r.stop || full || r.presents >= r.options.presents || !r.writer->IsOpen()) {
        Finish(r);
    }
}

} // namespace VideoCommon::GpuTrace
