// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <fstream>
#include <future>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "common/logging.h"
#include "common/nx2_activity.h"
#include "common/settings.h"
#include "common/stb.h"
#include "core/core.h"
#include "core/device_memory.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/framebuffer_layout.h"
#include "core/frontend/graphics_context.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/service/nvdrv/devices/nx2_stub_device.h"
#include "video_core/control/channel_state.h"
#include "video_core/framebuffer_config.h"
#include "video_core/gpu.h"
#include "video_core/gpu_trace/read_ahead.h"
#include "video_core/gpu_trace/recorder.h"
#include "video_core/gpu_trace/replay.h"
#include "video_core/gpu_trace/state.h"
#include "video_core/gpu_trace/thread_times.h"
#include "video_core/gpu_trace/trace_file.h"
#include "video_core/host1x/host1x.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/renderer_base.h"
#include "video_core/renderer_vulkan/ab_switches.h"

namespace VideoCommon::GpuTrace {
namespace {
using Clock = std::chrono::steady_clock;

class HeadlessContext final : public Core::Frontend::GraphicsContext {};

class HeadlessWindow final : public Core::Frontend::EmuWindow {
public:
    HeadlessWindow(u32 width, u32 height) {
        window_info.type = Core::Frontend::WindowSystemType::Headless;
        UpdateCurrentFramebufferLayout(width, height);
    }

    std::unique_ptr<Core::Frontend::GraphicsContext> CreateSharedContext() const override {
        return std::make_unique<HeadlessContext>();
    }

    bool IsShown() const override {
        return true;
    }
};

struct HashKey {
    size_t operator()(const Hash& hash) const noexcept {
        return static_cast<size_t>(hash[0] ^ (hash[1] * 0x9E3779B97F4A7C15ULL));
    }
};

std::string HashString(const Hash& hash) {
    return fmt::format("{:016x}{:016x}", hash[1], hash[0]);
}

template <typename T>
std::span<const T> Array(const Record& record, size_t& offset, size_t count) {
    if (record.payload.size() < offset + count * sizeof(T)) {
        return {};
    }
    const std::span<const T> result{reinterpret_cast<const T*>(record.payload.data() + offset),
                                    count};
    offset += count * sizeof(T);
    return result;
}

Tegra::FramebufferConfig ToConfig(const PresentLayer& layer) {
    Tegra::FramebufferConfig config{};
    config.address = layer.address;
    config.offset = layer.offset;
    config.width = layer.width;
    config.height = layer.height;
    config.stride = layer.stride;
    config.pixel_format = static_cast<Service::android::PixelFormat>(layer.pixel_format);
    config.transform_flags =
        static_cast<Service::android::BufferTransformFlags>(layer.transform_flags);
    config.crop_rect = {layer.crop_left, layer.crop_top, layer.crop_right, layer.crop_bottom};
    config.blending = static_cast<Tegra::BlendMode>(layer.blending);
    config.native_tiling = layer.native_tiling != 0;
    config.layer_stack_mask = layer.layer_stack_mask;
    config.color_space = static_cast<Tegra::ColorSpace>(layer.color_space);
    config.linear_unit_luminance = static_cast<u16>(layer.linear_unit_luminance);
    return config;
}

constexpr std::array<std::pair<std::string_view, Pace>, 5> PaceNames{{
    {"ordered", Pace::Ordered},
    {"free", Pace::Free},
    {"guest", Pace::Guest},
    {"timed", Pace::Timed},
    {"strict", Pace::Strict},
}};

/// Sets renderer settings by their names. Not which renderer or device: those are this machine's.
void ApplySettings(const std::map<std::string, std::string>& wanted) {
    for (const auto category :
         {Settings::Category::Renderer, Settings::Category::RendererAdvanced,
          Settings::Category::RendererHacks, Settings::Category::RendererExtensions}) {
        for (auto* const setting : Settings::values.linkage.by_category[category]) {
            const auto it = wanted.find(setting->GetLabel());
            if (it == wanted.end() ||
                setting->Id() == Settings::values.renderer_backend.Id() ||
                setting->Id() == Settings::values.vulkan_device.Id()) {
                continue;
            }
            setting->LoadString(it->second);
        }
    }
}

/// The presents the renderer composited, told by whichever thread did it.
class Composited {
public:
    void Add() {
        {
            std::scoped_lock lock{mutex};
            times.push_back(Clock::now());
        }
        cv.notify_all();
    }

    [[nodiscard]] bool WaitFor(size_t count, std::chrono::seconds limit) {
        std::unique_lock lock{mutex};
        return cv.wait_for(lock, limit, [&] { return times.size() >= count; });
    }

    [[nodiscard]] size_t Count() const {
        std::scoped_lock lock{mutex};
        return times.size();
    }

    [[nodiscard]] std::vector<Clock::time_point> Times() const {
        std::scoped_lock lock{mutex};
        return times;
    }

private:
    mutable std::mutex mutex;
    std::condition_variable cv;
    std::vector<Clock::time_point> times;
};

/// A picture the renderer is asked for, until it is written.
struct Shot {
    u32 index;
    u32 width;
    u32 height;
    std::vector<u8> pixels;
    std::promise<void> captured;
    std::future<void> done = captured.get_future();
};

bool WritePicture(const std::filesystem::path& path, u32 width, u32 height,
                  std::span<const u8> pixels, std::string& error) {
    std::vector<u8> png;
    const auto append = [](void* context, void* data, int size) {
        auto& out = *static_cast<std::vector<u8>*>(context);
        const auto* bytes = static_cast<const u8*>(data);
        out.insert(out.end(), bytes, bytes + size);
    };
    std::ofstream file{path, std::ios::binary};
    if (stbi_write_png_to_func(append, &png, static_cast<int>(width), static_cast<int>(height), 4,
                               pixels.data(), static_cast<int>(width * 4)) == 0 ||
        !file.write(reinterpret_cast<const char*>(png.data()),
                    static_cast<std::streamsize>(png.size()))) {
        error = "can't write " + path.string();
        return false;
    }
    return true;
}

/// Which of the switches that count their work were on, and what they did.
nlohmann::json SwitchWork() {
    nlohmann::json result = nlohmann::json::object();
    for (const auto& each : Vulkan::ab_switches) {
        if (each.get().On()) {
            result[each.name] = each.work != nullptr ? nlohmann::json(each.work()) : nullptr;
        }
    }
    return result;
}

/// One replay: the trace's address spaces, channels and memory, brought up on a fresh System.
class Replayer {
public:
    Replayer(Core::System& system_, const ReplayOptions& options_)
        : system{system_}, options{options_},
          pace{options_.pace.value_or(options_.bench ? Pace::Guest : Pace::Ordered)},
          reader{options_.trace} {}

    ~Replayer() {
        Shutdown();
    }

    bool Run(std::string& error);

private:
    bool ReadSnapshot(std::string& error);
    bool InitializeSystem(std::string& error);
    bool ApplyStartMemory(const MemoryRecord& memory, std::string& error);
    bool BringUp(std::string& error);
    bool Stream(std::string& error);
    void Shutdown();

    bool ApplyBlob(const Record& record, std::string& error);
    const std::vector<u8>* FindBlob(const Hash& hash) const;
    void WriteMemory(u64 physical, std::span<const u8> bytes);
    bool Writes(Record&& record, std::string& error);
    void GuestMark(const Record& record);
    void GuestWait(const GuestWaitRecord& wait);
    void GuestRead(const GuestReadRecord& read);
    bool ReachSyncpoint(u32 id, u32 value);
    void KeepTime(u64 recorded_ns);
    void SetAnchor(u64 recorded_ns);
    bool FinishShot(std::string& error);
    bool ComparePicture(const Record& record, std::string& error);
    void Measure();
    nlohmann::json BenchSummary() const;
    void InvalidateDevice(u64 physical, u64 size);
    bool Submit(const Record& record, std::string& error);
    bool Present(const Record& record, std::string& error);
    Tegra::MemoryManager* AddressSpace(u32 id);
    void MapGmmu(const GmmuMapRecord& map);
    void MapGuestPages(const SmmuMapRecord& map);
    void MapSmmu(const SmmuMapRecord& map);

    Core::System& system;
    const ReplayOptions& options;
    Pace pace;
    Reader reader;

    nlohmann::json config;
    u64 program_id = 0;
    std::vector<AddressSpaceRecord> spaces;
    std::vector<GmmuMapRecord> gmmu_maps;
    std::vector<SmmuMapRecord> smmu_maps;
    std::vector<ChannelRecord> channel_records;
    std::vector<Record> states;
    /// The last blob record of a snapshot, and where each blob is in guest memory: they are not kept
    /// a second time.
    Hash start_blob{};
    std::vector<u8> start_bytes;
    std::unordered_map<Hash, std::pair<u64, u64>, HashKey> start_copies;
    std::unordered_map<Hash, std::shared_ptr<const std::vector<u8>>, HashKey> blobs;

    std::unique_ptr<HeadlessWindow> window;
    bool powered = false;
    /// Whether the GPU worker runs: only then can Shutdown wait for it to be idle. A bring-up
    /// that fails before it starts would wait forever for a worker that never ran.
    bool gpu_started = false;
    std::unique_ptr<Kernel::KProcess> process;
    Core::Asid asid{};
    std::unordered_map<u32, std::shared_ptr<Tegra::MemoryManager>> memory_managers;
    std::unordered_map<s32, std::shared_ptr<Tegra::Control::ChannelState>> channels;
    /// Physical page -> the device pages that show it.
    std::unordered_map<u64, std::vector<u64>> device_pages;

    nlohmann::json frames = nlohmann::json::array();
    Clock::time_point last_frame;
    u32 presents = 0;
    bool stop = false;

    std::shared_ptr<Composited> composited = std::make_shared<Composited>();
    std::unique_ptr<Shot> shot;
    /// The last pictures, for a Picture record: it comes some presents behind its own.
    std::deque<std::unique_ptr<Shot>> shots;
    static constexpr size_t KeptShots = 16;
    nlohmann::json game;
    std::vector<u64> submit_fences; ///< By submit, its fence in the GPU thread's queue
    u64 anchor_recorded = 0;        ///< Timed: this recorded time was `anchor`
    Clock::time_point anchor;
    u64 mark_time = 0;

    /// What the thread that stands in for the guest did since the warm-up, by kind.
    enum Spent : size_t { InFlight, Waits, Reads, Progress, Sleeps, WritesAndSubmits, SpentCount };
    static constexpr std::array<const char*, SpentCount> SpentNames{
        "in_flight", "guest_waits", "guest_reads", "strict", "guest_time", "work"};
    std::array<Clock::duration, SpentCount> spent{};
    u32 timeouts = 0;
    size_t measured_from = 0; ///< Composited presents when the measurement began, 0 before
    size_t measured_to = 0;
    std::map<std::string, ThreadTimes> threads_before;
    std::map<std::string, ThreadTimes> threads_after;

    class Timer {
    public:
        Timer(Replayer& replayer_, Spent kind_) : replayer{replayer_}, kind{kind_} {}
        ~Timer() {
            replayer.spent[kind] += Clock::now() - start;
        }

    private:
        Replayer& replayer;
        Spent kind;
        Clock::time_point start = Clock::now();
    };
    /// Set on the GPU thread when a write or SMMU map was dropped; read after WaitForIdle.
    std::atomic<bool> memory_dropped{false};
};

/// The error of a replay that dropped guest memory: the GPU would read zeros where the trace had
/// data, so its frames wouldn't be the trace's.
constexpr const char* DroppedMemoryError =
    "guest memory for an SMMU map or a memory record could not be committed";

bool Replayer::Run(std::string& error) {
    if (!reader.Error().empty()) {
        error = reader.Error();
        return false;
    }
    if (!ReadSnapshot(error) || !BringUp(error) || !Stream(error)) {
        return false;
    }
    if (options.bench && (measured_from == 0 || measured_to <= measured_from)) {
        error = fmt::format("nothing to time: {} presents, {} of them warm-up (--warmup)", presents,
                            options.warmup);
        return false;
    }
    nlohmann::json summary;
    summary["trace"] = options.trace.filename().string();
    summary["program_id"] = fmt::format("{:016X}", program_id);
    summary["renderer"] = system.GPU().Renderer().GetDeviceVendor();
    summary["pace"] = PaceName(pace);
    if (options.bench) {
        summary["bench"] = BenchSummary();
    }
    if (!options.null_renderer) {
        summary["switches"] = SwitchWork();
    }
    if (!game.is_null()) {
        summary["game"] = game;
    }
    summary["game_frame_ms"] = config.value("game_frame_ms", 0.0);
    summary["frames"] = frames;
    std::ofstream file{options.out / "frames.json"};
    file << summary.dump(2) << '\n';
    if (!file) {
        error = "can't write frames.json";
        return false;
    }
    return true;
}

bool Replayer::ApplyBlob(const Record& record, std::string& error) {
    if (!HasPayload(record, sizeof(BlobRecord))) {
        error = "short blob record";
        return false;
    }
    const Hash hash = record.As<BlobRecord>().hash;
    blobs.try_emplace(hash, std::make_shared<const std::vector<u8>>(
                                record.payload.begin() + sizeof(BlobRecord), record.payload.end()));
    return true;
}

const std::vector<u8>* Replayer::FindBlob(const Hash& hash) const {
    const auto it = blobs.find(hash);
    return it != blobs.end() ? it->second.get() : nullptr;
}

bool Replayer::ReadSnapshot(std::string& error) {
    while (auto record = reader.Next()) {
        switch (record->type) {
        case RecordType::Config:
            config = nlohmann::json::parse(record->payload.begin(), record->payload.end(), nullptr,
                                           false);
            if (config.is_discarded()) {
                error = "the trace's config is not JSON";
                return false;
            }
            program_id = std::stoull(config.value("program_id", std::string{"0"}), nullptr, 16);
            if (!InitializeSystem(error)) {
                return false;
            }
            break;
        case RecordType::AddressSpace:
            if (!HasPayload(*record, sizeof(AddressSpaceRecord))) {
                error = "short address space record";
                return false;
            }
            spaces.push_back(record->As<AddressSpaceRecord>());
            break;
        case RecordType::GmmuMap:
            if (!HasPayload(*record, sizeof(GmmuMapRecord))) {
                error = "short GMMU map record";
                return false;
            }
            gmmu_maps.push_back(record->As<GmmuMapRecord>());
            break;
        case RecordType::SmmuMap:
            if (!HasPayload(*record, sizeof(SmmuMapRecord))) {
                error = "short SMMU map record";
                return false;
            }
            smmu_maps.push_back(record->As<SmmuMapRecord>());
            break;
        case RecordType::Channel:
            if (!HasPayload(*record, sizeof(ChannelRecord))) {
                error = "short channel record";
                return false;
            }
            channel_records.push_back(record->As<ChannelRecord>());
            break;
        case RecordType::State:
            states.push_back(std::move(*record));
            break;
        case RecordType::Blob:
            // Before format 3 the stream names the snapshot's blobs too.
            if (reader.Version() < SplitBlobsVersion && !ApplyBlob(*record, error)) {
                return false;
            }
            if (!HasPayload(*record, sizeof(BlobRecord))) {
                error = "short blob record";
                return false;
            }
            start_blob = record->As<BlobRecord>().hash;
            start_bytes = std::move(record->payload);
            break;
        case RecordType::Memory:
            if (!HasPayload(*record, sizeof(MemoryRecord))) {
                error = "short memory record";
                return false;
            }
            if (!ApplyStartMemory(record->As<MemoryRecord>(), error)) {
                return false;
            }
            break;
        case RecordType::SnapshotEnd:
            start_bytes = {};
            start_copies.clear();
            return true;
        default:
            error = fmt::format("record type {} before the snapshot's end",
                                static_cast<u32>(record->type));
            return false;
        }
    }
    error = reader.Error().empty() ? "the trace has no snapshot end" : reader.Error();
    return false;
}

/// Copies a part of the start content to guest memory, from the blob before it or from where an
/// equal one went.
bool Replayer::ApplyStartMemory(const MemoryRecord& memory, std::string& error) {
    if (!powered) {
        error = "memory before the config record";
        return false;
    }
    auto& backing = system.DeviceMemory().buffer;
    if (memory.physical_address > backing.BackingSize() ||
        memory.size > backing.BackingSize() - memory.physical_address) {
        error = fmt::format("memory at {:#x} is outside guest memory", memory.physical_address);
        return false;
    }
    // No kernel allocated these pages: commit them (Windows reserves guest memory).
    if (!backing.CommitBacking(memory.physical_address, memory.size)) {
        error = fmt::format("memory at {:#x} could not be committed", memory.physical_address);
        return false;
    }
    u8* const base = backing.BackingBasePointer();
    const std::span<const u8> blob =
        start_bytes.empty() ? std::span<const u8>{}
                            : std::span<const u8>{start_bytes}.subspan(sizeof(BlobRecord));
    if (memory.hash == start_blob && memory.size == blob.size()) {
        std::memcpy(base + memory.physical_address, blob.data(), blob.size());
        start_copies.try_emplace(memory.hash, memory.physical_address, memory.size);
        return true;
    }
    const auto it = start_copies.find(memory.hash);
    if (it == start_copies.end() || it->second.second != memory.size) {
        error = "a memory record names a missing blob";
        return false;
    }
    std::memmove(base + memory.physical_address, base + it->second.first, memory.size);
    return true;
}

bool Replayer::InitializeSystem(std::string& error) {
    if (powered) {
        error = "the trace has two config records";
        return false;
    }
    // Before anything is started, so that a refusal has nothing to stop.
    if (!config.value("guest_order", false) && pace != Pace::Ordered && pace != Pace::Free) {
        if (options.pace) {
            error = fmt::format("pace {} needs a trace recorded in guest order "
                                "(EDEN_NX2_GPU_TRACE_GUEST_ORDER=1). This one replays in pace "
                                "ordered or free",
                                PaceName(pace));
            return false;
        }
        LOG_WARNING(HW_GPU, "GPU trace: not recorded in guest order, replaying in pace free");
        pace = Pace::Free;
    }
    const bool switch2 = config.value("switch2", true);
    if (options.record_guest_order && !options.record.empty() && pace == Pace::Ordered) {
        // Its writes run on the GPU thread, in the middle of what is queued behind them.
        error = "a recording in guest order needs a replay in another pace than ordered";
        return false;
    }
    if (config.contains("settings")) {
        ApplySettings(config["settings"].get<std::map<std::string, std::string>>());
        // Every run draws all of a frame, also before the pipelines are built.
        Settings::values.use_asynchronous_shaders.SetValue(false);
        Settings::values.vsync_mode.SetValue(Settings::VSyncMode::Immediate);
    } else {
        Settings::values.resolution_setup.SetValue(Settings::ResolutionSetup::Res1X);
    }
    ApplySettings({options.settings.begin(), options.settings.end()});
    Settings::values.renderer_backend.SetValue(options.null_renderer
                                                   ? Settings::RendererBackend::Null
                                                   : Settings::RendererBackend::Vulkan);
    Settings::values.use_asynchronous_gpu_emulation.SetValue(true);
    Settings::values.use_multi_core.SetValue(false);
    Settings::values.memory_layout_mode.SetValue(
        static_cast<Settings::MemoryLayout>(config.value("memory_layout", 0)));
    Settings::SetCurrentProgramID(program_id);
    Settings::SetCurrentProgramIsSwitch2(switch2);

    Service::Nvidia::Devices::Nx2GpuMemoryRegistry::Get().Reset();
    Tegra::Nx2ClearSemaphoreRegions();
    Tegra::Nx2ClearSparseRegions();
    Tegra::Nx2ClearGpuWrittenPages();
    Tegra::g_nx2_ampere = switch2;
    Service::Nvidia::Devices::g_nx2_driver = switch2;

    system.Initialize();
    window = std::make_unique<HeadlessWindow>(config.value("width", 1920u),
                                              config.value("height", 1080u));
    if (system.InitializeForGpuReplay(*window, program_id) != Core::SystemResultStatus::Success) {
        error = "the GPU could not start (is a Vulkan device available?)";
        return false;
    }
    // Before anything below can fail: Shutdown then still shuts the System down.
    powered = true;
    if (options.on_system_up) {
        options.on_system_up(system);
    }

    return true;
}

bool Replayer::BringUp(std::string& error) {
    if (!powered) {
        error = "the trace has no config record";
        return false;
    }
    // The SMMU translates through a process page table: one whose addresses are physical offsets.
    process = std::make_unique<Kernel::KProcess>(system.Kernel());
    auto& table = process->GetPageTable().GetImpl();
    table.Resize(36, PageBits);
    process->GetMemory().SetCurrentPageTable(*process);
    auto& smmu = system.Host1x().MemoryManager();
    asid = smmu.RegisterProcess(&process->GetMemory());
    for (const SmmuMapRecord& map : smmu_maps) {
        MapGuestPages(map);
        MapSmmu(map);
    }
    // MapGuestPages runs on this thread here, before the GPU starts: a map it dropped fails the bring-up
    // now, instead of letting the replay render frames over the missing memory.
    if (memory_dropped) {
        error = DroppedMemoryError;
        return false;
    }

    for (const AddressSpaceRecord& space : spaces) {
        auto manager = std::make_shared<Tegra::MemoryManager>(
            system, smmu, space.address_space_bits, space.split_address, space.big_page_bits,
            space.page_bits);
        system.GPU().InitAddressSpace(*manager);
        memory_managers.emplace(space.id, std::move(manager));
    }
    for (const GmmuMapRecord& map : gmmu_maps) {
        MapGmmu(map);
    }

    Tegra::Control::ChannelState* any_channel = nullptr;
    for (const ChannelRecord& record : channel_records) {
        auto* const manager = AddressSpace(record.address_space);
        if (manager == nullptr) {
            error = fmt::format("channel {} uses unknown address space {}", record.bind_id,
                                record.address_space);
            return false;
        }
        auto channel = system.GPU().AllocateChannel();
        channel->memory_manager = manager;
        system.GPU().InitChannel(*channel, program_id);
        any_channel = channel.get();
        channels.emplace(record.bind_id, std::move(channel));
    }
    auto& syncpoints = system.Host1x().GetSyncpointManager();
    for (const Record& state : states) {
        const auto& header = state.As<StateRecord>();
        const auto it = channels.find(header.channel);
        auto* const channel = it != channels.end() ? it->second.get() : nullptr;
        if (!StateAccess::Restore(state, reader.Version(), channel, any_channel, syncpoints)) {
            error = fmt::format("state record (kind {}, channel {}) doesn't fit this build",
                                header.kind, header.channel);
            return false;
        }
    }

    system.GPU().Start();
    gpu_started = true;
    if (!states.empty()) {
        std::promise<void> rebound;
        system.GPU().RunInOrder([this, &rebound] {
            for (auto& [recorded_id, channel] : channels) {
                system.GPU().BindChannel(channel->bind_id);
                StateAccess::Rebind(*channel);
            }
            rebound.set_value();
        });
        rebound.get_future().wait();
    }
    states.clear();
    std::filesystem::create_directories(options.out);
    last_frame = Clock::now();
    return true;
}

Tegra::MemoryManager* Replayer::AddressSpace(u32 id) {
    const auto it = memory_managers.find(id);
    return it != memory_managers.end() ? it->second.get() : nullptr;
}

void Replayer::MapGmmu(const GmmuMapRecord& map) {
    auto* const manager = AddressSpace(map.address_space);
    if (manager == nullptr) {
        LOG_ERROR(HW_GPU, "GPU trace: map in unknown address space {}", map.address_space);
        return;
    }
    if (map.sparse != 0) {
        manager->MapSparse(map.gpu_address, map.size, map.big_pages != 0);
    } else {
        manager->Map(map.gpu_address, map.device_address, map.size,
                     static_cast<Tegra::PTEKind>(map.kind), map.big_pages != 0);
    }
}

/// Lets the guest's side reach the physical pages.
void Replayer::MapGuestPages(const SmmuMapRecord& map) {
    auto& table = process->GetPageTable().GetImpl();
    auto& backing = system.DeviceMemory().buffer;
    if (map.physical_address > backing.BackingSize() ||
        map.size > backing.BackingSize() - map.physical_address) {
        LOG_ERROR(HW_GPU, "GPU trace replay: SMMU map of {:#x}+{:#x} is outside guest memory",
                  map.physical_address, map.size);
        memory_dropped = true;
        return;
    }
    // The GPU reads these pages, zero ones the trace skipped included: commit them.
    if (!backing.CommitBacking(map.physical_address, map.size)) {
        LOG_ERROR(HW_GPU, "GPU trace replay: SMMU map of {:#x}+{:#x} could not be committed",
                  map.physical_address, map.size);
        memory_dropped = true;
        return;
    }
    auto* const base = backing.BackingBasePointer();
    for (u64 offset = 0; offset < map.size; offset += PageSize) {
        const u64 physical = map.physical_address + offset;
        auto& pages = device_pages[physical >> PageBits];
        if (pages.empty()) {
            // Not again for another device page: the caches may watch it by now.
            table.entries.GetAndFault(physical >> PageBits)
                .Store(false, Common::PageType::Memory, 1, reinterpret_cast<uintptr_t>(base));
        }
        const u64 device_page = (map.device_address + offset) >> PageBits;
        if (std::ranges::find(pages, device_page) == pages.end()) {
            pages.push_back(device_page);
        }
    }
}

void Replayer::MapSmmu(const SmmuMapRecord& map) {
    auto& smmu = system.Host1x().MemoryManager();
    smmu.AllocateFixed(map.device_address, map.size);
    smmu.Map(map.device_address, map.physical_address, map.size, asid);
}

void Replayer::InvalidateDevice(u64 physical, u64 size) {
    auto* const rasterizer = system.GPU().Renderer().ReadRasterizer();
    const u64 end = physical + size;
    for (u64 page = physical >> PageBits; (page << PageBits) < end; ++page) {
        const auto it = device_pages.find(page);
        if (it == device_pages.end()) {
            continue;
        }
        const u64 begin = std::max(physical, page << PageBits);
        const u64 stop_at = std::min(end, (page + 1) << PageBits);
        for (const u64 device_page : it->second) {
            rasterizer->InvalidateRegion((device_page << PageBits) + (begin & (PageSize - 1)),
                                         stop_at - begin);
        }
    }
}

/// On the GPU threads, in order: writes for the guest CPU.
void Replayer::WriteMemory(u64 physical, std::span<const u8> bytes) {
    auto& backing = system.DeviceMemory().buffer;
    // False past the end of guest memory too: the write is dropped, not made out of bounds.
    if (!backing.CommitBacking(physical, bytes.size())) {
        LOG_ERROR(HW_GPU, "GPU trace replay: memory at {:#x}+{:#x} could not be committed",
                  physical, bytes.size());
        memory_dropped = true;
        return;
    }
    u8* const pointer = backing.BackingBasePointer() + physical;
    std::memcpy(pointer, bytes.data(), bytes.size());
    // A recording of the replay sees it as a CPU write.
    NoteCpuWrite(pointer, bytes.size());
    InvalidateDevice(physical, bytes.size());
}

bool Replayer::Writes(Record&& record, std::string& error) {
    size_t offset = sizeof(WritesRecord);
    const auto header =
        HasPayload(record, offset) ? record.As<WritesRecord>() : WritesRecord{~0u, ~0u};
    const auto ranges = Array<WrittenRange>(record, offset, header.range_count);
    const auto words = Array<u32>(record, offset, header.word_count);
    const u64 limit = system.DeviceMemory().buffer.BackingSize();
    u64 total = 0;
    bool fits = ranges.size() == header.range_count && words.size() == header.word_count;
    for (const WrittenRange& range : ranges) {
        total += range.words;
        fits &= (u64{range.word} + range.words) * sizeof(u32) <= limit;
    }
    if (!fits || total != words.size()) {
        error = "a writes record is short or lies outside guest memory";
        return false;
    }
    const auto for_each = [](std::span<const WrittenRange> each, const u32* source, auto&& write) {
        for (const WrittenRange& range : each) {
            write(u64{range.word} * sizeof(u32),
                  std::span<const u8>{reinterpret_cast<const u8*>(source),
                                      u64{range.words} * sizeof(u32)});
            source += range.words;
        }
    };
    if (pace != Pace::Ordered) {
        // As a guest thread stores it, through the page table the caches mark their pages in.
        const Timer timer{*this, WritesAndSubmits};
        auto& memory = process->GetMemory();
        for_each(ranges, words.data(), [&memory](u64 physical, std::span<const u8> bytes) {
            memory.WriteBlock(physical, bytes.data(), bytes.size());
        });
        return true;
    }
    // Before later reads: the split's front may parse the next list from this memory.
    system.GPU().RunInOrder(
        [this, ranges, words, for_each, kept = std::make_shared<Record>(std::move(record))] {
            for_each(ranges, words.data(), [this](u64 physical, std::span<const u8> bytes) {
                WriteMemory(physical, bytes);
            });
        },
        true);
    return true;
}

/// Waits, some seconds at most, until a guest syncpoint has a value.
bool Replayer::ReachSyncpoint(u32 id, u32 value) {
    auto& syncpoints = system.Host1x().GetSyncpointManager();
    if (id >= Tegra::Host1x::SyncpointManager::NUM_MAX_SYNCPOINTS ||
        syncpoints.IsReadyGuest(id, value)) {
        return true;
    }
    auto reached = std::make_shared<std::promise<void>>();
    auto done = reached->get_future();
    syncpoints.RegisterGuestAction(id, value, [reached] { reached->set_value(); });
    if (done.wait_for(std::chrono::seconds{10}) == std::future_status::ready) {
        return true;
    }
    if (timeouts++ == 0) {
        LOG_ERROR(HW_GPU, "GPU trace: syncpoint {} is at {}, never at {} as when recorded", id,
                  syncpoints.GetGuestSyncpointValue(id), value);
    }
    return false;
}

/// Timed: sleeps until as long after the last wait as the guest took.
void Replayer::KeepTime(u64 recorded_ns) {
    if (pace != Pace::Timed || recorded_ns <= anchor_recorded) {
        return;
    }
    const Timer timer{*this, Sleeps};
    const auto until = anchor + std::chrono::nanoseconds{recorded_ns - anchor_recorded};
    constexpr auto Late = std::chrono::microseconds{100};
    if (until - Clock::now() > Late) {
        std::this_thread::sleep_until(until - Late);
    }
    while (Clock::now() < until) {
        std::this_thread::yield();
    }
}

void Replayer::SetAnchor(u64 recorded_ns) {
    anchor_recorded = recorded_ns;
    anchor = Clock::now();
}

void Replayer::GuestMark(const Record& record) {
    if (!HasPayload(record, sizeof(GuestMarkRecord))) {
        return;
    }
    const auto& mark = record.As<GuestMarkRecord>();
    mark_time = mark.time_ns;
    KeepTime(mark.time_ns);
    if (pace != Pace::Strict) {
        return;
    }
    const Timer timer{*this, Progress};
    const u32 done = std::min(mark.submits_done, static_cast<u32>(submit_fences.size()));
    if (done != 0) {
        const auto& commands = Common::Nx2Activity::g_gpu.commands_done;
        const auto limit = Clock::now() + std::chrono::seconds{10};
        while (commands.load(std::memory_order_acquire) < submit_fences[done - 1]) {
            if (Clock::now() > limit) {
                ++timeouts;
                break;
            }
            std::this_thread::yield();
        }
    }
    size_t offset = sizeof(GuestMarkRecord);
    for (const PresentFence& moved : Array<PresentFence>(record, offset, mark.syncpoint_count)) {
        (void)ReachSyncpoint(static_cast<u32>(moved.id), moved.value);
    }
}

void Replayer::GuestWait(const GuestWaitRecord& wait) {
    if (pace == Pace::Free) {
        return;
    }
    {
        const Timer timer{*this, Waits};
        NoteGuestWaitBegins();
        if (ReachSyncpoint(wait.syncpoint, wait.value)) {
            NoteGuestWaited(wait.syncpoint, wait.value);
        }
    }
    SetAnchor(wait.time_ns);
}

void Replayer::GuestRead(const GuestReadRecord& read) {
    if (pace == Pace::Free) {
        return;
    }
    KeepTime(read.time_ns);
    {
        const Timer timer{*this, Reads};
        (void)system.GPU().OnCPURead(read.device_address, read.size);
    }
    SetAnchor(read.time_ns);
}

bool Replayer::Submit(const Record& record, std::string& error) {
    if (!HasPayload(record, sizeof(SubmitRecord))) {
        error = "short submit record";
        return false;
    }
    const auto& header = record.As<SubmitRecord>();
    const auto it = channels.find(header.channel);
    if (it == channels.end()) {
        error = fmt::format("submit to unknown channel {}", header.channel);
        return false;
    }
    size_t offset = sizeof(SubmitRecord);
    const auto entries = Array<u64>(record, offset, header.entry_count);
    const auto prefetch = Array<u32>(record, offset, header.prefetch_count);
    const auto offsets = Array<u32>(record, offset, header.offset_count);
    const auto words = Array<u32>(record, offset, header.word_count);
    const auto deferred = Array<u32>(record, offset, header.deferred_count);
    const auto gates = Array<GateValueRecord>(record, offset, header.gate_count);
    if (entries.size() != header.entry_count || prefetch.size() != header.prefetch_count ||
        offsets.size() != header.offset_count || words.size() != header.word_count ||
        deferred.size() != header.deferred_count || gates.size() != header.gate_count ||
        gates.size() > Tegra::MaxGateWords) {
        error = "short submit record";
        return false;
    }
    Tegra::CommandList list;
    for (const u64 entry : entries) {
        list.command_lists.push_back(Tegra::CommandListHeader{entry});
    }
    for (const u32 word : prefetch) {
        list.prefetch_command_list.push_back(Tegra::CommandHeader{word});
    }
    list.submitted_offsets.assign(offsets.begin(), offsets.end());
    list.submitted_words.reserve(words.size());
    for (const u32 word : words) {
        list.submitted_words.push_back(Tegra::CommandHeader{word});
    }
    list.deferred_entries.assign(deferred.begin(), deferred.end());
    for (const GateValueRecord& gate : gates) {
        list.gate_values.push_back(
            {.address = u64{gate.address_high} << 32 | gate.address_low, .value = gate.value});
    }
    const Timer timer{*this, WritesAndSubmits};
    system.GPU().PushGPUEntries(it->second->bind_id, std::move(list));
    // Another thread may have queued a command behind it: then this is a little late.
    submit_fences.push_back(
        Common::Nx2Activity::g_gpu.commands_queued.load(std::memory_order_acquire));
    return true;
}

bool Replayer::Present(const Record& record, std::string& error) {
    if (!HasPayload(record, sizeof(PresentRecord))) {
        error = "short present record";
        return false;
    }
    const auto& header = record.As<PresentRecord>();
    size_t offset = sizeof(PresentRecord);
    const auto layers = Array<PresentLayer>(record, offset, header.layer_count);
    const auto fences = Array<PresentFence>(record, offset, header.fence_count);
    if (layers.size() != header.layer_count || fences.size() != header.fence_count) {
        error = "short present record";
        return false;
    }
    std::vector<Tegra::FramebufferConfig> configs;
    u32 width = 0;
    u32 height = 0;
    for (const PresentLayer& layer : layers) {
        configs.push_back(ToConfig(layer));
        const u32 layer_width =
            layer.crop_right > layer.crop_left ? static_cast<u32>(layer.crop_right - layer.crop_left)
                                               : layer.width;
        const u32 layer_height =
            layer.crop_bottom > layer.crop_top ? static_cast<u32>(layer.crop_bottom - layer.crop_top)
                                               : layer.height;
        width = std::max(width, layer_width);
        height = std::max(height, layer_height);
    }
    std::vector<Service::Nvidia::NvFence> nv_fences;
    for (const PresentFence& fence : fences) {
        nv_fences.push_back({fence.id, fence.value});
    }
    if (width == 0 || height == 0) {
        // No capture, so no drain: a drop already made stops the replay before the composite,
        // and Stream's end check sees a later one.
        if (memory_dropped) {
            error = DroppedMemoryError;
            return false;
        }
        system.GPU().RequestComposite(std::move(configs), std::move(nv_fences));
        return true;
    }

    if (!options.record.empty() && presents == options.record_from) {
        RecordOptions recording{.path = options.record,
                                .presents = options.record_presents != 0
                                                ? options.record_presents
                                                : std::numeric_limits<u32>::max(),
                                .max_bytes = 0,
                                .guest_order = options.record_guest_order};
        if (!RequestRecording(recording, error)) {
            return false;
        }
    }
    if (pace == Pace::Ordered) {
        // A composite runs at the GPU thread's next tick, which can come before commands still
        // queued: let those finish first, as they had when the present was recorded.
        std::promise<void> drained;
        system.GPU().RunInOrder([&drained] { drained.set_value(); });
        drained.get_future().wait();
    } else {
        // The renderer takes one picture request at a time.
        const u32 ahead = options.bench ? std::max(options.in_flight, 1u) : 1;
        if (presents >= ahead) {
            const Timer timer{*this, InFlight};
            if (!composited->WaitFor(presents + 1 - ahead, std::chrono::seconds{120})) {
                error = fmt::format("present {} was never composited", presents - ahead);
                return false;
            }
        }
        SetAnchor(mark_time);
    }
    // Ordered, every write and map queued before this present has run: one dropped means the frame
    // would show zeros where the trace had data. Stop before compositing or capturing it.
    if (memory_dropped) {
        error = DroppedMemoryError;
        return false;
    }
    if (!FinishShot(error)) {
        return false;
    }
    if (options.bench) {
        Measure();
    } else {
        shot = std::make_unique<Shot>();
        shot->index = presents;
        shot->width = width;
        shot->height = height;
        shot->pixels.resize(size_t{width} * height * 4);
        system.GPU().Renderer().RequestScreenshot(
            shot->pixels.data(), [pending = shot.get()](bool) { pending->captured.set_value(); },
            Layout::DefaultFrameLayout(width, height));
    }
    system.GPU().RequestComposite(std::move(configs), std::move(nv_fences),
                                  [counter = composited] { counter->Add(); });
    if (pace == Pace::Ordered && !FinishShot(error)) {
        return false;
    }
    ++presents;
    if (options.max_frames != 0 && presents >= options.max_frames) {
        stop = true;
    }
    return true;
}

/// Waits for the picture asked for and writes it.
bool Replayer::FinishShot(std::string& error) {
    if (!shot) {
        return true;
    }
    if (shot->done.wait_for(std::chrono::seconds{120}) != std::future_status::ready) {
        error = fmt::format("present {} was never composited", shot->index);
        // The renderer may still write to it.
        (void)shot.release();
        return false;
    }
    const auto now = Clock::now();
    auto& pixels = shot->pixels;
    for (size_t i = 0; i < pixels.size(); i += 4) {
        std::swap(pixels[i], pixels[i + 2]);
    }
    const std::string name = fmt::format("frame-{:04}.png", shot->index);
    if (!WritePicture(options.out / name, shot->width, shot->height, pixels, error)) {
        return false;
    }
    frames.push_back({
        {"index", shot->index},
        {"file", name},
        {"width", shot->width},
        {"height", shot->height},
        {"hash", HashString(HashBytes(pixels))},
        {"ms", std::chrono::duration<double, std::milli>(now - last_frame).count()},
    });
    last_frame = now;
    if (config.value("guest_order", false)) {
        shots.push_back(std::move(shot));
        if (shots.size() > KeptShots) {
            shots.pop_front();
        }
    }
    shot.reset();
    return true;
}

/// Finds the replayed frame that is most like the picture the emulator showed when recording.
bool Replayer::ComparePicture(const Record& record, std::string& error) {
    const auto header = HasPayload(record, sizeof(PictureRecord)) ? record.As<PictureRecord>()
                                                                  : PictureRecord{};
    const size_t size = size_t{header.width} * header.height * 4;
    if (size == 0 || record.payload.size() != sizeof(PictureRecord) + size) {
        error = "short picture record";
        return false;
    }
    if (options.bench || !FinishShot(error)) {
        return options.bench;
    }
    // As the shots are: RGBA.
    std::vector<u8> pixels(record.payload.begin() + sizeof(PictureRecord), record.payload.end());
    for (size_t i = 0; i < size; i += 4) {
        std::swap(pixels[i], pixels[i + 2]);
    }
    game = {{"present", header.present}, {"file", "game.png"}};
    double best = std::numeric_limits<double>::max();
    for (const auto& other : shots) {
        if (other->width != header.width || other->height != header.height) {
            continue;
        }
        double squares = 0;
        u32 largest = 0;
        for (size_t i = 0; i < size; ++i) {
            if (i % 4 == 3) {
                continue;
            }
            const u32 difference = static_cast<u32>(std::abs(pixels[i] - other->pixels[i]));
            largest = std::max(largest, difference);
            squares += difference * difference;
        }
        const double mean_square = squares / (static_cast<double>(size) / 4 * 3);
        if (mean_square < best) {
            best = mean_square;
            game["frame"] = other->index;
            game["max"] = largest;
            // 100 stands for equal pictures.
            game["psnr"] = mean_square == 0 ? 100.0 : 10 * std::log10(255.0 * 255.0 / mean_square);
        }
    }
    return WritePicture(options.out / "game.png", header.width, header.height, pixels, error);
}

/// Before each present: starts the measurement once the warm-up's presents were composited.
void Replayer::Measure() {
    if (measured_from == 0 && composited->Count() > options.warmup) {
        spent = {};
        threads_before = ReadThreadTimes();
        measured_from = composited->Count();
    }
}

nlohmann::json Replayer::BenchSummary() const {
    nlohmann::json result;
    result["in_flight"] = options.in_flight;
    result["warmup"] = options.warmup;
    result["timeouts"] = timeouts;
    const auto times = composited->Times();
    std::vector<double> ms;
    for (size_t i = measured_from; i < measured_to; ++i) {
        ms.push_back(std::chrono::duration<double, std::milli>(times[i] - times[i - 1]).count());
    }
    result["frame_ms"] = ms;
    const double count = static_cast<double>(ms.size());
    result["presents"] = ms.size();
    result["mean_ms"] = std::chrono::duration<double, std::milli>(times[measured_to - 1] -
                                                                  times[measured_from - 1])
                            .count() /
                        count;
    std::ranges::sort(ms);
    result["p50_ms"] = ms[ms.size() / 2];
    result["p95_ms"] = ms[std::min(ms.size() - 1, ms.size() * 95 / 100)];
    for (size_t i = 0; i < SpentCount; ++i) {
        result["guest_ms"][SpentNames[i]] =
            std::chrono::duration<double, std::milli>(spent[i]).count() / count;
    }
    // By thread name, in ms a frame. The GPU threads poll while they wait, which counts as time on
    // a core: EDEN_NX2_GPU_PROFILE and EDEN_NX2_CRITICAL_PATH tell the two apart in the log.
    nlohmann::json threads = nlohmann::json::object();
    for (const auto& [name, after] : threads_after) {
        const auto it = threads_before.find(name);
        const ThreadTimes before = it != threads_before.end() ? it->second : ThreadTimes{};
        // Threads of the name may have ended meanwhile.
        const auto per_frame = [count](u64 from, u64 to) {
            return to > from ? static_cast<double>(to - from) / 1e6 / count : 0.0;
        };
        const double cpu = per_frame(before.cpu_ns, after.cpu_ns);
        if (cpu >= 0.005) {
            threads[name] = {{"cpu_ms", cpu},
                             {"ready_ms", per_frame(before.ready_ns, after.ready_ns)}};
        }
    }
    result["threads"] = threads;
    return result;
}

bool Replayer::Stream(std::string& error) {
    auto& gpu = system.GPU();
    std::optional<ReadAhead> read_ahead;
    if (pace != Pace::Ordered) {
        read_ahead.emplace(reader, options.read_ahead);
        read_ahead->WaitUntilFull();
    }
    SetAnchor(0);
    while (!stop) {
        if (gpu.HasSyncRequestFailed()) {
            error = "GPU sync request failed while replaying";
            return false;
        }
        auto record = read_ahead ? read_ahead->Next() : reader.Next();
        if (!record) {
            error = reader.Error().empty() ? "the trace has no end record" : reader.Error();
            return false;
        }
        switch (record->type) {
        case RecordType::End:
            stop = true;
            break;
        case RecordType::Blob:
            if (!ApplyBlob(*record, error)) {
                return false;
            }
            break;
        case RecordType::Memory: {
            if (!HasPayload(*record, sizeof(MemoryRecord))) {
                error = "short memory record";
                return false;
            }
            const auto memory = record->As<MemoryRecord>();
            const auto it = blobs.find(memory.hash);
            if (it == blobs.end() || it->second->size() != memory.size ||
                memory.physical_address + memory.size >
                    system.DeviceMemory().buffer.BackingSize()) {
                error = "a memory record names a missing blob or lies outside guest memory";
                return false;
            }
            if (pace != Pace::Ordered) {
                process->GetMemory().WriteBlock(memory.physical_address, it->second->data(),
                                                it->second->size());
                break;
            }
            // Before later reads: the split's front may parse the next list from this memory.
            gpu.RunInOrder([this, memory, bytes = it->second] {
                               WriteMemory(memory.physical_address, *bytes);
                           },
                           true);
            break;
        }
        case RecordType::Writes:
            if (!Writes(std::move(*record), error)) {
                return false;
            }
            break;
        case RecordType::GuestMark:
            if (pace != Pace::Ordered) {
                GuestMark(*record);
            }
            break;
        case RecordType::GuestWait:
            if (pace != Pace::Ordered && HasPayload(*record, sizeof(GuestWaitRecord))) {
                GuestWait(record->As<GuestWaitRecord>());
            }
            break;
        case RecordType::GuestRead:
            if (pace != Pace::Ordered && HasPayload(*record, sizeof(GuestReadRecord))) {
                GuestRead(record->As<GuestReadRecord>());
            }
            break;
        case RecordType::GmmuMap: {
            if (!HasPayload(*record, sizeof(GmmuMapRecord))) {
                error = "short GMMU map record";
                return false;
            }
            const auto map = record->As<GmmuMapRecord>();
            gpu.MapInOrder(map.gpu_address, map.size, [this, map] { MapGmmu(map); });
            break;
        }
        case RecordType::GmmuUnmap: {
            if (!HasPayload(*record, sizeof(GmmuUnmapRecord))) {
                error = "short GMMU unmap record";
                return false;
            }
            const auto unmap = record->As<GmmuUnmapRecord>();
            gpu.MapInOrder(unmap.gpu_address, unmap.size, [this, unmap] {
                if (auto* const manager = AddressSpace(unmap.address_space)) {
                    manager->Unmap(unmap.gpu_address, unmap.size);
                }
            });
            break;
        }
        case RecordType::SmmuMap: {
            if (!HasPayload(*record, sizeof(SmmuMapRecord))) {
                error = "short SMMU map record";
                return false;
            }
            const auto map = record->As<SmmuMapRecord>();
            if (pace != Pace::Ordered) {
                // The guest may store to them before the GPU thread gets to the map.
                MapGuestPages(map);
                gpu.RunInOrder([this, map] { MapSmmu(map); }, true);
                break;
            }
            gpu.RunInOrder(
                [this, map] {
                    MapGuestPages(map);
                    MapSmmu(map);
                },
                true);
            break;
        }
        case RecordType::SmmuUnmap: {
            if (!HasPayload(*record, sizeof(SmmuUnmapRecord))) {
                error = "short SMMU unmap record";
                return false;
            }
            const auto unmap = record->As<SmmuUnmapRecord>();
            gpu.RunInOrder(
                [this, unmap] {
                    system.Host1x().MemoryManager().Unmap(unmap.device_address, unmap.size);
                },
                true);
            break;
        }
        case RecordType::Submit:
            if (!Submit(*record, error)) {
                return false;
            }
            break;
        case RecordType::Present:
            if (!Present(*record, error)) {
                return false;
            }
            break;
        case RecordType::Picture:
            if (!ComparePicture(*record, error)) {
                return false;
            }
            break;
        case RecordType::Resume:
            break;
        default:
            LOG_WARNING(HW_GPU, "GPU trace: skipping record type {} in the stream",
                        static_cast<u32>(record->type));
            break;
        }
    }
    if (!FinishShot(error)) {
        return false;
    }
    if (options.bench) {
        if (!composited->WaitFor(presents, std::chrono::seconds{120})) {
            error = "the last present was never composited";
            return false;
        }
        measured_to = composited->Count();
        threads_after = ReadThreadTimes();
    }
    if (!gpu.WaitForIdle()) {
        error = "GPU sync request failed while replaying";
        return false;
    }
    // WaitForIdle's request can run at a tick that comes before the queued memory writes and
    // maps: an ordered callback runs after them, as in Present.
    std::promise<void> drained;
    gpu.RunInOrder([&drained] { drained.set_value(); });
    drained.get_future().wait();
    // The GPU then read zeros where the trace had data: the replay's output isn't the trace's.
    if (memory_dropped) {
        error = DroppedMemoryError;
        return false;
    }
    if (!options.record.empty()) {
        // The recorder ends at the GPU thread's next command.
        StopRecording();
        while (GetRecorderStatus().requested) {
            if (!gpu.WaitForIdle()) {
                error = "GPU sync request failed while stopping recording";
                return false;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds{1});
        }
        if (const auto status = GetRecorderStatus(); !status.last_error.empty()) {
            error = "recording: " + status.last_error;
            return false;
        }
    }
    return true;
}

void Replayer::Shutdown() {
    if (!powered) {
        return;
    }
    powered = false;
    if (gpu_started) {
        gpu_started = false;
        (void)system.GPU().WaitForIdle();
    }
    channels.clear();
    system.ShutdownMainProcess();
    memory_managers.clear();
    if (process) {
        system.Kernel().UnregisterKernelObject(process.get());
        process.reset();
    }
}
} // Anonymous namespace

std::optional<Pace> ParsePace(std::string_view name) {
    const auto it = std::ranges::find(PaceNames, name, &decltype(PaceNames)::value_type::first);
    return it != PaceNames.end() ? std::optional{it->second} : std::nullopt;
}

std::string_view PaceName(Pace pace) {
    return std::ranges::find(PaceNames, pace, &decltype(PaceNames)::value_type::second)->first;
}

bool Replay(Core::System& system, const ReplayOptions& options, std::string& error) {
    Replayer replayer{system, options};
    return replayer.Run(error);
}

} // namespace VideoCommon::GpuTrace
