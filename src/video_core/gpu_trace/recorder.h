// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <span>
#include <string>

#include "common/common_types.h"
#include "video_core/gpu_trace/map_log.h"

namespace Core {
class System;
}
namespace Service::Nvidia {
struct NvFence;
}
namespace Tegra {
class MemoryManager;
struct CommandList;
struct FramebufferConfig;
} // namespace Tegra

namespace VideoCommon::GpuTrace {

/// From a request until the recording ends: the GPU thread calls OnCommand.
inline std::atomic<bool> g_requested{false};
/// While a recording runs (from its snapshot): the Note* hooks record.
inline std::atomic<bool> g_recording{false};
/// EDEN_NX2_GPU_TRACE=<dir>: a recording starts when <dir>/record.now appears.
inline bool g_file_trigger = std::getenv("EDEN_NX2_GPU_TRACE") != nullptr;

/// Called by VideoCore::CreateGPU: static initialization runs before the frontend loads
/// nx2_switches.txt, so a switch set only there takes effect from that point on.
inline void ReadSwitch() {
    g_file_trigger = std::getenv("EDEN_NX2_GPU_TRACE") != nullptr;
}

struct RecordOptions {
    std::filesystem::path path;
    /// The recording ends after this many presents (180: 3 s at 60 fps).
    u32 presents = 180;
    /// It also ends once the file has this size, 0 for no limit.
    u64 max_bytes = u64{8} << 30;
    /// Record in the order in which the guest did things, with what it waited for, instead of the
    /// order in which the GPU thread took them: for replays that are timed (docs/nx2/gpu-trace.md).
    bool guest_order = false;
    /// In guest order: for so many presents before the recording starts, the frame time is measured
    /// with nothing recorded yet. A timed replay can be compared with it.
    u32 measured_presents = 0;
    /// In guest order: keeps the picture of this present, to compare a replay with.
    std::optional<u32> picture;
};

/// Asks the GPU thread to start recording at its next command with no suspended channel. Any
/// thread. False with `error` set while a recording is pending or running.
bool RequestRecording(const RecordOptions& options, std::string& error);

/// Ends the recording at the GPU thread's next command; a pending one is dropped.
void StopRecording();

struct RecorderStatus {
    bool requested{};
    bool recording{};
    u32 presents{};
    u32 presents_wanted{};
    u64 bytes{};
    std::string path;
    std::string last_trace;
    std::string last_error;
};
[[nodiscard]] RecorderStatus GetRecorderStatus();

/// The guest CPU wrote [pointer, pointer + size) of guest physical memory. Call after the store.
void NoteCpuWrite(const u8* pointer, size_t size);
/// The same, by device address, after a service wrote the range (GPU::InvalidateRegion).
void NoteDeviceWrite(DAddr address, u64 size);

/// The GPU thread stopped: writes what was recorded and releases the recorder.
void OnGpuShutdown();

void NoteGmmuMap(const Tegra::MemoryManager& memory_manager, const MapLog::Entry& entry);
void NoteGmmuUnmap(const Tegra::MemoryManager& memory_manager, GPUVAddr gpu_address, u64 size);

/// A command is about to enter the GPU thread's queue, under its lock: `submit` for a command list,
/// `tick` for a GPU tick.
void NoteQueued(u64 fence, const Tegra::CommandList* submit, s32 channel, bool tick);

/// A guest thread begins to wait for a syncpoint value (what it wrote before is recorded before the
/// wait), and has waited for it. Either can be on any thread.
void NoteGuestWaitBegins();
void NoteGuestWaited(u32 syncpoint, u32 value);
/// A guest thread reads memory the GPU wrote: before it is flushed.
void NoteGuestRead(DAddr address, u64 size);

/// GPU::RequestComposite was asked for this present: it is recorded at the GPU tick after it.
void NotePresent(std::span<const Tegra::FramebufferConfig> layers,
                 std::span<const Service::Nvidia::NvFence> fences);

/// The GPU thread popped a command and is about to run it: `submit` for a command list,
/// `tick` for a GPU tick (which runs presents). Takes the snapshot when a recording is due and
/// records the memory the CPU wrote since the last command, then the command.
/// `fence` is the command's in the queue.
void OnCommand(Core::System& system, bool channels_pending, const Tegra::CommandList* submit,
               s32 channel, bool tick, u64 fence);

} // namespace VideoCommon::GpuTrace
