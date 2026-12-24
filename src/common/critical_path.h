// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <source_location>
#include <span>
#include <string>
#include <vector>

#include "common/common_types.h"

// EDEN_NX2_CRITICAL_PATH=1: which chain of threads waiting for each other each frame was. The
// threads log their waits, what ends other threads' waits, and presents into a ring of their own
// for a few seconds at a time; then a thread of this module walks back from every present through
// what released each wait (critical_path_analysis.h) and logs a table. Off, a site costs one load
// and a branch.
namespace Common::CriticalPath {

enum class Role : u8 {
    Other,
    Front,
    Back,
    Render,
    Worker,
    Submit,
    Present,
    Fencing,
    Snapshot,
    GpuWatch, ///< Waits for each submission in turn: its signals are the host GPU's
    Count,
};

/// What one thread signals and others wait for.
enum class Channel : u8 {
    None,
    // By value: a wait ends with the first signal of at least the value it is for.
    Command,        ///< GPU commands pushed by the guest, by fence
    CommandDone,    ///< ...and run
    SyncRequest,    ///< Sync requests run (GPU::TickWork)
    Chunk,          ///< Command chunks handed to the Vulkan worker
    TickRecorded,   ///< A tick's submission was recorded
    GpuTick,        ///< The host GPU passed a tick
    PresentQueue,   ///< Frames handed to the present thread
    SnapshotQueue,  ///< Command list copies queued
    SnapshotDone,   ///< ...and made
    SplitRing,      ///< The front published this position
    RenderRing,     ///< The back sent this packet to GPURender
    // By key: a wait ends with the last signal of its value before its end.
    KernelWake,     ///< A guest thread became runnable, by id
    Semaphore,      ///< A GPU semaphore was written, by address
    ReadRecorded,   ///< A read-back's copy was recorded, by its state's address
    Syncpoint,      ///< A syncpoint got to a value, by its address and that value
    WakeFront,      ///< The position the front waits for was reached, or the back is quiet there
    SpinMutex,      ///< A lock with sleeping waiters was released, by its address
    FenceDone,      ///< A fence somebody waits for ran, by the waiter's flag
    // Any signal.
    AskFlush,       ///< The back and GPURender were asked to submit what is deferred
    WakeBack,       ///< The front woke the back for new entries
    WakeBackRender, ///< GPURender woke the back
    WakeRender,     ///< The back woke GPURender for a packet
    WakeFence,      ///< A fence was queued for the sleeping fencing thread
    FreeFrame,      ///< A presentation frame is free again
    QueueLock,      ///< The host queue's lock was released
    Count,
};

/// Where a thread waits, or what it works on (WorkSite and up).
enum class Site : u8 {
    None,
    FrontQueue,          ///< No command from the guest
    FrontPendingCommand, ///< Channels suspended; ended by a guest command
    FrontPendingList,    ///< ...by the host GPU's copy of a command list
    FrontPendingRelease, ///< ...by a GPU release of the semaphore
    FrontPendingSent,    ///< ...by a release the front sent itself, before it landed
    FrontPendingWord,    ///< ...by the word in memory: stored by a guest thread nobody knows
    FrontDrain,          ///< The back (or GPURender) has to reach a position; detail: DrainSite
    FrontSnapshot,       ///< A command list's copy
    BackQueue,           ///< No entries from the front
    BackSpin,            ///< BackQueue, until it gave up polling and submitted what was deferred
    BackAsked,           ///< BackQueue, until another thread asked for that
    BackJoin,            ///< GPURender has to catch up; detail: code site
    BackLend,            ///< GPURender runs a call for the back; detail: code site
    BackRoom,            ///< GPURender's ring is full
    BackReceived,        ///< Received: a position from the front
    RenderQueue,         ///< No packets from the back
    RenderSpin,          ///< RenderQueue, as BackSpin
    RenderAsked,         ///< RenderQueue, as BackAsked
    RenderReceived,      ///< Received: a packet from the back
    WorkerQueue,         ///< No chunks
    WorkerDrain,         ///< Something waits until the worker ran everything
    PipelineBuild,       ///< A pipeline is not built yet
    SubmitQueue,         ///< The submit thread has nothing to submit
    SubmitRoom,          ///< The worker waits for the submit thread
    QueueLock,           ///< The host queue's lock
    GpuTick,             ///< The host GPU has to pass a tick
    TickRecorded,        ///< A tick has to be submitted first (polled)
    CommandDone,         ///< A guest thread waits until its GPU command ran
    SyncRequest,         ///< A guest thread waits for the GPU threads to run a request
    ReadRecorded,        ///< A read-back's copy has to be recorded
    Syncpoint,           ///< A syncpoint has to reach a value
    SpinMutex,           ///< A cache lock (SpinRecursiveMutex) another thread holds
    FenceDone,           ///< A fence made for it has to run
    ListSync,            ///< The front's command list sync (sync_memory_operations)
    FenceQueue,          ///< The fencing thread has no fence
    PresentQueue,        ///< The present thread has no frame
    PresentFrame,        ///< No free presentation frame
    PresentDone,         ///< The host GPU still reads a presentation frame
    SwapchainImage,      ///< vkAcquireNextImage
    Pacing,              ///< Waiting for a point in time
    SnapshotQueue,       ///< The copier has nothing to copy
    KernelWait,          ///< A host thread waits in the guest kernel
    WorkSite,
    QueueSubmit = WorkSite, ///< vkQueueSubmit; value: the tick
    QueuePresent,           ///< vkQueuePresent
    Composite,              ///< The frame's composite pass is recorded
    FenceRelease,           ///< The fencing thread runs what waited for the host GPU
    ReadBack,               ///< A guest read of GPU-written memory
    Count,
};

/// Where a frame is.
enum class Mark : u8 {
    GuestPresent, ///< The game presented it
    Presented,    ///< vkQueuePresent returned
};

struct Event {
    enum class Kind : u8 {
        Wait,      ///< id: Site; it ended at time and took duration
        Work,      ///< id: Site, as Wait
        Signal,    ///< id: Channel
        Switch,    ///< A guest core changed threads; value: from << 32 | to (0: idle)
        GuestWait, ///< value: a guest thread that now waits; detail: its SVC
        Mark,      ///< id: Mark; value: which frame
    };
    u64 time;
    u64 value;
    u32 duration;
    Kind kind;
    u8 id;
    u16 detail;

    [[nodiscard]] u64 Pack() const {
        return u64{duration} | (static_cast<u64>(kind) << 32) | (u64{id} << 40) |
               (u64{detail} << 48);
    }
    [[nodiscard]] static Event Unpack(u64 time, u64 value, u64 packed) {
        return {time,
                value,
                static_cast<u32>(packed),
                static_cast<Kind>((packed >> 32) & 0xff),
                static_cast<u8>(packed >> 40),
                static_cast<u16>(packed >> 48)};
    }
};

namespace Detail {

/// 0: off. 1: on, between two recordings (waits take their start time). 2: recording.
inline std::atomic<u32> g_state{};

[[nodiscard]] u64 BeginWait(Site site) noexcept;
void EndWait(Site site, u64 start, u64 value, u16 detail) noexcept;
[[nodiscard]] u64 BeginWork() noexcept;
void EndWork(Site site, u64 start, u64 value) noexcept;
void Push(Event::Kind kind, u8 id, u64 value, u16 detail) noexcept;
/// A signal made at `time` (Now), after everything the thread has noted.
void PushSignal(Channel channel, u64 value, u64 time) noexcept;
[[nodiscard]] u64 Now() noexcept;
void SetPending() noexcept;
void EndPending(Site site, u64 value) noexcept;
void SetSvc(u32 svc) noexcept;
void GuestWaits(u32 thread) noexcept;

} // namespace Detail

[[nodiscard]] inline bool Enabled() noexcept {
    return Detail::g_state.load(std::memory_order_relaxed) != 0;
}
[[nodiscard]] inline bool Recording() noexcept {
    return Detail::g_state.load(std::memory_order_relaxed) == 2;
}

/// Reads the switch and starts the analysis thread. Before the emulation's threads start.
void StartSession();
/// Logs what there is and stops. The threads that record may still run.
void StopSession();

/// Tests: records without a session, and what the calling thread recorded.
void StartRecordingForTest(bool on);
[[nodiscard]] std::vector<Event> TakeEventsForTest();

/// With a timed test (nx2_timed_test.h) only the time it measures is recorded.
void SetMeasuring(bool on);
/// Whether every recording made so far has been analysed and logged.
[[nodiscard]] bool Settled();

/// Names the calling thread's part. It has a ring from here on.
void NameThread(Role role);
/// The name and process kind of a guest thread, asked for once per thread (GuestThreadKnown).
void NameGuestThread(u32 thread, std::string name, bool application);
[[nodiscard]] bool GuestThreadKnown(u32 thread) noexcept;
/// What a site's details mean.
void NameDetails(Site site, std::span<const char* const> names);
/// A detail for a code site.
[[nodiscard]] u16 CodeSite(const std::source_location& site) noexcept;

inline void Signal(Channel channel, u64 value = 0) noexcept {
    if (Recording()) [[unlikely]] {
        Detail::Push(Event::Kind::Signal, static_cast<u8>(channel), value, 0);
    }
}
/// The calling thread took something another thread made ready, without a wait: the schedule can't
/// have it earlier. `site` is the wait it would have been.
inline void Received(Site site, u64 value) noexcept {
    if (Recording()) [[unlikely]] {
        Detail::Push(Event::Kind::Wait, static_cast<u8>(site), value, 0);
    }
}
inline void Frame(Mark mark, u64 number) noexcept {
    if (Recording()) [[unlikely]] {
        Detail::Push(Event::Kind::Mark, static_cast<u8>(mark), number, 0);
    }
}

/// The calling thread waits at `site` while this lives. Only around the wait itself.
class WaitScope {
public:
    explicit WaitScope(Site site_, u64 value_ = 0, u16 detail_ = 0) noexcept
        : value{value_}, site{site_}, detail{detail_} {
        Resume();
    }
    ~WaitScope() noexcept {
        Pause();
    }
    WaitScope(const WaitScope&) = delete;
    WaitScope& operator=(const WaitScope&) = delete;

    void Pause() noexcept {
        if (start != 0) [[unlikely]] {
            Detail::EndWait(site, start, value, detail);
            start = 0;
        }
    }
    void Resume() noexcept {
        if (Enabled()) [[unlikely]] {
            start = Detail::BeginWait(site);
        }
    }
    /// What it turned out to wait for.
    void For(u64 value_) noexcept {
        value = value_;
    }
    /// It ends for another reason than `site`'s.
    void Became(Site site_) noexcept {
        site = site_;
    }

private:
    u64 start{};
    u64 value;
    Site site;
    u16 detail;
};

/// The calling thread works on `site` while this lives.
class WorkScope {
public:
    explicit WorkScope(Site site_, u64 value_ = 0) noexcept : value{value_}, site{site_} {
        if (Enabled()) [[unlikely]] {
            start = Detail::BeginWork();
        }
    }
    ~WorkScope() noexcept {
        if (start != 0) [[unlikely]] {
            Detail::EndWork(site, start, value);
        }
    }
    WorkScope(const WorkScope&) = delete;
    WorkScope& operator=(const WorkScope&) = delete;

private:
    u64 start{};
    u64 value;
    Site site;
};

/// A wait of several polls, known by what ends it (the front's suspended channels). Begins with
/// the first PendingWait and ends with PendingOver, on the same thread.
inline void PendingWait() noexcept {
    if (Enabled()) [[unlikely]] {
        Detail::SetPending();
    }
}
inline void PendingOver(Site site, u64 value) noexcept {
    if (Enabled()) [[unlikely]] {
        Detail::EndPending(site, value);
    }
}

// The guest kernel. The scheduler lock is held, or the core is the calling thread's.

inline void GuestSwitch(u32 from, u32 to) noexcept {
    if (Recording()) [[unlikely]] {
        Detail::Push(Event::Kind::Switch, 0, (u64{from} << 32) | to, 0);
    }
}
inline void GuestSvc(u32 svc) noexcept {
    if (Enabled()) [[unlikely]] {
        Detail::SetSvc(svc);
    }
}
inline void GuestState(u32 thread, bool waits, bool runnable) noexcept {
    if (Recording()) [[unlikely]] {
        if (waits) {
            Detail::GuestWaits(thread);
        } else if (runnable) {
            Detail::Push(Event::Kind::Signal, static_cast<u8>(Channel::KernelWake), thread, 0);
        }
    }
}

} // namespace Common::CriticalPath
