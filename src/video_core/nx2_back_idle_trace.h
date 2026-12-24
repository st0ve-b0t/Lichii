// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <span>

#include "common/common_types.h"

// EDEN_NX2_BACK_IDLE_TRACE=1: what the GPU thread (the split's front) does while the back has
// nothing to execute. The front logs its state changes into a ring; when the back gets work again
// it splits the time it waited by the state in effect.
namespace VideoCommon::BackIdleTrace {

enum class FrontState : u8 {
    Parse,            ///< Handling a command, parsing or resuming channels
    Drain,            ///< Waiting for the back (GpuSplit::Drain, WaitFor)
    Writers,          ///< Waiting for the back to run the writers of a GPU-written command list
    PendingSemaphore, ///< Channels suspended on semaphore acquires
    PendingCopy,      ///< ...one of them on the host GPU's copy of a command list
    QueueEmpty,       ///< Waiting for the guest to submit
    Unknown,          ///< Older than the oldest state change in the ring
    Count,
};

using StateNs = std::array<u64, static_cast<size_t>(FrontState::Count)>;

/// A state change: (nanoseconds << 3) | state.
constexpr u64 Pack(u64 ns, FrontState state) {
    return (ns << 3) | static_cast<u64>(state);
}

/// Adds [begin, end) to `out` by the state in effect, each change holding until the next.
/// `changes` are oldest first; time before the first is Unknown.
void SplitIdle(std::span<const u64> changes, u64 begin, u64 end, StateNs& out);

inline bool Enabled() {
    static const bool enabled = [] {
        const char* value = std::getenv("EDEN_NX2_BACK_IDLE_TRACE");
        return value != nullptr && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

u64 Now();

/// GPU thread: sets the front's state and returns the one before (Count on other threads).
FrontState SwapFrontState(FrontState state);

inline void SetFrontState(FrontState state) {
    if (Enabled()) {
        SwapFrontState(state);
    }
}

/// The front is in `state` while this lives.
class FrontWait {
public:
    explicit FrontWait(FrontState state)
        : previous{Enabled() ? SwapFrontState(state) : FrontState::Count} {}
    ~FrontWait() {
        if (previous != FrontState::Count) {
            SwapFrontState(previous);
        }
    }
    FrontWait(const FrontWait&) = delete;
    FrontWait& operator=(const FrontWait&) = delete;

private:
    FrontState previous;
};

/// What gave the front something to send again, and so ended a wait of the back.
enum class Progress : u8 {
    Submission,   ///< The guest submitted command lists
    OtherCommand, ///< ...or another command (a map, a flush, a frame's end)
    Word,         ///< A suspended channel's semaphore word met it in memory: mostly guest CPU stores
    Release,      ///< A GPU release met a suspended channel's acquire
    Sent,         ///< ...or one the front sent itself did, before it landed
    ListCopy,     ///< The host GPU finished copying a command list
    Count,
};

struct ProgressEvent {
    u64 ns;
    u64 address; ///< The semaphore of Word and Release, else 0
    Progress kind;
};

/// The last event in [begin, end], or none: the front only sent work of its own (a fence kick).
/// `events` are oldest first.
std::optional<ProgressEvent> EndOf(std::span<const ProgressEvent> events, u64 begin, u64 end);

/// How long the host GPU had work in [begin, end). `changes` are (ns << 1) | busy, oldest first;
/// before the first the state is the opposite of the first's.
u64 BusyNs(std::span<const u64> changes, u64 begin, u64 end);

/// GPU thread: something came in or a suspended channel moved.
void NoteProgress(Progress kind, u64 address = 0);
/// The scheduler sent the work that signals `tick`; the host GPU is known to have passed it.
void NoteGpuWork(u64 tick);
void NoteGpuDone(u64 tick);
/// A guest thread got the bytes of a read-back, or presented: what may let the guest go on.
void NoteGuestEvent();

/// Back thread: it had nothing to execute from `begin` to `end` (Now). Logs every 10 s.
void NoteBackIdle(u64 begin, u64 end);

} // namespace VideoCommon::BackIdleTrace
