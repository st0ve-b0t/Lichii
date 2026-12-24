// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Internal to common/thread.cpp and its tests: the CPU reservation with its thread listing,
// ownership checks, mask reads and mask writes passed in, so that tests can make each fail.

#pragma once

#if defined(__linux__) && !defined(__ANDROID__)

#include <cstddef>
#include <optional>
#include <span>
#include <string_view>

#include <sched.h>

#include "common/common_types.h"
#include "common/thread.h"

namespace Common::detail {

/// How a reservation lists the process's threads, tells whether an id is one of them, and reads
/// and writes their masks. The public functions use the process's own (/proc/self/task through
/// opendir and readdir, tgkill with signal 0, sched_getaffinity and sched_setaffinity), which make
/// no C++ allocation; tests pass one that fails or throws on purpose. Plain function pointers and a
/// context, so that nothing allocates to call them. Preconditions: `list`, `owner`, `read` and
/// `write` are not null (they are not checked); `context` is passed to each as is, and may be null.
enum class AffinityRead : u8 { Read, Exited, Failed };
enum class AffinityWrite : u8 { Set, Exited, Failed };
/// Own: a thread of this process. Gone: no such thread (ESRCH): it exited, and the id may since
/// name another process's thread. Unknown: the check failed otherwise (a syscall filter's EPERM),
/// so nothing is known about the id and it is neither read nor written.
enum class ThreadOwnership : u8 { Own, Gone, Unknown };
struct ThreadAccess {
    /// Calls `visit(visit_context, tid)` with every thread id; false if the listing failed.
    bool (*list)(void* context, void (*visit)(void*, int), void* visit_context);
    /// Whether `tid` is a thread of this process.
    ThreadOwnership (*owner)(void* context, int tid);
    /// Reads a thread's mask into `mask` (a cpu_set_t of `size` bytes).
    AffinityRead (*read)(void* context, int tid, void* mask, std::size_t size);
    /// Sets a thread's mask from `mask` (a cpu_set_t of `size` bytes).
    AffinityWrite (*write)(void* context, int tid, const void* mask, std::size_t size);
    void* context;
};

/// The reservation's whole record of a thread: the CPUs it took from it, `before` without `left`
/// (what the thread's mask was right before it was narrowed, and what it was left with).
[[nodiscard]] inline cpu_set_t TakenCpus(const cpu_set_t& before, const cpu_set_t& left) noexcept {
    cpu_set_t taken;
    CPU_ZERO(&taken);
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
        if (CPU_ISSET(cpu, &before) && !CPU_ISSET(cpu, &left)) {
            CPU_SET(cpu, &taken);
        }
    }
    return taken;
}

/// The one restore rule: a thread's mask at release, `current`, with what was taken from it given
/// back. A thread left as it was narrowed gets its mask from before; one that changed its own
/// keeps that choice plus exactly the CPUs taken; nothing it neither had nor has is added.
[[nodiscard]] inline cpu_set_t RestoredMask(const cpu_set_t& current,
                                            const cpu_set_t& taken) noexcept {
    cpu_set_t restored;
    CPU_OR(&restored, &current, &taken);
    return restored;
}

/// The mask a thread should have while the GPU pins are kept (EDEN_NX2_KEEP_GPU_PINS): its role's
/// mask if it pinned itself, and otherwise its own without the back's CPUs. A thread with only the
/// back's CPUs is left as it is, as by the reservation.
[[nodiscard]] inline cpu_set_t KeptMask(const cpu_set_t& current, const cpu_set_t* role,
                                        const cpu_set_t& back) noexcept {
    if (role != nullptr) {
        return *role;
    }
    cpu_set_t shared;
    CPU_AND(&shared, &current, &back);
    cpu_set_t kept;
    CPU_XOR(&kept, &current, &shared);
    return CPU_COUNT(&kept) != 0 ? kept : current;
}

/// The mask a thread gets while PinHold `hold` is in force, whatever it had, as GameMode does it.
/// `all`: every CPU the process started with. `role`: the mask its own pin gave it, or null.
[[nodiscard]] inline cpu_set_t HeldMask(PinHold hold, bool is_back, const cpu_set_t* role,
                                        const cpu_set_t& back, const cpu_set_t& all) noexcept {
    if (hold == PinHold::Free) {
        return all;
    }
    if (is_back) {
        return back;
    }
    if (hold == PinHold::Plan && role != nullptr) {
        return *role;
    }
    return KeptMask(all, nullptr, back);
}

/// The state and the CPU it last ran on from a thread's /proc stat line, whose name may hold
/// spaces and parentheses; '?' and -1 if it can't be read.
struct ThreadStat {
    char state = '?';
    int cpu = -1;
};
[[nodiscard]] ThreadStat ParseThreadStat(std::string_view line) noexcept;

[[nodiscard]] ThreadAccess ProcessThreadAccess() noexcept;
/// As the public functions; neither throws. A listing that fails is tried again (up to three
/// times); an exception from `access` ends that walk at once, without a retry, and is handled as
/// a failure of the walk: before any thread is narrowed nothing is changed, after it the
/// reservation is undone (see ReserveCpusForCurrentThread).
std::optional<size_t> ReserveCpusForCurrentThread(std::span<const u32> cpus,
                                                  const ThreadAccess& access) noexcept;
void ReleaseReservedCpus(const ThreadAccess& access) noexcept;

} // namespace Common::detail

#endif
