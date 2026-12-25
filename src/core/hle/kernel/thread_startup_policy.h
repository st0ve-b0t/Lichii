// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <chrono>
#include "common/common_types.h"

namespace Kernel {

inline constexpr u64 MarioTennisFeverProgramId = 0x0400D4201C6EA000ULL;
inline constexpr auto StartupGraceLimit = std::chrono::milliseconds{20};
inline constexpr s64 StartupSleepNanoseconds = 50'000;

inline constexpr u64 PokemonSwordProgramId = 0x0100ABF008968000ULL;
inline constexpr u64 PokemonShieldProgramId = 0x01008DB008C2C000ULL;
// The first eight bytes of the 1.3.2 main module build ids.
inline constexpr u64 PokemonSword132BuildId = 0xA3B75BCD3311385AULL;
inline constexpr u64 PokemonShield132BuildId = 0xA16802625E7826BFULL;

// Sword/Shield start their save worker on the starting thread's core at its priority, then poll
// for it without entering the kernel (#3207). Horizon never runs the worker until the poller
// blocks, so the save hangs whenever the poll starts first; hardware loses this race too, rarely.
constexpr bool NeedsStarvedWorkerSlices(u64 program_id, u64 build_id, s32 caller_core,
                                        s32 caller_priority, s32 worker_core,
                                        s32 worker_priority) {
    const bool sword = program_id == PokemonSwordProgramId && build_id == PokemonSword132BuildId;
    const bool shield = program_id == PokemonShieldProgramId && build_id == PokemonShield132BuildId;
    const bool gated = sword || shield;
    return gated && caller_core >= 0 && caller_core == worker_core &&
           caller_priority == worker_priority;
}

// Moves the front thread of a core's queue behind its priority's other threads when any of them
// is a worker it started. This has no time limit: a pause or a stalled host would use it up in the
// middle of a save. Returns the moved thread.
template <typename Queue, typename Member>
Member* SliceStarvedWorker(Queue& queue, s32 core) {
    Member* const top = queue.GetScheduledFront(core);
    if (top == nullptr) {
        return nullptr;
    }
    for (Member* next = queue.GetScheduledNext(core, top);
         next != nullptr && next->GetPriority() == top->GetPriority();
         next = queue.GetScheduledNext(core, next)) {
        if (next->IsStarvedWorkerOf(top->GetThreadId())) {
            queue.MoveToScheduledBack(top);
            return top;
        }
    }
    return nullptr;
}

constexpr bool NeedsStartupGrace(u64 program_id, s32 caller_core, s32 caller_priority,
                                 s32 worker_core, s32 worker_priority) {
    return program_id == MarioTennisFeverProgramId && caller_core >= 0 &&
           caller_core == worker_core && worker_priority > caller_priority;
}

constexpr bool ShouldWaitForStartup(bool runnable, bool waiting_on_mutex, bool terminating,
                                    std::chrono::steady_clock::duration elapsed) {
    return !terminating && elapsed < StartupGraceLimit && (runnable || waiting_on_mutex);
}

} // namespace Kernel
