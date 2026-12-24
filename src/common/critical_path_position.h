// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <utility>

#include "common/common_types.h"
#include "common/critical_path.h"

namespace Common::CriticalPath {

/// Tells which of several threads let a thread go that polls their positions (the split's front).
/// The poller sees a position at once, so whoever moves one takes the time before the store, and
/// notes afterwards whether it was that store that ended the wait: a poller that goes on first
/// changes nothing about it.
class PositionWatch {
public:
    static constexpr u64 None = ~u64{0};

    /// The poller begins to wait for `target` (below 2^63); `flag` is for the movers' test.
    void Begin(u64 target, bool flag) noexcept {
        word.store((target << 1) | (flag ? 1 : 0), std::memory_order_seq_cst);
    }
    void End() noexcept {
        word.store(None, std::memory_order_relaxed);
    }

    /// Around a store that may let the poller go. `reached(target, flag)` reads the positions; it
    /// is false where this store has no part in it. Done only after a store that moved something.
    template <typename Reached>
    class Move {
    public:
        Move(const PositionWatch& watch_, Reached reached_) noexcept
            : watch{watch_}, reached{std::move(reached_)} {
            if (!Recording()) [[likely]] {
                return;
            }
            time = Detail::Now();
            seen = watch.word.load(std::memory_order_seq_cst);
            was_reached = seen != None && reached(seen >> 1, (seen & 1) != 0);
        }
        Move(const Move&) = delete;
        Move& operator=(const Move&) = delete;

        void Done() noexcept {
            if (time == 0) [[likely]] {
                return;
            }
            // A wait that began meanwhile may have looked before the store.
            const u64 wait = seen != None ? seen : watch.word.load(std::memory_order_seq_cst);
            if (wait != None && !was_reached && reached(wait >> 1, (wait & 1) != 0)) {
                Detail::PushSignal(Channel::WakeFront, wait >> 1, time);
            }
        }

    private:
        const PositionWatch& watch;
        Reached reached;
        u64 time{};
        u64 seen{None};
        bool was_reached{};
    };

private:
    std::atomic<u64> word{None};
};

} // namespace Common::CriticalPath
