// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <mutex>
#include <vector>

#include "common/common_types.h"

namespace Kernel::Nx2ThreadStats {

/// Estimates how long the guest's own code would need per frame if nothing outside it (the GPU, the
/// display, timers, services) ever made it wait. Every thread carries the longest chain of guest
/// work that led to where it is. Running makes the chain longer; a thread that another guest thread
/// wakes goes on from the longer of the two chains. A wait that something outside ends adds nothing,
/// and the time threads take to wake up is kept apart. Three figures for a window:
/// - the longest chain through wake-ups alone. Too low where threads hand work over through memory
///   or find it done already, too high where one spins with YIELD or WFE;
/// - the same with the order in which threads shared a core or a lock, which may be chance;
/// - the time in which any guest thread was on a core: the frames as they ran, without the gaps.
class GuestChain {
public:
    struct Path {
        static constexpr size_t Slots = 15;
        struct Part {
            u32 thread;
            s64 ticks;
        };
        s64 length{};      ///< Work
        s64 kernel{};      ///< Of it: outside the JIT, in SVCs
        s64 latency{};     ///< Not in it: from wake-ups until the threads ran on their idle cores
        u32 handoffs{};    ///< Changes of thread the chain goes through
        s64 other_parts{}; ///< Work of threads without a slot
        size_t used{};
        std::array<Part, Slots> parts{};

        void Add(u32 thread, s64 ticks, s64 kernel_ticks) {
            length += ticks;
            kernel += kernel_ticks;
            for (size_t i = 0; i < used; ++i) {
                if (parts[i].thread == thread) {
                    parts[i].ticks += ticks;
                    return;
                }
            }
            if (used < Slots) {
                parts[used++] = {thread, ticks};
            } else {
                other_parts += ticks;
            }
        }
    };

    /// A guest thread's place in the chains; under the tracker's lock, but for the tallies.
    struct Node {
        explicit Node(u32 thread_ = 0) : thread{thread_} {}

        u32 thread;
        u32 window{};
        bool running{};
        size_t core{};     ///< Where, while running
        s64 since{};       ///< Running: its chains count up to here
        s64 ready_since{}; ///< 0 unless woken and not run yet
        Path woken;        ///< The longest chain of wake-ups
        Path shared;       ///< ...and of threads sharing a core or a lock
        // Of the time since `since`, from NoteRun.
        std::atomic<s64> jit{};
        std::atomic<s64> excluded{};
    };

    struct Report {
        Path woken;
        Path shared;
        s64 any_running{}; ///< Time in which at least one guest thread was on a core
    };

    /// `from` leaves `core` and `to` gets it; nullptr is the idle thread or a host thread.
    void Switch(size_t core, Node* from, Node* to, s64 now) {
        std::scoped_lock lk{m_mutex};
        // A core lets go of a thread's context before it reports the switch, so another one may
        // have reported the thread as its own by now. That report ended the run here.
        const bool from_here = from != nullptr && from->running && from->core == core;
        if (from_here) {
            Advance(*from, now);
            from->running = false;
            if (--m_running == 0) {
                AddAnyRunning(now);
            }
        }
        if (to == nullptr) {
            return;
        }
        if (to->running) {
            if (to->core != core) {
                Advance(*to, now);
                to->core = core;
            }
            return;
        }
        Renew(*to);
        if (from_here) {
            Inherit(to->shared, from->shared);
        } else if (to->ready_since != 0) {
            const s64 latency = std::max<s64>(now - std::max(to->ready_since, m_window_start), 0);
            to->woken.latency += latency;
            to->shared.latency += latency;
        }
        to->ready_since = 0;
        to->running = true;
        to->core = core;
        to->since = now;
        to->jit.store(0, std::memory_order_relaxed);
        to->excluded.store(0, std::memory_order_relaxed);
        if (m_running++ == 0) {
            m_running_since = now;
        }
    }

    /// `waker` (nullptr: nobody in the guest) ended a wait of `woken`. `lock`: the wait was for a
    /// lock the waker held, which says who came first, not who needed whom.
    void Wake(Node* waker, Node& woken, s64 now, bool lock = false) {
        std::scoped_lock lk{m_mutex};
        if (woken.running) {
            // Woken before it left its core.
            Advance(woken, now);
        } else {
            Renew(woken);
            woken.ready_since = now;
        }
        if (waker != nullptr && waker != &woken && waker->running) {
            Advance(*waker, now);
            Inherit(woken.shared, waker->shared);
            if (!lock) {
                Inherit(woken.woken, waker->woken);
            }
        }
    }

    /// The running node was in the JIT for `jit` ticks, `excluded` of them waiting for something
    /// outside. Only the thread that runs it calls this.
    static void NoteRun(Node& node, s64 jit, s64 excluded) {
        node.jit.fetch_add(jit, std::memory_order_relaxed);
        if (excluded != 0) {
            node.excluded.fetch_add(excluded, std::memory_order_relaxed);
        }
    }

    /// Ends the window and starts the next one. `nodes`: every node there is.
    Report Take(const std::vector<Node*>& nodes, s64 now) {
        std::scoped_lock lk{m_mutex};
        Report report;
        for (Node* const node : nodes) {
            if (node->running) {
                Advance(*node, now);
            }
            if (node->window != m_window) {
                continue;
            }
            if (node->woken.length > report.woken.length) {
                report.woken = node->woken;
            }
            if (node->shared.length > report.shared.length) {
                report.shared = node->shared;
            }
        }
        if (m_running != 0) {
            AddAnyRunning(now);
        }
        report.any_running = m_any_running;
        m_any_running = 0;
        m_window_start = now;
        ++m_window;
        return report;
    }

private:
    void AddAnyRunning(s64 now) {
        m_any_running += std::max<s64>(now - std::max(m_running_since, m_window_start), 0);
    }

    /// Chains from an earlier window start again at nothing.
    void Renew(Node& node) {
        if (node.window != m_window) {
            node.window = m_window;
            node.woken = {};
            node.shared = {};
        }
    }

    /// Up to `limit` of a tally; the rest belongs to time not counted yet.
    static s64 Use(std::atomic<s64>& tally, s64 limit) {
        const s64 used = std::min(tally.load(std::memory_order_relaxed), limit);
        tally.fetch_sub(used, std::memory_order_relaxed);
        return used;
    }

    void Advance(Node& node, s64 now) {
        Renew(node);
        const s64 ran = std::max<s64>(now - std::max(node.since, m_window_start), 0);
        const s64 jit = Use(node.jit, ran);
        const s64 work = ran - Use(node.excluded, ran);
        const s64 kernel = std::min(ran - jit, work);
        if (work > 0) {
            node.woken.Add(node.thread, work, kernel);
            node.shared.Add(node.thread, work, kernel);
        }
        node.since = std::max(node.since, now);
    }

    static void Inherit(Path& to, const Path& from) {
        if (from.length > to.length) {
            to = from;
            ++to.handoffs;
        }
    }

    std::mutex m_mutex;
    u32 m_window{1};
    s64 m_window_start{};
    s64 m_any_running{};
    s64 m_running_since{};
    size_t m_running{};
};

} // namespace Kernel::Nx2ThreadStats
