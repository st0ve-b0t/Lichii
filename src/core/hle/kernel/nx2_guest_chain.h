// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <mutex>
#include <vector>

#include "common/common_types.h"

namespace Kernel::Nx2ThreadStats {

/// How long the guest's own code would need per frame if nothing outside it (the GPU, the display,
/// timers, services) ever made it wait. Every thread carries the longest chain of guest work that
/// led to where it is. Running makes the chain longer; a thread woken by another guest thread, or
/// taking over a core from one, goes on from the longer of the two chains. A wait that something
/// outside ends adds nothing. The longest chain of a window, divided by its frames, is the frame
/// time the guest alone allows.
///
/// It is a lower bound: a thread that finds its result ready, or polls memory for it, leaves no
/// trace here. The time in which any guest thread ran is the upper bound: a chain can't be longer.
class GuestChain {
public:
    struct Path {
        static constexpr size_t Slots = 15;
        struct Part {
            u32 thread;
            s64 ticks;
        };
        s64 length{};
        s64 latency{};      ///< Of it: from a wake-up until the thread ran on its idle core
        u32 handoffs{};     ///< Wake-ups and core changes the chain goes through
        s64 other_parts{};  ///< Of it: threads without a slot
        size_t used{};
        std::array<Part, Slots> parts{};

        void Add(u32 thread, s64 ticks) {
            length += ticks;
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

    /// A guest thread's place in the chains; under the tracker's lock.
    struct Node {
        u32 thread{};
        u32 window{};
        bool running{};
        s64 since{};       ///< Running: its chain counts up to here
        s64 ready_since{}; ///< 0 unless woken and not run yet
        s64 excluded{};    ///< Time since `since` that waited for the GPU after all
        Path path;
    };

    struct Report {
        Path longest;
        s64 any_running{}; ///< Time in which at least one guest thread was on a core
    };

    /// `from` leaves a core and `to` gets it; nullptr is the idle thread or a host thread.
    void Switch(Node* from, Node* to, s64 now) {
        std::scoped_lock lk{m_mutex};
        if (from != nullptr && from->running) {
            Advance(*from, now);
            from->running = false;
            if (--m_running == 0) {
                m_any_running += now - std::max(m_running_since, m_window_start);
            }
        }
        if (to == nullptr || to->running) {
            return;
        }
        Renew(*to);
        if (from != nullptr) {
            Inherit(*to, *from);
        } else if (to->ready_since != 0) {
            const s64 latency = std::max<s64>(now - std::max(to->ready_since, m_window_start), 0);
            to->path.length += latency;
            to->path.latency += latency;
        }
        to->ready_since = 0;
        to->running = true;
        to->since = now;
        to->excluded = 0;
        if (m_running++ == 0) {
            m_running_since = now;
        }
    }

    /// `waker` (nullptr: nobody in the guest) ended a wait of `woken`.
    void Wake(Node* waker, Node& woken, s64 now) {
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
            Inherit(woken, *waker);
        }
    }

    /// `ticks` of the running node's time went into waiting for something outside.
    void Exclude(Node& node, s64 ticks) {
        std::scoped_lock lk{m_mutex};
        node.excluded += ticks;
    }

    /// Ends the window and starts the next one. `nodes`: every node there is.
    Report Take(const std::vector<Node*>& nodes, s64 now) {
        std::scoped_lock lk{m_mutex};
        Report report;
        for (Node* const node : nodes) {
            if (node->running) {
                Advance(*node, now);
            }
            if (node->window == m_window && node->path.length > report.longest.length) {
                report.longest = node->path;
            }
        }
        if (m_running != 0) {
            m_any_running += now - std::max(m_running_since, m_window_start);
        }
        report.any_running = m_any_running;
        m_any_running = 0;
        m_window_start = now;
        ++m_window;
        return report;
    }

private:
    /// A chain from an earlier window starts again at nothing.
    void Renew(Node& node) {
        if (node.window != m_window) {
            node.window = m_window;
            node.path = {};
        }
    }

    void Advance(Node& node, s64 now) {
        Renew(node);
        const s64 ran = now - std::max(node.since, m_window_start) - node.excluded;
        if (ran > 0) {
            node.path.Add(node.thread, ran);
        }
        node.since = std::max(node.since, now);
        node.excluded = 0;
    }

    void Inherit(Node& to, const Node& from) {
        if (from.window == m_window && from.path.length > to.path.length) {
            to.path = from.path;
            ++to.path.handoffs;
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
