// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstring>

#include "common/common_types.h"

// EDEN_NX2_LEND_STATS: the GPU back's waits for GPURender, by site. The table needs nothing of
// the renderer, so the unit tests reach it (tests/video_core/nx2_lend_stats.cpp). Off by default;
// with the switch off nothing here runs.
//
// One writer (the back) notes waits. The reader snapshots while the back may still be running,
// so every field is a relaxed atomic. A wait noted during a take may land in the next window.
// A row is kept if any field moved, so a torn snapshot does not drop the other fields. Indices
// stay inside the table, so a race cannot crash.

namespace VideoCommon::Nx2LendStats {

inline constexpr std::size_t MaxWaitRows = 64;

enum class WaitKind : u8 { Lend, Join, Guard };

inline constexpr const char* KindName(WaitKind kind) noexcept {
    switch (kind) {
    case WaitKind::Lend:
        return "lend";
    case WaitKind::Join:
        return "join";
    case WaitKind::Guard:
        return "guard";
    }
    return "wait";
}

/// One site's waits. `*_logged`: what the last line already reported.
struct WaitRow {
    std::atomic<const char*> file{};
    std::atomic<const char*> function{};
    std::atomic<u32> line{};
    std::atomic<u8> kind{};
    std::atomic<u64> count{};
    std::atomic<u64> called_atomic_wait{};
    std::atomic<u64> ns{};
    std::atomic<u64> longest_ns{};
    std::atomic<u64> count_logged{};
    std::atomic<u64> called_atomic_wait_logged{};
    std::atomic<u64> ns_logged{};
};

/// One site's waits since the last line. Pointers name the row; they stay valid for the run.
struct WaitDelta {
    const WaitRow* row{};
    u64 count{};
    u64 called_atomic_wait{};
    u64 ns{};
    u64 longest_ns{};
};

class WaitTable {
public:
    using Deltas = std::array<WaitDelta, MaxWaitRows + 1>;

    /// The writer: one wait of `ns` at (`file`, `function`, `line`, `kind`);
    /// `called_atomic_wait`: the wait reached `atomic::wait`.
    void Note(const char* file, const char* function, u32 line, WaitKind kind, u64 ns,
              bool called_atomic_wait) noexcept {
        WaitRow& row = Find(file, function, line, kind);
        row.count.fetch_add(1, std::memory_order_relaxed);
        if (called_atomic_wait) {
            row.called_atomic_wait.fetch_add(1, std::memory_order_relaxed);
        }
        row.ns.fetch_add(ns, std::memory_order_relaxed);
        u64 longest = row.longest_ns.load(std::memory_order_relaxed);
        while (ns > longest &&
               !row.longest_ns.compare_exchange_weak(longest, ns, std::memory_order_relaxed)) {
        }
    }

    /// The reader: collect the sites with any field moved since the last Take into `out`;
    /// returns how many. Marks them reported. Does not sort.
    [[nodiscard]] std::size_t Take(Deltas& out) noexcept {
        std::size_t taken = 0;
        const auto take = [&](WaitRow& row) {
            const u64 count = row.count.load(std::memory_order_relaxed);
            const u64 called_atomic_wait = row.called_atomic_wait.load(std::memory_order_relaxed);
            const u64 ns = row.ns.load(std::memory_order_relaxed);
            const u64 count_logged = row.count_logged.load(std::memory_order_relaxed);
            const u64 called_logged =
                row.called_atomic_wait_logged.load(std::memory_order_relaxed);
            const u64 ns_logged = row.ns_logged.load(std::memory_order_relaxed);
            const WaitDelta delta{&row, count >= count_logged ? count - count_logged : 0,
                                  called_atomic_wait >= called_logged
                                      ? called_atomic_wait - called_logged
                                      : 0,
                                  ns >= ns_logged ? ns - ns_logged : 0,
                                  row.longest_ns.exchange(0, std::memory_order_relaxed)};
            row.count_logged.store(count, std::memory_order_relaxed);
            row.called_atomic_wait_logged.store(called_atomic_wait, std::memory_order_relaxed);
            row.ns_logged.store(ns, std::memory_order_relaxed);
            if (delta.count != 0 || delta.called_atomic_wait != 0 || delta.ns != 0 ||
                delta.longest_ns != 0) {
                out[taken++] = delta;
            }
        };
        const std::size_t n = used.load(std::memory_order_acquire);
        const std::size_t limit = n < MaxWaitRows ? n : MaxWaitRows;
        for (std::size_t i = 0; i < limit; ++i) {
            take(rows[i]);
        }
        take(rest);
        return taken;
    }

    static void SortByTime(Deltas& deltas, std::size_t count) {
        std::sort(deltas.begin(), deltas.begin() + static_cast<std::ptrdiff_t>(count),
                  [](const WaitDelta& a, const WaitDelta& b) { return a.ns > b.ns; });
    }

    [[nodiscard]] bool IsRest(const WaitRow* row) const noexcept {
        return row == &rest;
    }

    void Reset() noexcept {
        const std::size_t n = used.load(std::memory_order_relaxed);
        const std::size_t limit = n < MaxWaitRows ? n : MaxWaitRows;
        for (std::size_t i = 0; i < limit; ++i) {
            Clear(rows[i]);
        }
        Clear(rest);
        used.store(0, std::memory_order_release);
    }

private:
    static void Clear(WaitRow& row) noexcept {
        row.file.store(nullptr, std::memory_order_relaxed);
        row.function.store(nullptr, std::memory_order_relaxed);
        row.line.store(0, std::memory_order_relaxed);
        row.kind.store(0, std::memory_order_relaxed);
        row.count.store(0, std::memory_order_relaxed);
        row.called_atomic_wait.store(0, std::memory_order_relaxed);
        row.ns.store(0, std::memory_order_relaxed);
        row.longest_ns.store(0, std::memory_order_relaxed);
        row.count_logged.store(0, std::memory_order_relaxed);
        row.called_atomic_wait_logged.store(0, std::memory_order_relaxed);
        row.ns_logged.store(0, std::memory_order_relaxed);
    }

    [[nodiscard]] static bool SameFile(const char* a, const char* b) noexcept {
        if (a == b) {
            return true;
        }
        if (a == nullptr || b == nullptr) {
            return false;
        }
        return std::strcmp(a, b) == 0;
    }

    [[nodiscard]] WaitRow& Find(const char* file, const char* function, u32 line,
                                WaitKind kind) noexcept {
        const std::size_t n = used.load(std::memory_order_relaxed);
        const std::size_t limit = n < MaxWaitRows ? n : MaxWaitRows;
        for (std::size_t i = 0; i < limit; ++i) {
            WaitRow& row = rows[i];
            if (row.line.load(std::memory_order_relaxed) == line &&
                row.kind.load(std::memory_order_relaxed) == static_cast<u8>(kind) &&
                SameFile(row.file.load(std::memory_order_relaxed), file)) {
                return row;
            }
        }
        if (n < MaxWaitRows) {
            WaitRow& row = rows[n];
            row.file.store(file, std::memory_order_relaxed);
            row.function.store(function, std::memory_order_relaxed);
            row.line.store(line, std::memory_order_relaxed);
            row.kind.store(static_cast<u8>(kind), std::memory_order_relaxed);
            used.store(n + 1, std::memory_order_release);
            return row;
        }
        return rest;
    }

    std::array<WaitRow, MaxWaitRows> rows{};
    WaitRow rest{};
    std::atomic<std::size_t> used{};
};

inline std::atomic<bool> g_enabled{};

[[nodiscard]] inline bool Enabled() noexcept {
    return g_enabled.load(std::memory_order_relaxed);
}

inline void SetEnabled(bool on) noexcept {
    g_enabled.store(on, std::memory_order_relaxed);
}

} // namespace VideoCommon::Nx2LendStats
