// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <charconv>
#include <chrono>
#include <optional>
#include <string_view>

namespace Service::IpcLatency {

using Clock = std::chrono::steady_clock;
using Microseconds = std::chrono::microseconds;

inline Microseconds Threshold(const char* setting) {
    if (!setting) {
        return {};
    }
    const std::string_view text{setting};
    Microseconds::rep value{};
    const auto end = text.data() + text.size();
    const auto [ptr, error] = std::from_chars(text.data(), end, value);
    if (error != std::errc{} || ptr != end || value <= 0) {
        return {};
    }
    return Microseconds{value};
}

// Bound the contribution of latency tracing to the shared log, even with a low threshold.
class TraceBudget {
public:
    static constexpr unsigned Limit = 4096;

    bool HasSpace() const {
        return remaining.load(std::memory_order_relaxed) != 0;
    }

    // Return the number of slots left after this record, or nullopt if already full.
    std::optional<unsigned> TryReserve() {
        auto slots = remaining.load(std::memory_order_relaxed);
        while (slots != 0) {
            if (remaining.compare_exchange_weak(slots, slots - 1, std::memory_order_relaxed)) {
                return slots - 1;
            }
        }
        return std::nullopt;
    }

private:
    std::atomic<unsigned> remaining{Limit};
};

struct Sample {
    Microseconds lock;
    Microseconds dispatch;
};

inline std::optional<Sample> Measure(Microseconds threshold, Clock::time_point start,
                                     Clock::time_point locked, Clock::time_point finish) {
    const auto total = std::chrono::duration_cast<Microseconds>(finish - start);
    if (threshold.count() == 0 || total < threshold) {
        return std::nullopt;
    }
    const auto lock = std::chrono::duration_cast<Microseconds>(locked - start);
    return Sample{lock, total - lock};
}

} // namespace Service::IpcLatency
