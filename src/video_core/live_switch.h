// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <cstdlib>

namespace VideoCommon {

/// An off-by-default switch, read from the environment once (`name`=1), that EDEN_NX2_AB_CYCLE can
/// flip in a running game (Vulkan::FlipSwitches). On() is a plain load.
class LiveSwitch {
public:
    explicit LiveSwitch(const char* name) {
        const char* const value = std::getenv(name);
        on.store(value != nullptr && value[0] == '1', std::memory_order_relaxed);
    }

    [[nodiscard]] bool On() const noexcept {
        return on.load(std::memory_order_relaxed);
    }

    void Set(bool value) noexcept {
        on.store(value, std::memory_order_relaxed);
    }

private:
    std::atomic<bool> on;
};

} // namespace VideoCommon
