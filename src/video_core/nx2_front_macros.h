// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <cstdlib>

#include "common/common_types.h"
#include "video_core/live_switch.h"

namespace VideoCommon::FrontMacros {

/// EDEN_NX2_MACRO_DIRECT=1: the split's front runs 3D macros as one compiled function each
/// (TuringMacroDirect) where it can. Read at every macro call: both ways leave the same state.
[[nodiscard]] inline LiveSwitch& DirectSwitch() {
    static LiveSwitch value{"EDEN_NX2_MACRO_DIRECT"};
    return value;
}

/// EDEN_NX2_MACRO_DIRECT_VERIFY=1: each such call is first run by the interpreter on copies, and
/// what it wrote compared.
[[nodiscard]] inline bool DirectVerify() {
    static const bool verify = [] {
        const char* const value = std::getenv("EDEN_NX2_MACRO_DIRECT_VERIFY");
        return value != nullptr && value[0] == '1';
    }();
    return verify;
}

/// Calls run directly, and with the switch on the ones whose macro is not compiled or that lack
/// something. Only the front writes them.
inline std::atomic<u64> g_direct_calls{};
inline std::atomic<u64> g_other_calls{};

/// Returns the new count.
inline u64 Count(std::atomic<u64>& counter) noexcept {
    const u64 count = counter.load(std::memory_order_relaxed) + 1;
    counter.store(count, std::memory_order_relaxed);
    return count;
}

} // namespace VideoCommon::FrontMacros
