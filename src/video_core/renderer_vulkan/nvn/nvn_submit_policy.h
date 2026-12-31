// SPDX-FileCopyrightText: Copyright 2026 Vortex727 (FUKKO)
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <charconv>
#include <string_view>
#include <vector>

#include "common/common_types.h"

namespace Vulkan::Nvn {

/// Test build only. "0,15,271" as numbers, or nothing at all when a part isn't one.
[[nodiscard]] inline std::vector<u32> ParseModeOrder(std::string_view text) {
    std::vector<u32> order;
    while (!text.empty()) {
        const size_t length = (std::min)(text.find(','), text.size());
        u32 mode = 0;
        const char* const end = text.data() + length;
        const auto result = std::from_chars(text.data(), end, mode);
        if (result.ec != std::errc{} || result.ptr != end) {
            return {};
        }
        order.push_back(mode);
        text.remove_prefix((std::min)(length + 1, text.size()));
    }
    return order;
}

[[nodiscard]] constexpr bool SubmitAtEventWait(u64 entries, u64 submitted, u64 completed) {
    return entries >= 4 && (submitted <= completed || submitted - completed <= 3);
}

/// The guest waits for a fence, so what comes before it shouldn't wait for the present. Not worth a
/// submit of its own when no earlier submission has work in the batch.
[[nodiscard]] constexpr bool SubmitAtGuestFence(bool mario_kart_world, bool enabled,
                                                bool earlier_work) {
    return mario_kart_world || (enabled && earlier_work);
}

[[nodiscard]] constexpr bool ReadyBatchDue(u64 age_us, u64 submitted, u64 completed,
                                             u64 first_us, u64 interval_us) {
    return age_us >= (submitted <= completed ? first_us : interval_us);
}

[[nodiscard]] constexpr u64 BusySubmitDelayUs(bool mario_kart_world, u64 backlog) {
    if (!mario_kart_world) {
        return 4000;
    }
    return backlog <= 3 ? 2000 : 8000;
}

[[nodiscard]] constexpr bool CoalescedEarlySubmitDue(u32 pieces, u64 elapsed_us, u64 normal_us,
                                                      u64 pass_us, bool pass_open, bool shadows) {
    if (pieces >= 2) {
        normal_us = (std::max<u64>)(normal_us, 3500);
    }
    if (pass_open || shadows) {
        if (pass_us == 0) {
            return false;
        }
        normal_us = (std::max)(normal_us, pass_us);
    }
    return elapsed_us >= normal_us;
}

[[nodiscard]] constexpr bool IdleSubmitDue(u64 elapsed_us, u64 idle_us, bool pass_open,
                                           bool shadows) {
    if (idle_us == 0) {
        return false;
    }
    return elapsed_us >= (pass_open || shadows ? idle_us + idle_us / 2 : idle_us);
}

}
