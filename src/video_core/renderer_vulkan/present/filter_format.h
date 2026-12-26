// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>

#include "common/common_types.h"
#include "video_core/live_switch.h"

namespace Vulkan {

/// EDEN_NX2_PRESENT_10BIT=1: FXAA and FSR 3 draw an opaque SDR layer to images with 10 bits a
/// channel instead of 16 bit floats: half the memory traffic at the output's size.
[[nodiscard]] inline VideoCommon::LiveSwitch& Present10BitSwitch() {
    static VideoCommon::LiveSwitch value{"EDEN_NX2_PRESENT_10BIT"};
    return value;
}

/// Layers FXAA or FSR 3 drew that way.
inline std::atomic<u64> g_present_10bit_layers{};

} // namespace Vulkan
