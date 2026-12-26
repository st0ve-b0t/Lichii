// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2014 Citra Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <memory>
#include <optional>
#include <string_view>
#include "common/common_types.h"

namespace Core {
class System;
}

namespace Core::Frontend {
class EmuWindow;
}

namespace Tegra {
class GPU;
}

namespace VideoCore {

class RendererBase;

/// Why the last CreateGPU gave no GPU, as far as the renderer knows.
struct StartFailure {
    std::string_view vulkan_error; ///< A VkResult's name
    std::optional<u32> graphics_cards;
};
inline StartFailure g_start_failure;

/// Whether Tegra::DmaPusher::ReportBadCommands reports, and the pushers keep what it needs. The
/// desktop frontend sets it before a game starts, in the builds that record stalls: not in stable
/// ones.
inline std::atomic<bool> g_reports_bad_commands{};

void CreateGPU(std::optional<Tegra::GPU>& gpu, Core::Frontend::EmuWindow& emu_window,
               Core::System& system, u64 program_id);

} // namespace VideoCore
