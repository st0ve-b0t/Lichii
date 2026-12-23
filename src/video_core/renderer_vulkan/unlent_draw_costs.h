// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstddef>
#include <cstdlib>

#include "common/common_types.h"

namespace Vulkan {

/// Whether an off-by-default draw switch is on (`name`=1).
[[nodiscard]] inline bool DrawSwitchOn(const char* name) {
    const char* const value = std::getenv(name);
    return value != nullptr && value[0] == '1';
}

/// EDEN_NX2_UNLENT_IMAGES_ACROSS_FRAMES=1: an unlent draw takes the image descriptors its pipeline
/// resolved for the same handles in an earlier frame, not only in this one.
[[nodiscard]] inline bool UnlentImagesAcrossFrames() {
    static const bool on = DrawSwitchOn("EDEN_NX2_UNLENT_IMAGES_ACROSS_FRAMES");
    return on;
}

/// EDEN_NX2_UNLENT_INPUT_DEDUP=1: an unlent draw that only moved its vertex buffers does not
/// record the vertex input the command buffer already has.
[[nodiscard]] inline bool UnlentInputDedup() {
    static const bool on = DrawSwitchOn("EDEN_NX2_UNLENT_INPUT_DEDUP");
    return on;
}

/// EDEN_NX2_UNLENT_DYNAMIC_SKIP=1: an unlent draw with none of the flags UpdateDynamicStates reads
/// leaves it at once.
[[nodiscard]] inline bool UnlentDynamicSkip() {
    static const bool on = DrawSwitchOn("EDEN_NX2_UNLENT_DYNAMIC_SKIP");
    return on;
}

/// Why an unlent draw resolved its image descriptors in full: the last check an entry with its
/// handles failed.
enum class ImageMiss : u8 {
    Uncacheable,
    Handles, ///< no entry holds these handles
    Frame,   ///< resolved in an earlier frame (the switch above is off)
    Tables,  ///< a view was removed, a scale changed or a header table was bound or invalidated
    Headers, ///< a texture or sampler header changed in guest memory
    Upload,  ///< an image needs an upload or a newer alias
    Count,
};

/// What unlent draws did on GPURender, the only thread that counts and reads it.
struct UnlentDrawCosts {
    u64 draws{};
    u64 image_hits{};
    u64 image_hits_across_frames{};
    std::array<u64, static_cast<size_t>(ImageMiss::Count)> image_misses{};
    u64 inputs_recorded{};
    u64 inputs_repeated{}; ///< the same input again, left out with the switch on
    u64 dynamic_unchanged{}; ///< nothing to record, left early with the switch on
    u64 window_start{};
};
inline UnlentDrawCosts g_unlent_draw_costs;

} // namespace Vulkan
