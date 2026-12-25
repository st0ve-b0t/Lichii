// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstdlib>

namespace Shader {

/// Optimisations of the generated shaders, each off unless its environment variable is 1.
struct CodegenSwitches {
    /// EDEN_NX2_FOLD_PERSPECTIVE: native fragment programs divide each varying by W themselves,
    /// after a translated IPA that multiplied it by FragCoord.w. Uses the varying instead. It is
    /// the product of three rounded factors otherwise, so its last bits differ.
    bool fold_perspective;
    /// EDEN_NX2_STORAGE_OFFSETS: writes storage buffer offsets without the guest pointer, which
    /// always cancels out. Drivers can then share and merge the address computations. Same values.
    bool storage_offsets;
    /// EDEN_NX2_SHORT_F2I: leaves out the steps of a float32 to int32 conversion that can't change
    /// its result. Same values, NaN and infinity included.
    bool short_f2i;
    /// EDEN_NX2_READONLY_STORAGE, experimental: declares the storage buffers a program never
    /// writes NonWritable when it writes others. RADV reads them with scalar loads at uniform
    /// addresses then. Two guest pointers may name the same memory, and a scalar load doesn't see
    /// what the same dispatch wrote through the other one, so this can change results there.
    bool readonly_storage;
};

/// The switches of this process, read once. Only tests change them.
[[nodiscard]] inline CodegenSwitches& Switches() {
    static CodegenSwitches switches{[] {
        const auto on{[](const char* name) {
            const char* const value{std::getenv(name)};
            return value && value[0] == '1';
        }};
        return CodegenSwitches{
            .fold_perspective = on("EDEN_NX2_FOLD_PERSPECTIVE"),
            .storage_offsets = on("EDEN_NX2_STORAGE_OFFSETS"),
            .short_f2i = on("EDEN_NX2_SHORT_F2I"),
            .readonly_storage = on("EDEN_NX2_READONLY_STORAGE"),
        };
    }()};
    return switches;
}

} // namespace Shader
