// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstddef>
#include <span>

#include "common/common_types.h"

namespace VideoCommon {

/// Marks DontInline (and clears Inline on) every function of a SPIR-V module that is not an entry
/// point, has at least `min_instructions` instructions and is called from at least `min_calls`
/// places. Returns how many functions it marked; a malformed module is left as it is (0).
///
/// The global memory functions of a native program (spirv_emit_context.cpp,
/// DefineGlobalMemoryFunctions) test the address against bound storage buffers and branch on a
/// hit, and compute/graphics shaders call them dozens of times. NVIDIA's compiler inlines every
/// call, blowing up the CFG and compilation time. Adapted from Lichii PR #4312.
std::size_t MarkSharedFunctionsDontInline(std::span<u32> words, std::size_t min_instructions = 32,
                                          std::size_t min_calls = 2);

} // namespace VideoCommon
