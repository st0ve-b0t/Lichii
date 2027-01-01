// SPDX-FileCopyrightText: Copyright 2027 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <chrono>
#include <optional>

/// Measures what fast-linked graphics pipelines cost against ones the driver compiled whole.
///
/// EDEN_NX2_WHOLE_PIPELINES=N, N in seconds: every fast-linked pipeline is also built whole, on
/// the same worker, and draws take turns with the two: N s linked, N s whole, in one launch and one
/// view. Each turn logs its frame time and the host GPU's busy time.
/// EDEN_NX2_WHOLE_PIPELINES=0: nothing is built or switched, the two times are logged every 10 s.
namespace Vulkan::WholePipelineTest {

[[nodiscard]] bool Enabled();

/// Whether fast-linked pipelines are built whole too.
[[nodiscard]] bool BuildsWhole();

/// Any thread: whether draws bind the whole pipelines now.
[[nodiscard]] bool UsesWhole() noexcept;

/// Any thread: one pipeline was built whole.
void NoteBuilt() noexcept;

struct GpuSample {
    double ms;
    std::chrono::steady_clock::time_point taken;
};

/// GPU thread, once per present, with the newest GPU busy sample. Returns whether to take another.
[[nodiscard]] bool NotePresent(const std::optional<GpuSample>& sample);

} // namespace Vulkan::WholePipelineTest
