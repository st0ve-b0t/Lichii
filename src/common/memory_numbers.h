// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <optional>
#include <string_view>
#include <utility>

#include "common/common_types.h"

/// How much memory there was when something failed, for automatic reports
/// (docs/nx2/automatic-reports.md). Safe in a crash handler and with no memory left: nothing here
/// allocates or takes a lock. A number that is not known has no value.
namespace Common::MemoryNumbers {

/// In bytes.
struct Numbers {
    /// RAM and page file (swap) together. On macOS, which makes swap as it needs it, only RAM.
    std::optional<u64> pc_limit;
    std::optional<u64> pc_left;
    /// What Lichii uses of it, with the game's memory
    std::optional<u64> pc_lichii;
    std::optional<u64> graphics_used;
    /// All that Lichii may use, with what it uses already
    std::optional<u64> graphics_available;
    /// The request that was refused, by the memory it was for
    std::optional<u64> refused_pc;
    std::optional<u64> refused_graphics;
};

/// What a crash record calls them.
inline constexpr auto Names =
    std::to_array<std::pair<std::string_view, std::optional<u64> Numbers::*>>({
        {"pc_limit", &Numbers::pc_limit},
        {"pc_left", &Numbers::pc_left},
        {"pc_lichii", &Numbers::pc_lichii},
        {"graphics_used", &Numbers::graphics_used},
        {"graphics_available", &Numbers::graphics_available},
        {"refused_pc", &Numbers::refused_pc},
        {"refused_graphics", &Numbers::refused_graphics},
    });

/// A request for memory that was refused.
struct Refused {
    enum class Memory : u8 { Unknown, Pc, Graphics };
    Memory memory{};
    u64 bytes{};
};

/// The numbers now, with what this thread or the game was refused.
[[nodiscard]] Numbers Now(const Refused& refused = {}) noexcept;

/// The renderer's, each time it reads them from the driver.
void NoteGraphics(u64 used, u64 available) noexcept;
/// The graphics device is gone.
void ForgetGraphics() noexcept;

/// Keeps the numbers of this moment for LastRefusal: a failed start gives its memory back before
/// it is reported.
void NoteRefused(const Refused& refused) noexcept;
/// NoteRefused for the game's own memory. Now has the request too from here on, since the game
/// rarely goes on without it.
void NoteRefusedGuest(u64 bytes) noexcept;
/// The numbers when memory was last refused in this game.
[[nodiscard]] std::optional<Numbers> LastRefusal() noexcept;
/// The game is closed.
void ForgetRefused() noexcept;

} // namespace Common::MemoryNumbers
