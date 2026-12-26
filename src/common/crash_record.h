// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <filesystem>
#include <optional>
#include <source_location>
#include <span>
#include <string>

#include "common/memory_numbers.h"

/// A small text file that a dying process leaves for the next start, which can make an automatic
/// report of it (docs/nx2/automatic-reports.md). Off until Enable, and it stays on this PC.
namespace Common::CrashRecord {

/// Starts to catch crashes on Linux, where they do what they did before until Enable. Has to come
/// before the first game: the CPU backends recover from memory faults in handlers of their own and
/// pass on the others. On Windows the crash handler calls Write.
void InstallHandlers();

/// Writes a failure to <directory>/crash-<process>.txt from now on.
void Enable(const std::filesystem::path& directory);
void Disable();

/// One line that a record starts with: what the next start has to know about this session.
void SetContext(std::string context);

enum class Kind { Crash, DeviceLost };

struct Failure {
    Kind kind{};
    /// An exception, a signal, the name of a fail-fast or how a lost device showed
    const char* code = "";
    /// The source file that saw it, without its folder
    const char* where = "";
    const char* thread = "";
    /// Innermost first
    std::span<void* const> frames;
};

/// Writes the record. Only the first failure counts, since the others follow from it. Safe in a
/// crashed thread: it allocates nothing and takes no lock of Lichii's.
void Write(const Failure& failure);

/// The refused request while the calling thread handles an error about memory, or nothing. A crash
/// while it does is recorded as a lack of memory, and an error that the thread recovers from leaves
/// nothing. Returns what it was before.
std::optional<MemoryNumbers::Refused> SetOutOfMemory(
    std::optional<MemoryNumbers::Refused> refused);

/// Write for a failure that Lichii noticed itself, with the calling thread's stack.
void WriteHere(Kind kind, std::source_location where = std::source_location::current(),
               const char* code = "");

} // namespace Common::CrashRecord
