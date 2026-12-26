// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "common/common_types.h"
#include "common/memory_numbers.h"

/// The small report of a crash, a lost graphics device, a lack of memory or a game that did not
/// start (docs/nx2/automatic-reports.md). It is built from the fields below and nothing else, and
/// every value has a fixed form, so no text of the player, a folder or another program gets in.
namespace BugReports {

/// Whether this build may send automatic reports: a published one with a report server, since the
/// addresses of another build can't be read.
bool CanReportAutomatically();

/// Whether this build watches for freezes. Stable ones don't until the nightlies have shown how
/// often the watch is wrong.
bool WatchesForFreezes();

struct SessionFacts {
    /// Whether a game starts or runs. Homebrew can do that without a program ID.
    bool in_game{};
    u64 program_id{};
    std::string game_version;
    /// Shown to the player only, never sent
    std::string game_title;
    std::string gpu;
    std::string gpu_driver;
    std::string gpu_api;
    /// QSysInfo's productType, productVersion and kernelVersion
    std::string system;
    std::string system_version;
    std::string kernel_version;
};

struct AutomaticReport {
    /// The game's title for the player, which is not part of the report
    std::string title;
    /// Everything that is sent
    nlohmann::json body;
};

/// What the next start has to know about this session, for Common::CrashRecord::SetContext.
std::string SessionContext(const SessionFacts& facts);

/// The report of a crash record, or nothing when it has no usable one.
std::optional<AutomaticReport> ReadCrashRecord(std::string_view record);

/// What is known about why a game did not start.
struct LaunchNumbers {
    /// When memory was last refused
    std::optional<Common::MemoryNumbers::Numbers> memory;
    /// The name of a VkResult, when the graphics driver could not start
    std::string_view vulkan_error;
    std::optional<u32> graphics_cards;
};

/// What may be sent of a report. Players who said yes before reports had memory and graphics numbers
/// agreed to a list without them, so these are left out until the player was told.
AutomaticReport Sendable(AutomaticReport report, bool knows_numbers);

/// The report of a game that did not start. The reason is video_core, memory, system_files,
/// shared_font or unknown.
AutomaticReport LaunchFailure(const SessionFacts& facts, std::string_view reason,
                              const LaunchNumbers& numbers = {});

/// The crash records in a folder, newest first.
std::vector<std::filesystem::path> CrashRecords(const std::filesystem::path& directory);

/// Whether two reports are about the same failure of the same build and game.
bool SameFailure(const nlohmann::json& a, const nlohmann::json& b);

/// The settings that a report can hold.
std::vector<std::string_view> ReportedSettings();

} // namespace BugReports
