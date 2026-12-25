// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace FrontendCommon::SaveRecovery {

struct Target {
    std::filesystem::path legacy;
    std::filesystem::path future;
};

struct Conflict {
    std::filesystem::path path;
    std::filesystem::file_time_type latest_write;

    bool operator==(const Conflict&) const = default;
};

struct Title {
    std::string id;
    std::filesystem::path path;
    std::filesystem::file_time_type latest_write;
    std::vector<Conflict> conflicts;

    bool operator==(const Title&) const = default;
};

struct Plan {
    std::filesystem::path source;
    std::optional<Target> target;
    std::filesystem::file_time_type latest_write;
    std::vector<Title> titles;
    std::string merge_blocker;
};

enum class Action {
    Backup,
    Merge,
};

struct Result {
    std::filesystem::path backup_directory;
    std::filesystem::path retained_original;
    std::vector<std::string> merged_titles;
    bool original_differs{};
};

bool SupportsMoves();
Plan Inspect(const std::filesystem::path& source, std::optional<Target> target = std::nullopt);
Result Execute(const Plan& preview, const std::filesystem::path& eden_dir, Action action);

} // namespace FrontendCommon::SaveRecovery
