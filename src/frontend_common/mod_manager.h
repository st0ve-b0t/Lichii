// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>
#include "common/common_types.h"

namespace FrontendCommon {

enum ModInstallResult {
    Cancelled,
    Failed,
    Success,
};

std::vector<std::filesystem::path> GetModFolder(const std::string& root);

/// Whether `name` can be the name of a mod's folder: joined to the folder it goes in, it names a
/// folder inside it. On Windows a colon (a drive) and a last character of "." or " " (which
/// Windows drops, so "..." names the folder itself) are refused as well.
[[nodiscard]] bool IsModName(std::string_view name);

/// Copies the mod in `path` to the game's mod folder, under `name` or its folder's own name. A mod
/// of the same name is replaced once the copy is complete. If anything fails it stays or is moved
/// back, and the log says where it is if that fails too.
ModInstallResult InstallMod(const std::filesystem::path &path, const u64 program_id,
                            std::string name = {});
}
