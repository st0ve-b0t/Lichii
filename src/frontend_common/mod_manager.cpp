// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <filesystem>
#include <random>
#include <system_error>
#include <fmt/format.h>
#include "common/fs/fs.h"
#include "common/fs/fs_types.h"
#include "common/fs/fs_util.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "mod_manager.h"

namespace FrontendCommon {

namespace fs = std::filesystem;

// TODO: Handle cases where the folder appears to contain multiple mods.
std::vector<std::filesystem::path> GetModFolder(const std::string& root) {
    std::vector<std::filesystem::path> paths;

    auto callback = [&paths](const std::filesystem::directory_entry& entry) -> bool {
        const auto name = Common::FS::PathToUTF8String(entry.path().filename());
        static const std::array<std::string, 5> valid_names = {"exefs",
                                                               "romfs",
                                                               "romfs_ext",
                                                               "cheats",
                                                               "romfslite"};

        if (std::ranges::find(valid_names, name) != valid_names.end()) {
            const auto parent = entry.path().parent_path();
            if (std::ranges::find(paths, parent) == paths.end()) {
                paths.emplace_back(parent);
            }
        }

        return true;
    };

    Common::FS::IterateDirEntriesRecursively(root, callback, Common::FS::DirEntryFilter::Directory);

    return paths;
}

bool IsModName(std::string_view name) {
    if (name.empty() || name == "." || name == ".." ||
        name.find_first_of(std::string_view{"/\\\0", 3}) != std::string_view::npos) {
        return false;
    }
#ifdef _WIN32
    // A folder joined with "D:" is replaced by drive D's current folder, and Windows drops the
    // periods and spaces a name ends with.
    if (name.find(':') != std::string_view::npos || name.back() == '.' || name.back() == ' ') {
        return false;
    }
#endif
    return true;
}

ModInstallResult InstallMod(const fs::path& path, const u64 program_id, std::string name) {
    if (name.empty()) {
        name = Common::FS::PathToUTF8String(path.filename());
    }
    if (!IsModName(name)) {
        LOG_ERROR(Frontend, "Mod install failed: \"{}\" cannot be the name of a mod's folder",
                  name);
        return Failed;
    }

    const fs::path title_dir = Common::FS::GetEdenPath(Common::FS::EdenPath::LoadDir) /
                               fmt::format("{:016X}", program_id);
    const fs::path mod_dir = title_dir / Common::FS::ToU8String(name);
    fs::path staging;
    std::error_code ec;

    // Copying a folder into itself would go on until the disk is full or the path too long.
    for (fs::path dir = title_dir;; dir = dir.parent_path()) {
        if (fs::equivalent(dir, path, ec)) {
            LOG_ERROR(Frontend, "Mod install failed: {} holds the game's mod folder",
                      Common::FS::PathToUTF8String(path));
            return Failed;
        }
        if (dir == dir.parent_path()) {
            break;
        }
    }

    // Copy first. Until the copy is complete, a mod installed under this name is not touched.
    try {
        fs::create_directories(title_dir);
        // Beside the mods, so on the same drive even if the game's folder is a link. The loader
        // finds no romfs or exefs directly in this folder and does not take it for a mod.
        std::random_device random;
        staging = title_dir / fmt::format(".lichii-mod-install-{:08x}{:08x}", random(), random());
        fs::create_directory(staging);
        fs::copy(path, staging / "new", fs::copy_options::recursive);
    } catch (const std::exception& e) {
        LOG_ERROR(Frontend, "Mod install failed with message {}", e.what());
        if (!staging.empty()) {
            fs::remove_all(staging, ec);
        }
        return Failed;
    }

    const fs::path previous = staging / "previous";
    const bool installed = fs::symlink_status(mod_dir, ec).type() != fs::file_type::not_found;
    if (installed) {
        fs::rename(mod_dir, previous, ec);
        if (ec) {
            LOG_ERROR(Frontend, "Mod install failed: the installed {} could not be moved aside: {}",
                      Common::FS::PathToUTF8String(mod_dir), ec.message());
            fs::remove_all(staging, ec);
            return Failed;
        }
    }

    fs::rename(staging / "new", mod_dir, ec);
    if (ec) {
        // A virus scanner can hold one of the fresh files, which keeps their folder from moving.
        ec.clear();
        fs::copy(staging / "new", mod_dir, fs::copy_options::recursive, ec);
    }
    if (ec) {
        LOG_ERROR(Frontend, "Mod install failed: {} could not be put in place: {}",
                  Common::FS::PathToUTF8String(mod_dir), ec.message());
        fs::remove_all(mod_dir, ec);
        if (installed) {
            fs::rename(previous, mod_dir, ec);
            if (ec) {
                LOG_ERROR(Frontend, "The mod that was installed could not be put back. It is in {}",
                          Common::FS::PathToUTF8String(previous));
                return Failed;
            }
        }
        fs::remove_all(staging, ec);
        return Failed;
    }

    fs::remove_all(staging, ec);
    if (ec) {
        LOG_WARNING(Frontend, "Could not remove {}: {}", Common::FS::PathToUTF8String(staging),
                    ec.message());
    }

    LOG_INFO(Frontend, "Copied mod from {} to {}", Common::FS::PathToUTF8String(path),
             Common::FS::PathToUTF8String(mod_dir));

    return Success;
}

} // namespace FrontendCommon
