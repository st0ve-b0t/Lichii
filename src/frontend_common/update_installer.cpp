// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "frontend_common/update_installer.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <fstream>
#include <set>
#include <thread>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;

namespace UpdateInstaller {

namespace {

constexpr std::string_view ProtectedFolder = "user";

// Never one of Lichii's own files, whatever a manifest says.
constexpr std::array<std::string_view, 6> GameExtensions{".nsp", ".xci", ".nsz",
                                                         ".xcz", ".nca", ".keys"};

// Names are compared and checked in their native form: on Windows, converting one to a narrow
// string throws when the code page lacks a character.
bool EqualsIgnoringCase(const fs::path& name, std::string_view lower) {
    return std::ranges::equal(name.native(), lower, [](auto a, char b) {
        return (a >= 'A' && a <= 'Z' ? a + ('a' - 'A') : a) == b;
    });
}

bool IsAscii(const fs::path& path) {
    return std::ranges::all_of(path.native(), [](auto c) { return c >= 0 && c < 0x80; });
}

bool IsGameFile(const fs::path& relative) {
    return std::ranges::any_of(GameExtensions, [&](std::string_view extension) {
        return EqualsIgnoringCase(relative.extension(), extension);
    });
}

// The portable data folder is user/ beside the executable on Windows, but user/ in the working
// directory on Linux, which can be usr/bin. No package has a folder of that name anywhere.
bool IsProtected(const fs::path& relative) {
    return std::ranges::any_of(
        relative, [](const fs::path& part) { return EqualsIgnoringCase(part, ProtectedFolder); });
}

// A link is installed as the link itself, so a package can change where it points.
bool IsInstallable(const fs::directory_entry& entry, std::error_code& ec) {
    return entry.is_symlink(ec) || entry.is_regular_file(ec);
}

bool Present(const fs::path& path, std::error_code& ec) {
    return fs::symlink_status(path, ec).type() != fs::file_type::not_found;
}

// A rename can fail for a moment on Windows while a virus scanner holds the file.
void Move(const fs::path& from, const fs::path& to, std::error_code& ec) {
    fs::create_directories(to.parent_path(), ec);
    if (ec) {
        return;
    }
    for (int attempt = 0; attempt < 10; ++attempt) {
        fs::rename(from, to, ec);
        if (!ec) {
            return;
        }
        if (ec == std::errc::cross_device_link) {
            if (fs::is_symlink(from, ec)) {
                fs::remove(to, ec);
                fs::copy_symlink(from, to, ec);
            } else {
                fs::copy_file(from, to, fs::copy_options::overwrite_existing, ec);
            }
            if (!ec) {
                fs::remove(from, ec);
                return;
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
    }
}

std::set<fs::path> ReadManifest(const fs::path& install_dir) {
    std::set<fs::path> files;
    std::ifstream stream{install_dir / ManifestName};
    for (std::string line; std::getline(stream, line);) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        // No package has such a name. Older versions could list a player's file here, in the code
        // page of that PC.
        if (std::ranges::any_of(line, [](unsigned char c) { return c >= 0x80; })) {
            continue;
        }
        const fs::path relative{line};
        if (!line.empty() && relative.is_relative() &&
            std::ranges::none_of(relative, [](const fs::path& part) { return part == ".."; })) {
            files.insert(relative);
        }
    }
    return files;
}

void WriteManifest(const fs::path& dir, const std::set<fs::path>& files, std::error_code& ec) {
    std::ofstream stream{dir / ManifestName, std::ios::binary};
    for (const auto& relative : files) {
        if (IsAscii(relative)) {
            stream << relative.generic_string() << '\n';
        }
    }
    stream.close();
    if (!stream) {
        ec = std::make_error_code(std::errc::io_error);
    }
}

// The files under `dir`, relative to it, without its manifest and portable data.
std::set<fs::path> ListFiles(const fs::path& dir, std::error_code& ec) {
    std::set<fs::path> files;
    for (fs::recursive_directory_iterator it{dir, ec}, end; !ec && it != end; it.increment(ec)) {
        const auto relative = it->path().lexically_relative(dir);
        if (IsProtected(relative)) {
            it.disable_recursion_pending();
            continue;
        }
        if (IsInstallable(*it, ec) && relative != fs::path{ManifestName}) {
            files.insert(relative);
        }
    }
    return files;
}

// Move files under `from` that `install_dir` lacks back to where they were. Returns those moved.
std::set<fs::path> PutBackMissing(const fs::path& from, const fs::path& install_dir,
                                  bool games_only, std::error_code& ec) {
    std::set<fs::path> moved;
    if (!Present(from, ec)) {
        ec.clear();
        return moved;
    }
    const auto files = ListFiles(from, ec);
    if (ec) {
        return moved;
    }
    for (const auto& relative : files) {
        if (games_only && !IsGameFile(relative)) {
            continue;
        }
        const auto target = install_dir / relative;
        if (!Present(target, ec)) {
            Move(from / relative, target, ec);
            moved.insert(relative);
        }
        // Without an answer whether the target is there, `from` can hold the only copy.
        if (ec) {
            return moved;
        }
    }
    return moved;
}

struct Step {
    fs::path relative;
    bool had_old;
    bool placed_new;
};

// Moves the old files to `pending_backup` and the new ones in, and records each move in `steps`.
// `put_back` are files of the old version that its manifest can lack.
bool ReplaceFiles(const fs::path& staging, const fs::path& install_dir,
                  const fs::path& pending_backup, const std::set<fs::path>& put_back,
                  std::vector<Step>& steps, std::error_code& ec) {
    auto new_files = ListFiles(staging, ec);
    if (ec) {
        return false;
    }
    // Only a backup made by an older version holds games. Install puts back those that are missing.
    std::erase_if(new_files, IsGameFile);
    WriteManifest(staging, new_files, ec);
    if (ec) {
        return false;
    }

    std::vector<fs::path> obsolete;
    const auto installed_manifest = ReadManifest(install_dir);
    auto old_files = put_back;
    old_files.insert(installed_manifest.begin(), installed_manifest.end());
    for (const auto& relative : old_files) {
        if (!new_files.contains(relative) && !IsProtected(relative) && !IsGameFile(relative)) {
            obsolete.push_back(relative);
        }
    }

    fs::remove_all(pending_backup, ec);
    fs::create_directories(pending_backup, ec);
    if (ec) {
        return false;
    }

    // Without a manifest from an earlier update, only the files the new version also has are known
    // to be Lichii's. The rest of the folder can be the player's, so it is not even read.
    if (installed_manifest.empty()) {
        std::set<fs::path> replaced;
        for (const auto& relative : new_files) {
            if (Present(install_dir / relative, ec)) {
                replaced.insert(relative);
            }
        }
        ec.clear();
        WriteManifest(pending_backup, replaced, ec);
        if (ec) {
            return false;
        }
    }

    new_files.insert(fs::path{ManifestName});
    for (const auto& relative : obsolete) {
        const auto target = install_dir / relative;
        if (!Present(target, ec)) {
            continue;
        }
        steps.push_back({relative, false, false});
        Move(target, pending_backup / relative, ec);
        if (ec) {
            return false;
        }
        steps.back().had_old = true;
    }
    for (const auto& relative : new_files) {
        const auto target = install_dir / relative;
        steps.push_back({relative, false, false});
        if (Present(target, ec)) {
            Move(target, pending_backup / relative, ec);
            if (ec) {
                return false;
            }
            steps.back().had_old = true;
        }
        Move(staging / relative, target, ec);
        if (ec) {
            return false;
        }
        steps.back().placed_new = true;
    }
    return true;
}

} // namespace

#ifdef _WIN32
Lock::Lock(const fs::path& path)
    : handle(reinterpret_cast<std::intptr_t>(
          CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE, 0, nullptr, OPEN_ALWAYS,
                      FILE_ATTRIBUTE_NORMAL, nullptr))) {}

Lock::~Lock() {
    if (Held()) {
        CloseHandle(reinterpret_cast<HANDLE>(handle));
    }
}

bool Lock::Held() const {
    return reinterpret_cast<HANDLE>(handle) != INVALID_HANDLE_VALUE;
}
#else
Lock::Lock(const fs::path& path) : handle(open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0600)) {
    if (handle >= 0 && flock(static_cast<int>(handle), LOCK_EX | LOCK_NB) != 0) {
        close(static_cast<int>(handle));
        handle = -1;
    }
}

Lock::~Lock() {
    if (Held()) {
        close(static_cast<int>(handle));
    }
}

bool Lock::Held() const {
    return handle >= 0;
}
#endif

fs::path LockPath(const fs::path& target) {
    return fs::path{target}.concat(".lock");
}

fs::path StagedPath(const fs::path& target) {
    return fs::path{target}.concat(".new");
}

fs::path PreviousPath(const fs::path& target) {
    return fs::path{target}.concat(".prev");
}

bool CanWriteFolder(const fs::path& folder) {
    std::error_code ec;
    if (!fs::is_directory(folder, ec)) {
        return false;
    }
    const auto probe =
        folder / (".lichii-update-write-test-" +
                  std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    if (fs::symlink_status(probe, ec).type() != fs::file_type::not_found) {
        return false;
    }
    const bool writable = std::ofstream{probe}.is_open();
    fs::remove(probe, ec);
    return writable;
}

bool CanReplace(const fs::path& target) {
    std::error_code ec;
    return fs::is_regular_file(target, ec) && CanWriteFolder(target.parent_path());
}

fs::path PackageRoot(const fs::path& exe) {
    const auto bin = exe.parent_path();
    const auto usr = bin.parent_path();
    const auto root = usr.parent_path();
    std::error_code ec;
    if (bin.filename() != "bin" || usr.filename() != "usr" || !root.has_relative_path() ||
        !fs::is_regular_file(exe, ec) || !fs::is_regular_file(bin / "qt.conf", ec)) {
        return {};
    }
    return root;
}

fs::path UnpackedRoot(const fs::path& dir) {
    std::error_code ec;
    fs::path only;
    for (fs::directory_iterator it{dir, ec}, end; !ec && it != end; it.increment(ec)) {
        if (!only.empty() || !it->is_directory(ec) || it->is_symlink(ec)) {
            return dir;
        }
        only = it->path();
    }
    return only.empty() ? dir : only;
}

bool Swap(const fs::path& staged, const fs::path& target, std::error_code& ec) {
    const auto previous = PreviousPath(target);
    const auto permissions = fs::status(target, ec).permissions();
    if (ec) {
        return false;
    }
    fs::permissions(staged,
                    permissions | fs::perms::owner_exec | fs::perms::group_exec |
                        fs::perms::others_exec,
                    ec);
    if (ec) {
        return false;
    }
    fs::remove(previous, ec);
    if (ec) {
        return false;
    }
    fs::rename(target, previous, ec);
    if (ec) {
        return false;
    }
    fs::rename(staged, target, ec);
    if (ec) {
        std::error_code restore_ec;
        fs::rename(previous, target, restore_ec);
        return false;
    }
    return true;
}

bool Rollback(const fs::path& target, std::error_code& ec) {
    const auto previous = PreviousPath(target);
    const auto scratch = StagedPath(target);
    if (!fs::is_regular_file(previous, ec)) {
        if (!ec) {
            ec = std::make_error_code(std::errc::no_such_file_or_directory);
        }
        return false;
    }
    fs::remove(scratch, ec);
    if (ec) {
        return false;
    }
    fs::rename(previous, scratch, ec);
    if (ec) {
        return false;
    }
    fs::rename(target, previous, ec);
    if (ec) {
        std::error_code restore_ec;
        fs::rename(scratch, previous, restore_ec);
        return false;
    }
    fs::rename(scratch, target, ec);
    if (ec) {
        std::error_code restore_ec;
        fs::rename(previous, target, restore_ec);
        return false;
    }
    return true;
}

bool Install(const fs::path& staging, const fs::path& install_dir, std::error_code& ec) {
    const auto backup = install_dir / BackupName;
    const auto pending_backup = install_dir / PendingBackupName;
    std::vector<Step> steps;
    bool replaced = false;
    // Whether nothing in the pending backup is the only copy of a file.
    bool restored = false;
    try {
        // An install that was cut off, or could not be undone, left the only copy of some files.
        const auto put_back = PutBackMissing(pending_backup, install_dir, false, ec);
        restored = !ec;
        replaced =
            restored && ReplaceFiles(staging, install_dir, pending_backup, put_back, steps, ec);
    } catch (const std::system_error& error) {
        ec = error.code();
    } catch (const std::exception&) {
        ec = std::make_error_code(std::errc::not_enough_memory);
    }

    if (replaced) {
        // The new version is in place, so a backup that cannot be swapped no longer fails the
        // install. Older versions could move games into the backup: take them out first.
        std::error_code cleanup_ec;
        try {
            PutBackMissing(backup, install_dir, true, cleanup_ec);
        } catch (const std::exception&) {
            cleanup_ec = std::make_error_code(std::errc::io_error);
        }
        if (!cleanup_ec) {
            fs::remove_all(backup, cleanup_ec);
            fs::rename(pending_backup, backup, cleanup_ec);
        }
        if (cleanup_ec) {
            fs::remove_all(pending_backup, cleanup_ec);
        }
        if (!fs::equivalent(staging, backup, cleanup_ec)) {
            fs::remove_all(staging, cleanup_ec);
        }
        ec.clear();
        return true;
    }

    for (auto step = steps.rbegin(); step != steps.rend(); ++step) {
        const auto target = install_dir / step->relative;
        std::error_code undo_ec;
        if (step->placed_new) {
            Move(target, staging / step->relative, undo_ec);
        }
        if (step->had_old) {
            Move(pending_backup / step->relative, target, undo_ec);
            restored = restored && !undo_ec;
        }
    }
    // A file that could not be put back has its only copy in the pending backup.
    if (restored) {
        std::error_code ignored;
        fs::remove_all(pending_backup, ignored);
    }
    return false;
}

std::string StripPathListEntries(std::string_view list, std::string_view dir) {
    if (dir.empty()) {
        return std::string{list};
    }
    std::string result;
    while (!list.empty()) {
        const auto end = list.find(':');
        const auto entry = list.substr(0, end);
        list = end == std::string_view::npos ? std::string_view{} : list.substr(end + 1);
        const bool inside = entry == dir || (entry.starts_with(dir) && entry[dir.size()] == '/');
        if (entry.empty() || inside) {
            continue;
        }
        if (!result.empty()) {
            result += ':';
        }
        result += entry;
    }
    return result;
}

} // namespace UpdateInstaller
