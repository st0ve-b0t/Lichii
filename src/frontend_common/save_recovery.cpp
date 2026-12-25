// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <fstream>
#include <map>
#include <stdexcept>
#include <utility>

#ifdef _WIN32
#include <windows.h>
#elif defined(__linux__)
#include <fcntl.h>
#include <linux/fs.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <fcntl.h>
#include <stdio.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "frontend_common/save_recovery.h"

namespace FrontendCommon::SaveRecovery {
namespace {

namespace fs = std::filesystem;
using Type = fs::file_type;

struct Entry {
    Type type;
    fs::file_time_type write;
    std::uintmax_t size{};

    bool operator==(const Entry&) const = default;
};

using Tree = std::map<fs::path, Entry>;

[[noreturn]] void Fail(const char* reason, const fs::path& path, std::errc code) {
    throw fs::filesystem_error(reason, path, std::make_error_code(code));
}

Type CheckedType(const fs::path& path) {
    std::error_code ec;
    const auto type = fs::symlink_status(path, ec).type();
    if (ec == std::errc::no_such_file_or_directory) {
        return Type::not_found;
    }
    if (ec) {
        throw fs::filesystem_error("Inspect save recovery path", path, ec);
    }
#ifdef _WIN32
    if (type != Type::not_found) {
        const auto attributes = GetFileAttributesW(path.c_str());
        if (attributes == INVALID_FILE_ATTRIBUTES) {
            const auto error = GetLastError();
            throw fs::filesystem_error(
                "Inspect save recovery attributes", path,
                std::error_code(static_cast<int>(error), std::system_category()));
        }
        if (attributes & FILE_ATTRIBUTE_REPARSE_POINT) {
            Fail("Save recovery does not follow links or reparse points", path,
                 std::errc::operation_not_supported);
        }
    }
#endif
    if (type != Type::directory && type != Type::regular && type != Type::not_found) {
        Fail("Save recovery does not follow links or copy special files", path,
             std::errc::operation_not_supported);
    }
    return type;
}

bool IsDirectory(const fs::path& path) {
    switch (CheckedType(path)) {
    case Type::directory:
        return true;
    case Type::not_found:
        return false;
    default:
        Fail("Expected a save recovery directory", path, std::errc::not_a_directory);
    }
}

void RequireDirectory(const fs::path& path) {
    if (!IsDirectory(path)) {
        Fail("Save recovery directory is missing", path, std::errc::no_such_file_or_directory);
    }
}

void CreateDirectory(const fs::path& path) {
    if (!fs::create_directory(path)) {
        Fail("Save recovery directory already exists", path, std::errc::file_exists);
    }
}

void RenameNoReplace(const fs::path& from, const fs::path& to) {
    std::error_code error;
#if defined(_WIN32)
    if (MoveFileExW(from.c_str(), to.c_str(), MOVEFILE_WRITE_THROUGH)) {
        return;
    }
    error = {static_cast<int>(GetLastError()), std::system_category()};
#elif defined(__linux__) && defined(SYS_renameat2)
    if (syscall(SYS_renameat2, AT_FDCWD, from.c_str(), AT_FDCWD, to.c_str(), RENAME_NOREPLACE) ==
        0) {
        return;
    }
    error = {errno, std::generic_category()};
#elif defined(__APPLE__)
    if (renamex_np(from.c_str(), to.c_str(), RENAME_EXCL) == 0) {
        return;
    }
    error = {errno, std::generic_category()};
#else
    error = std::make_error_code(std::errc::operation_not_supported);
#endif
    throw fs::filesystem_error("Rename save recovery directory without replacing it", from, to,
                               error);
}

constexpr auto UpperAscii(auto c) {
    return c >= 'a' && c <= 'z' ? c - ('a' - 'A') : c;
}

std::string HexId(const fs::path& name, std::size_t length) {
    if (name.native().size() != length) {
        return {};
    }
    std::string id;
    for (const auto c : name.native()) {
        const auto upper = UpperAscii(c);
        if ((upper < '0' || upper > '9') && (upper < 'A' || upper > 'F')) {
            return {};
        }
        id += static_cast<char>(upper);
    }
    return id;
}

std::vector<fs::path> CaseMatches(const fs::path& parent, const fs::path& name) {
    std::vector<fs::path> matches;
    for (const auto& child : fs::directory_iterator(parent)) {
        if (std::ranges::equal(child.path().filename().native(), name.native(),
                               [](auto a, auto b) { return UpperAscii(a) == UpperAscii(b); })) {
            matches.push_back(child.path());
        }
    }
    std::ranges::sort(matches);
    return matches;
}

fs::path At(const fs::path& root, const fs::path& relative) {
    return relative.empty() ? root : root / relative;
}

fs::path AbsolutePath(const fs::path& path) {
    auto normalized = fs::absolute(path).lexically_normal();
    if (normalized.has_relative_path() && normalized.filename().empty()) {
        return normalized.parent_path();
    }
    return normalized;
}

Entry ReadEntry(const fs::path& path) {
    const auto type = CheckedType(path);
    if (type == Type::not_found) {
        Fail("Save recovery entry disappeared", path, std::errc::no_such_file_or_directory);
    }
    return {type, fs::last_write_time(path), type == Type::regular ? fs::file_size(path) : 0};
}

Tree ReadTree(const fs::path& root) {
    const auto entry = ReadEntry(root);
    Tree tree{{{}, entry}};
    if (entry.type == Type::directory) {
        for (const auto& child : fs::recursive_directory_iterator(root)) {
            tree.emplace(child.path().lexically_relative(root), ReadEntry(child.path()));
        }
    }
    return tree;
}

fs::file_time_type Latest(const Tree& tree) {
    return std::ranges::max_element(tree, {}, [](const auto& item) { return item.second.write; })
        ->second.write;
}

bool SameBytes(const fs::path& from, const fs::path& to) {
    std::ifstream a(from, std::ios::binary);
    std::ifstream b(to, std::ios::binary);
    if (!a || !b) {
        Fail("Open file to verify save recovery copy", !a ? from : to, std::errc::io_error);
    }
    std::array<char, 64 * 1024> left, right;
    do {
        a.read(left.data(), left.size());
        b.read(right.data(), right.size());
        if (a.bad() || b.bad() || (a.fail() && !a.eof()) || (b.fail() && !b.eof())) {
            Fail("Read file to verify save recovery copy", a.bad() || !a.eof() ? from : to,
                 std::errc::io_error);
        }
        if (a.gcount() != b.gcount() ||
            std::memcmp(left.data(), right.data(), static_cast<std::size_t>(a.gcount())) != 0) {
            return false;
        }
    } while (!a.eof() && !b.eof());
    return a.eof() && b.eof();
}

void VerifyCopy(const fs::path& from, const fs::path& to, const Tree& expected) {
    if (ReadTree(from) != expected || ReadTree(to) != expected) {
        throw fs::filesystem_error("Save recovery tree or timestamps changed", from, to,
                                   std::make_error_code(std::errc::io_error));
    }
    for (const auto& [relative, entry] : expected) {
        if (entry.type == Type::regular && !SameBytes(At(from, relative), At(to, relative))) {
            throw fs::filesystem_error("Save recovery file bytes do not match", At(from, relative),
                                       At(to, relative), std::make_error_code(std::errc::io_error));
        }
    }
}

void CopyTree(const fs::path& from, const fs::path& to, const Tree& tree) {
    for (const auto& [relative, entry] : tree) {
        const auto source = At(from, relative);
        const auto destination = At(to, relative);
        if (ReadEntry(source) != entry) {
            Fail("Save changed during recovery copy", source,
                 std::errc::resource_unavailable_try_again);
        }
        if (entry.type == Type::directory) {
            CreateDirectory(destination);
        } else {
            fs::copy_file(source, destination);
        }
    }
    for (auto it = tree.rbegin(); it != tree.rend(); ++it) {
        const auto destination = At(to, it->first);
        if (fs::last_write_time(destination) != it->second.write) {
            fs::last_write_time(destination, it->second.write);
        }
    }
    VerifyCopy(from, to, tree);
}

void SyncBackupPath(const fs::path& path, bool directory) {
#ifdef _WIN32
    if (directory) {
        return;
    }
    // A copy of a read-only save is read-only too, and can't be opened for flushing.
    const auto attributes = GetFileAttributesW(path.c_str());
    const bool read_only =
        attributes != INVALID_FILE_ATTRIBUTES && (attributes & FILE_ATTRIBUTE_READONLY) != 0;
    if (read_only) {
        SetFileAttributesW(path.c_str(), attributes & ~DWORD{FILE_ATTRIBUTE_READONLY});
    }
    const auto handle = CreateFileW(path.c_str(), GENERIC_WRITE, FILE_SHARE_READ, nullptr,
                                    OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        const auto error = static_cast<int>(GetLastError());
        throw fs::filesystem_error("Open verified backup for flushing", path,
                                   std::error_code(error, std::system_category()));
    }
    const bool synced = FlushFileBuffers(handle) != 0;
    const auto error = synced ? 0 : static_cast<int>(GetLastError());
    CloseHandle(handle);
    if (read_only) {
        SetFileAttributesW(path.c_str(), attributes);
    }
    if (error != 0) {
        throw fs::filesystem_error("Flush verified backup", path,
                                   std::error_code(error, std::system_category()));
    }
#elif defined(__linux__) || defined(__APPLE__)
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW |
                                          (directory ? O_DIRECTORY : 0));
    if (fd < 0) {
        throw fs::filesystem_error("Open verified backup for syncing", path,
                                   std::error_code(errno, std::generic_category()));
    }
    int result;
    do {
        result = fsync(fd);
    } while (result != 0 && errno == EINTR);
    const auto error = result == 0 ? 0 : errno;
    close(fd);
    if (error != 0) {
        throw fs::filesystem_error("Sync verified backup", path,
                                   std::error_code(error, std::generic_category()));
    }
#endif
}

void SyncTree(const fs::path& root, const Tree& tree) {
    for (auto it = tree.rbegin(); it != tree.rend(); ++it) {
        SyncBackupPath(At(root, it->first), it->second.type == Type::directory);
    }
}

void CheckSource(const fs::path& source) {
    const auto group = source.parent_path();
    const auto save = group.parent_path();
    if (HexId(source.filename(), 32).empty() || group.filename() != "0000000000000000" ||
        save.filename() != "save" || save.parent_path().filename() != "user") {
        Fail("Expected a legacy NAND user save folder", source, std::errc::invalid_argument);
    }
    RequireDirectory(save.parent_path());
    RequireDirectory(save);
    RequireDirectory(group);
    RequireDirectory(source);
}

struct TargetRoots {
    std::vector<fs::path> legacy;
    std::vector<fs::path> future;
};

TargetRoots FindTargetRoots(const fs::path& source, const Target& target) {
    const auto group = source.parent_path();
    const auto save = group.parent_path();
    if (target.legacy.parent_path() != group || HexId(target.legacy.filename(), 32).empty() ||
        target.future.parent_path() != save / "account" ||
        HexId(target.future.filename(), 32).empty()) {
        Fail("Expected legacy and account save paths within the same NAND", target.legacy,
             std::errc::invalid_argument);
    }
    TargetRoots roots;
    for (const auto& path : CaseMatches(group, target.legacy.filename())) {
        RequireDirectory(path);
        if (!fs::equivalent(path, source)) {
            roots.legacy.push_back(path);
        }
    }
    for (const auto& account : CaseMatches(save, "account")) {
        RequireDirectory(account);
        for (const auto& path : CaseMatches(account, target.future.filename())) {
            RequireDirectory(path);
            roots.future.push_back(path);
        }
    }
    return roots;
}

std::vector<Conflict> FindConflicts(const Title& title, const TargetRoots& roots,
                                    const fs::path& published = {}) {
    std::vector<Conflict> conflicts;
    for (const auto& legacy : roots.legacy) {
        for (const auto& path : CaseMatches(legacy, title.id)) {
            if (published.empty() || !fs::equivalent(path, published)) {
                conflicts.push_back({path, Latest(ReadTree(path))});
            }
        }
    }
    const auto future_id = title.id.substr(0, 14) + "00";
    for (const auto& future : roots.future) {
        for (const auto& path : CaseMatches(future, future_id)) {
            RequireDirectory(path);
            if (const auto slot = path / "0"; CheckedType(slot) != Type::not_found) {
                conflicts.push_back({slot, Latest(ReadTree(slot))});
            }
        }
    }
    return conflicts;
}

Plan MakePlan(const fs::path& source, const Tree& tree, const std::optional<Target>& target) {
    Plan plan{.source = source,
              .target = target,
              .latest_write = Latest(tree),
              .titles = {},
              .merge_blocker = {}};
    std::map<std::string, Title> titles;
    for (const auto& [relative, entry] : tree) {
        if (relative.empty()) {
            continue;
        }
        const auto top = *relative.begin();
        auto id = HexId(top, 16);
        if (id.empty() || tree.at(top).type != Type::directory) {
            plan.merge_blocker = "The source contains entries other than title folders.";
            continue;
        }
        auto [it, inserted] = titles.try_emplace(id, Title{id, source / top, entry.write, {}});
        if (!inserted && it->second.path != source / top) {
            plan.merge_blocker = "The source contains multiple folders for the same title.";
        }
        it->second.latest_write = std::max(it->second.latest_write, entry.write);
    }
    const auto roots = target ? FindTargetRoots(source, *target) : TargetRoots{};
    if (target && IsDirectory(target->legacy) && fs::equivalent(source, target->legacy)) {
        plan.merge_blocker = "The source and destination are the same save folder.";
    }
    for (auto& [id, title] : titles) {
        title.conflicts = FindConflicts(title, roots);
        plan.titles.push_back(std::move(title));
    }
    return plan;
}

std::string Timestamp() {
    const auto now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
    std::tm utc{};
#ifdef _WIN32
    const bool ok = gmtime_s(&utc, &now) == 0;
#else
    const bool ok = gmtime_r(&now, &utc) != nullptr;
#endif
    std::array<char, 32> result{};
    if (!ok || std::strftime(result.data(), result.size(), "%Y%m%dT%H%M%SZ", &utc) == 0) {
        throw std::runtime_error("Could not timestamp the save recovery copy.");
    }
    return result.data();
}

struct Reservation {
    fs::path path;
    bool keep{};

    Reservation(const fs::path& parent, const std::string& name) {
        for (unsigned suffix = 0; suffix < 10000; ++suffix) {
            path = parent / (suffix == 0 ? name : name + "-" + std::to_string(suffix));
#if defined(__linux__) || defined(__APPLE__)
            if (mkdir(path.c_str(), 0700) == 0) {
                return;
            }
            if (errno != EEXIST) {
                throw fs::filesystem_error("Reserve save recovery directory", path,
                                           std::error_code(errno, std::generic_category()));
            }
#else
            if (fs::create_directory(path)) {
                return;
            }
#endif
        }
        Fail("Could not reserve a unique save recovery directory", parent, std::errc::file_exists);
    }

    Reservation(const Reservation&) = delete;
    Reservation& operator=(const Reservation&) = delete;

    ~Reservation() {
        if (!keep) {
            try {
                std::error_code ignored;
                fs::remove_all(path, ignored);
            } catch (...) {
            }
        }
    }
};

bool Within(const fs::path& path, const fs::path& existing_directory) {
    for (auto part = path; !part.empty(); part = part.parent_path()) {
        if (fs::equivalent(part, existing_directory)) {
            return true;
        }
        if (part == part.root_path()) {
            break;
        }
    }
    return false;
}

bool SamePreview(const Plan& current, const Plan& preview, bool merge) {
    return current.latest_write == preview.latest_write &&
           (!merge || current.merge_blocker == preview.merge_blocker) &&
           std::ranges::equal(
               current.titles, preview.titles, [merge](const Title& a, const Title& b) {
                   return a.id == b.id && a.path == b.path && a.latest_write == b.latest_write &&
                          (!merge || a.conflicts == b.conflicts);
               });
}

void CheckPreview(const Plan& current, const Plan& preview, bool merge) {
    if (!SamePreview(current, preview, merge)) {
        Fail("Save recovery preview changed; review it again", current.source,
             std::errc::resource_unavailable_try_again);
    }
}

} // namespace

bool SupportsMoves() {
#if defined(_WIN32) || (defined(__linux__) && defined(SYS_renameat2)) || defined(__APPLE__)
    return true;
#else
    return false;
#endif
}

Plan Inspect(const fs::path& source, std::optional<Target> target) {
    const auto path = AbsolutePath(source);
    CheckSource(path);
    if (target) {
        target->legacy = AbsolutePath(target->legacy);
        target->future = AbsolutePath(target->future);
    }
    return MakePlan(path, ReadTree(path), target);
}

Result Execute(const Plan& preview, const fs::path& eden_dir, Action action) {
    const auto& source = preview.source;
    if (!SupportsMoves()) {
        Fail("Safe save moves are not supported on this platform", source,
             std::errc::operation_not_supported);
    }
    const bool merge = action == Action::Merge;
    CheckSource(source);
    if (merge && !preview.target) {
        throw std::invalid_argument("Select a destination profile to merge save data.");
    }
    const auto target = merge ? preview.target : std::nullopt;
    const auto tree = ReadTree(source);
    const auto current = MakePlan(source, tree, target);
    CheckPreview(current, preview, merge);
    if (merge && !current.merge_blocker.empty()) {
        throw std::runtime_error(current.merge_blocker);
    }

    const auto eden = AbsolutePath(eden_dir);
    RequireDirectory(eden);
    if (Within(eden, source)) {
        Fail("The recovery backup cannot be inside the source saves", eden,
             std::errc::invalid_argument);
    }
    const auto backup_root = eden / "save-recovery";
    if (!IsDirectory(backup_root)) {
        fs::create_directory(backup_root);
        RequireDirectory(backup_root);
    }
    const auto source_id = source.filename();
    const auto stamp = Timestamp() + "-" + source_id.string();
    Reservation backup(backup_root, stamp);
    const auto pending = backup.path / ".pending";
    CopyTree(source, pending, tree);

    Result result{.backup_directory = backup.path / source_id,
                  .retained_original = {},
                  .merged_titles = {}};
    std::optional<Reservation> stage;
    std::vector<const Title*> publish;
    if (target) {
        for (const auto& title : current.titles) {
            if (title.conflicts.empty()) {
                publish.push_back(&title);
                result.merged_titles.push_back(title.id);
            }
        }
    }
    const bool target_exists = !publish.empty() && IsDirectory(target->legacy);
    if (!publish.empty()) {
        stage.emplace(source.parent_path(), ".lichii-recovery-stage-" + stamp);
        CreateDirectory(stage->path / "titles");
        for (const auto* title : publish) {
            const auto copied = pending / title->path.filename();
            CopyTree(copied, stage->path / "titles" / title->id, ReadTree(copied));
        }
    }
    CheckSource(source);
    CheckPreview(MakePlan(source, ReadTree(source), target), preview, merge);
    VerifyCopy(source, pending, tree);
    SyncTree(pending, tree);
    if (stage) {
        const auto titles = stage->path / "titles";
        SyncTree(titles, ReadTree(titles));
    }
    RenameNoReplace(pending, result.backup_directory);
    for (const auto& directory : {backup.path, backup_root, eden}) {
        SyncBackupPath(directory, true);
    }

    std::size_t published = 0;
    try {
        if (!publish.empty()) {
            if (!target_exists) {
                RenameNoReplace(stage->path / "titles", target->legacy);
                published = publish.size();
                SyncBackupPath(target->legacy.parent_path(), true);
            } else {
                for (const auto* title : publish) {
                    RequireDirectory(target->legacy);
                    RenameNoReplace(stage->path / "titles" / title->id, target->legacy / title->id);
                    ++published;
                }
                SyncBackupPath(target->legacy, true);
            }
            const auto roots = FindTargetRoots(source, *target);
            for (const auto* title : publish) {
                const auto destination = target->legacy / title->id;
                if (!FindConflicts(*title, roots, destination).empty()) {
                    Fail("A save collision appeared during recovery; review the saves again",
                         destination, std::errc::file_exists);
                }
                const auto copied = result.backup_directory / title->path.filename();
                VerifyCopy(copied, destination, ReadTree(copied));
            }
        }
        CheckSource(source);
        VerifyCopy(source, result.backup_directory, tree);
        result.retained_original =
            source.parent_path() / (".lichii-recovery-original-" + backup.path.filename().string());
        RenameNoReplace(source, result.retained_original);
    } catch (const std::exception& e) {
        if (published != 0) {
            backup.keep = true;
            const auto path = result.backup_directory.u8string();
            throw std::runtime_error(
                std::string(e.what()) + "\nThe original saves were not moved. " +
                std::to_string(published) +
                " verified titles were published without replacing other saves and were left in "
                "the destination. The full backup is at " +
                std::string(path.begin(), path.end()));
        }
        throw;
    }
    backup.keep = true;
    try {
        SyncBackupPath(source.parent_path(), true);
    } catch (const fs::filesystem_error&) {
        // Everything is in place already, only its durability is not confirmed.
    }
    try {
        VerifyCopy(result.retained_original, result.backup_directory, tree);
    } catch (...) {
        result.original_differs = true;
    }
    return result;
}

} // namespace FrontendCommon::SaveRecovery
