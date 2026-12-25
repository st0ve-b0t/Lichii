// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <cstddef>
#include <iterator>
#include <utility>
#ifdef _WIN32
#include <windows.h>
#endif
#include "common/assert.h"
#include "common/fs/file.h"
#include "common/fs/fs.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "core/file_sys/errors.h"
#include "core/file_sys/vfs/vfs.h"
#include "core/file_sys/vfs/vfs_real.h"

// For FileTimeStampRaw
#include <sys/stat.h>

#ifdef _WIN32
#include <cstdio> // _getmaxstdio
#else
#include <sys/resource.h> // getrlimit
#endif

#ifdef _MSC_VER
#define stat _stat64
#endif

#ifdef __ANDROID__
#include "common/fs/fs_android.h"
#endif

namespace FileSys {



namespace FS = Common::FS;

namespace {

// Files the cache keeps open. It has to stay below the process's open-file limit (the C runtime's
// on Windows, RLIMIT_NOFILE elsewhere) with room to spare: at the limit every other open fails
// (saves, shader caches, and the cache's own next file, which it only evicts for once it reaches
// its cap).
size_t MaxOpenFiles() {
#ifdef _WIN32
    static const size_t limit = static_cast<size_t>((std::max)(_getmaxstdio() - 512, 64));
#else
    static const size_t limit = [] {
        struct rlimit rl;
        if (getrlimit(RLIMIT_NOFILE, &rl) != 0 || rl.rlim_cur == RLIM_INFINITY) {
            return size_t{8192};
        }
        return static_cast<size_t>(std::max<rlim_t>(rl.rlim_cur, 576) - 512);
    }();
#endif
    return (std::min)(size_t{8192}, limit);
}

bool IsWithinRoot(std::string_view root, std::string_view full_path) {
    if (root.empty())
        return true;

    if (full_path.size() < root.size() || full_path.substr(0, root.size()) != root)
        return false;

    return full_path.size() == root.size() || full_path[root.size()] == '/' || full_path[root.size()] == '\\';
}

constexpr FS::FileAccessMode ModeFlagsToFileAccessMode(OpenMode mode) {
    switch (mode) {
    case OpenMode::Read:
        return FS::FileAccessMode::Read;
    case OpenMode::Write:
    case OpenMode::ReadWrite:
    case OpenMode::AllowAppend:
    case OpenMode::All:
        return FS::FileAccessMode::ReadWrite;
    default:
        return {};
    }
}

} // Anonymous namespace

RealVfsFilesystem::RealVfsFilesystem() : RealVfsFilesystem(MaxOpenFiles()) {}

RealVfsFilesystem::RealVfsFilesystem(std::size_t max_open_files_)
    : VfsFilesystem(nullptr), state(std::make_shared<RealVfsSharedState>(max_open_files_)) {}

RealVfsFilesystem::~RealVfsFilesystem() {
    // Files outliving this object only touch the shared state block, which
    // stays valid until the last file referencing it is gone. Mark the
    // filesystem as gone so outstanding files stop mutating the reference
    // lists, cache and observers during teardown (see Lichii #1673).
    // Taken so a file operation that is mid-call into this object finishes
    // before teardown continues, and later ones see alive == false.
    std::scoped_lock lk{state->list_lock};
    state->alive.store(false);
}

std::string RealVfsFilesystem::GetName() const {
    return "Real";
}

bool RealVfsFilesystem::IsReadable() const {
    return true;
}

bool RealVfsFilesystem::IsWritable() const {
    return true;
}

VfsEntryType RealVfsFilesystem::GetEntryType(std::string_view path_) const {
    const auto path = FS::SanitizePath(path_, FS::DirectorySeparator::PlatformDefault);
    if (!FS::Exists(path)) {
        return VfsEntryType::None;
    }
    if (FS::IsDir(path)) {
        return VfsEntryType::Directory;
    }

    return VfsEntryType::File;
}

VirtualFile RealVfsFilesystem::OpenFileFromEntry(std::string_view path_, std::optional<u64> size,
                                                 OpenMode perms) {
    const auto path = FS::SanitizePath(path_, FS::DirectorySeparator::PlatformDefault);
    std::scoped_lock lk{state->list_lock};
    return OpenFileLocked(path, size, perms);
}

VirtualFile RealVfsFilesystem::OpenFileLocked(const std::string& path, std::optional<u64> size,
                                              OpenMode perms) {
    if (auto it = state->cache.find(path); it != state->cache.end()) {
        if (auto file = it->second.file.lock(); file) {
            return file;
        }
        CloseReferenceLocked(*state, *it->second.reference);
        DetachReferenceLocked(*state, it);
    }

    if (!size && !FS::IsFile(path)) {
        return nullptr;
    }

    auto reference = std::make_unique<FileReference>();
    reference->path = path;
    reference->size = size;
    auto file = std::make_shared<RealVfsFile>(*this, state, std::move(reference), perms);
    InsertReferenceIntoListLocked(*state, *file->reference);
    state->cache[path] = {file, file->reference.get()};

    return file;
}

VirtualFile RealVfsFilesystem::OpenFile(std::string_view path_, OpenMode perms) {
    return OpenFileFromEntry(path_, {}, perms);
}

VirtualFile RealVfsFilesystem::CreateFile(std::string_view path_, OpenMode perms) {
    const auto path = FS::SanitizePath(path_, FS::DirectorySeparator::PlatformDefault);
    std::unique_lock lk{state->list_lock};
#ifdef _WIN32
    CloseCachedReferenceLocked(*state, lk, path);
#endif
    const auto entry = state->cache.find(path);

    // Current usages of CreateFile expect to delete the contents of an existing file.
    if (FS::IsFile(path)) {
        FS::IOFile temp{path, FS::FileAccessMode::Write, FS::FileType::BinaryFile};

        if (!temp.IsOpen()) {
            return nullptr;
        }
    } else if (!FS::NewFile(path)) {
        return nullptr;
    }

    if (entry != state->cache.end()) {
        entry->second.reference->size.reset();
        DetachReferenceLocked(*state, entry);
    }
    return OpenFileLocked(path, {}, perms);
}

VirtualFile RealVfsFilesystem::CopyFile(std::string_view old_path_, std::string_view new_path_) {
    // Unused
    return nullptr;
}

VirtualFile RealVfsFilesystem::MoveFile(std::string_view old_path_, std::string_view new_path_) {
    const auto old_path = FS::SanitizePath(old_path_, FS::DirectorySeparator::PlatformDefault);
    const auto new_path = FS::SanitizePath(new_path_, FS::DirectorySeparator::PlatformDefault);
    std::unique_lock lk{state->list_lock};
    if (!RenameFileLocked(*state, lk, old_path, new_path)) {
        return nullptr;
    }
    return OpenFileLocked(new_path, {}, OpenMode::ReadWrite);
}

std::error_code RealVfsFilesystem::ReplaceFileContents(const std::filesystem::path& staging,
                                                       const std::filesystem::path& destination) {
    const auto path = FS::SanitizePath(FS::PathToUTF8String(destination),
                                       FS::DirectorySeparator::PlatformDefault);
    std::unique_lock lk{state->list_lock};
    CloseCachedReferenceLocked(*state, lk, path);

    std::error_code ec;
#ifdef _WIN32
    if (!MoveFileExW(staging.c_str(), destination.c_str(), MOVEFILE_REPLACE_EXISTING)) {
        ec = std::error_code{static_cast<int>(GetLastError()), std::system_category()};
    }
#else
    std::filesystem::rename(staging, destination, ec);
#endif
    if (!ec) {
        if (const auto entry = state->cache.find(path); entry != state->cache.end()) {
            entry->second.reference->size.reset();
        }
    }
    return ec;
}

bool RealVfsFilesystem::RenameFileLocked(RealVfsSharedState& state,
                                         std::unique_lock<std::mutex>& lk,
                                         const std::string& old_path, const std::string& new_path) {
    if (old_path == new_path) {
        return false;
    }
#ifdef _WIN32
    CloseCachedReferenceLocked(state, lk, old_path);
#endif
    if (!FS::RenameFile(old_path, new_path)) {
        return false;
    }

    if (auto destination = state.cache.find(new_path); destination != state.cache.end()) {
        DetachReferenceLocked(state, destination);
    }
#ifndef _WIN32
    CloseCachedReferenceLocked(state, lk, old_path);
#endif
    if (const auto source = state.cache.find(old_path); source != state.cache.end()) {
        auto entry = state.cache.extract(source);
        entry.key() = new_path;
        entry.mapped().reference->path = new_path;
        state.cache.insert(std::move(entry));
    }
    return true;
}

bool RealVfsFilesystem::DeleteFile(std::string_view path_) {
    return DeleteFileWithResult(path_).IsSuccess();
}

Result RealVfsFilesystem::DeleteFileWithResult(std::string_view path_) {
    const auto path = FS::SanitizePath(path_, FS::DirectorySeparator::PlatformDefault);
    std::unique_lock lk{state->list_lock};
#ifdef _WIN32
    CloseCachedReferenceLocked(*state, lk, path);
#endif
    const auto entry = state->cache.find(path);
    std::error_code ec;
    if (!FS::RemoveFile(std::filesystem::path{FS::ToU8String(path)}, ec)) {
#ifdef _WIN32
        if (ec == std::error_code{ERROR_SHARING_VIOLATION, std::system_category()} ||
            ec == std::error_code{ERROR_LOCK_VIOLATION, std::system_category()}) {
            return ResultTargetLocked;
        }
#endif
        if (ec == std::errc::permission_denied || ec == std::errc::read_only_file_system) {
            return ResultPermissionDenied;
        }
        if (ec == std::errc::invalid_argument || ec == std::errc::is_a_directory) {
            return ResultInvalidPath;
        }
        return ResultUnknown;
    }
    if (entry != state->cache.end()) {
        DetachReferenceLocked(*state, entry);
    }
    return ResultSuccess;
}

VirtualDir RealVfsFilesystem::OpenDirectory(std::string_view path_, OpenMode perms) {
    const auto path = FS::SanitizePath(path_, FS::DirectorySeparator::PlatformDefault);
    return std::make_shared<RealVfsDirectory>(*this, path, perms);
}

VirtualDir RealVfsFilesystem::CreateDirectory(std::string_view path_, OpenMode perms) {
    const auto path = FS::SanitizePath(path_, FS::DirectorySeparator::PlatformDefault);
    if (!FS::CreateDirs(path)) {
        return nullptr;
    }
    return std::make_shared<RealVfsDirectory>(*this, path, perms);
}

VirtualDir RealVfsFilesystem::CopyDirectory(std::string_view old_path_,
                                            std::string_view new_path_) {
    // Unused
    return nullptr;
}

VirtualDir RealVfsFilesystem::MoveDirectory(std::string_view old_path_,
                                            std::string_view new_path_) {
    const auto old_path = FS::SanitizePath(old_path_, FS::DirectorySeparator::PlatformDefault);
    const auto new_path = FS::SanitizePath(new_path_, FS::DirectorySeparator::PlatformDefault);

    if (!FS::RenameDir(old_path, new_path)) {
        return nullptr;
    }
    return OpenDirectory(new_path, OpenMode::ReadWrite);
}

bool RealVfsFilesystem::DeleteDirectory(std::string_view path_) {
    const auto path = FS::SanitizePath(path_, FS::DirectorySeparator::PlatformDefault);
    return FS::RemoveDirRecursively(path);
}

void RealVfsFilesystem::RefreshReferenceLocked(RealVfsSharedState& state, FileReference& reference,
                                               OpenMode perms) {
    // The owning filesystem is gone: leave the reference lists untouched. The
    // caller still owns `reference` and may keep using an already-open handle,
    // but nothing is reopened or re-linked after teardown.
    if (!state.alive.load()) {
        return;
    }

    // Temporarily remove from list.
    RemoveReferenceFromListLocked(state, reference);

    // Restore file if needed.
    if (!reference.file && !reference.detached) {
        EvictSingleReferenceLocked(state);

        reference.file = FS::FileOpen(reference.path, ModeFlagsToFileAccessMode(perms),
                                      FS::FileType::BinaryFile);
        if (reference.file) {
            state.num_open_files++;
        }
    }

    // Reinsert into list.
    InsertReferenceIntoListLocked(state, reference);
}

void RealVfsFilesystem::DropReference(RealVfsSharedState& state, FileReference& reference) {
    // Safe to run after the owning filesystem is gone: everything this touches
    // lives in the shared block, which outlives every file using it.
    std::scoped_lock lk{state.list_lock};

    // Remove from list.
    RemoveReferenceFromListLocked(state, reference);
    if (const auto it = state.cache.find(reference.path);
        it != state.cache.end() && it->second.reference == &reference) {
        state.cache.erase(it);
    }

    // Close the file.
    if (reference.file) {
        CloseFileLocked(state, reference);
    }
}

void RealVfsFilesystem::DetachReferenceLocked(RealVfsSharedState& state,
                                              RealVfsSharedState::FileCache::iterator entry) {
    entry->second.reference->detached = true;
    state.cache.erase(entry);
}

void RealVfsFilesystem::CloseCachedReferenceLocked(RealVfsSharedState& state,
                                                   std::unique_lock<std::mutex>& lk,
                                                   const std::string& path) {
    while (true) {
        const auto it = state.cache.find(path);
        if (it == state.cache.end()) {
            return;
        }
        FileReference* const ref = it->second.reference;
        if (!ref->file) {
            return;
        }
        if (ref->active_reads == 0) {
            CloseReferenceLocked(state, *ref);
            return;
        }
        auto keep_alive = it->second.file.lock();
        if (!keep_alive) {
            CloseReferenceLocked(state, *ref);
            return;
        }
        ref->pending_closes++;
        state.reads_cv.wait(lk, [&] { return ref->active_reads == 0; });
        if (--ref->pending_closes == 0) {
            state.reads_cv.notify_all();
        }
        if (ref->file) {
            CloseReferenceLocked(state, *ref);
        }
        lk.unlock();
        keep_alive.reset();
        lk.lock();
    }
}

void RealVfsFilesystem::CloseReferenceLocked(RealVfsSharedState& state, FileReference& reference) {
    if (!reference.file) {
        return;
    }
    RemoveReferenceFromListLocked(state, reference);
    CloseFileLocked(state, reference);
    InsertReferenceIntoListLocked(state, reference);
}

void RealVfsFilesystem::CloseFileLocked(RealVfsSharedState& state, FileReference& reference) {
    if (reference.wrote) {
        const bool had_error = reference.file->HasError();
        if (!reference.file->Close() || had_error) {
            reference.pending_close_error = true;
            for (const auto& observer : state.writeback_observers) {
                if (IsWithinRoot(observer.path, reference.path)) {
                    if (const auto failed = observer.failed.lock()) {
                        failed->store(true);
                    }
                }
            }
        }
    }
    reference.file.reset();
    reference.wrote = false;
    state.num_open_files--;
}

void RealVfsFilesystem::EvictSingleReferenceLocked(RealVfsSharedState& state) {
    if (state.num_open_files < state.max_open_files || state.open_references.empty()) {
        return;
    }

    for (auto it = state.open_references.rbegin(); it != state.open_references.rend(); ++it) {
        if (it->active_reads == 0 && it->pending_closes == 0) {
            CloseReferenceLocked(state, *it);
            return;
        }
    }
}

void RealVfsFilesystem::InsertReferenceIntoListLocked(RealVfsSharedState& state,
                                                      FileReference& reference) {
    if (reference.file) {
        state.open_references.push_front(reference);
    } else {
        state.closed_references.push_front(reference);
    }
}

void RealVfsFilesystem::RemoveReferenceFromListLocked(RealVfsSharedState& state,
                                                      FileReference& reference) {
    if (reference.file) {
        state.open_references.erase(state.open_references.iterator_to(reference));
    } else {
        state.closed_references.erase(state.closed_references.iterator_to(reference));
    }
}

RealVfsFile::RealVfsFile(RealVfsFilesystem& base_, std::shared_ptr<RealVfsSharedState> state_,
                         std::unique_ptr<FileReference> reference_, OpenMode perms_)
    : base(base_), state(std::move(state_)), reference(std::move(reference_)), perms(perms_) {}

RealVfsFile::~RealVfsFile() {
    RealVfsFilesystem::DropReference(*state, *reference);
}

std::string RealVfsFile::GetName() const {
    std::scoped_lock lk{state->list_lock};
    const auto& path = reference->path;
#ifdef __ANDROID__
    if (path[0] != '/') {
        return FS::Android::GetFilename(path);
    }
#endif
    // The last path component.
    const auto end = path.find_last_not_of("\\/");
    if (end == std::string::npos) {
        return "";
    }
    const auto separator = path.find_last_of("\\/", end);
    const auto begin = separator == std::string::npos ? 0 : separator + 1;
    return path.substr(begin, end + 1 - begin);
}

std::size_t RealVfsFile::GetSize() const {
    std::scoped_lock lk{state->list_lock};
    if (reference->size && !reference->detached) {
        return *reference->size;
    }
    RealVfsFilesystem::RefreshReferenceLocked(*state, *reference, perms);
    return reference->file ? reference->file->GetSize() : 0;
}

bool RealVfsFile::Resize(std::size_t new_size) {
    std::scoped_lock lk{state->list_lock};
    reference->size.reset();
    RealVfsFilesystem::RefreshReferenceLocked(*state, *reference, perms);
    return reference->file ? reference->file->SetSize(new_size) : false;
}

VirtualDir RealVfsFile::GetContainingDirectory() const {
    // The lock stays held across OpenDirectory: the filesystem destructor takes
    // it before marking the state dead, so the owner cannot go away mid-call.
    // OpenDirectory does not take list_lock itself.
    std::scoped_lock lk{state->list_lock};
    // The owning filesystem is gone: there is nothing left to open the
    // directory with.
    if (!state->alive.load()) {
        return nullptr;
    }
    return base.OpenDirectory(FS::GetParentPath(reference->path), perms);
}

bool RealVfsFile::IsWritable() const {
    return True(perms & OpenMode::Write);
}

bool RealVfsFile::IsReadable() const {
    return True(perms & OpenMode::Read);
}

std::size_t RealVfsFile::Read(u8* data, std::size_t length, std::size_t offset) const {
    if (!IsWritable()) {
        std::shared_ptr<FS::IOFile> io_file;
        {
            std::unique_lock lk{state->list_lock};
            state->reads_cv.wait(lk, [&] { return reference->pending_closes == 0; });
            RealVfsFilesystem::RefreshReferenceLocked(*state, *reference, perms);
            io_file = reference->file;
            if (io_file) {
                reference->active_reads++;
            }
        }
        if (!io_file) {
            return 0;
        }
        const std::size_t read = io_file->ReadAt(static_cast<u64>(offset), std::span{data, length});
        io_file.reset();
        {
            std::scoped_lock lk{state->list_lock};
            if (--reference->active_reads == 0 && reference->pending_closes > 0) {
                state->reads_cv.notify_all();
            }
        }
        return read;
    }
    std::scoped_lock lk{state->list_lock};
    RealVfsFilesystem::RefreshReferenceLocked(*state, *reference, perms);
    if (!reference->file || !reference->file->Seek(static_cast<s64>(offset))) {
        return 0;
    }
    return reference->file->ReadSpan(std::span{data, length});
}

std::size_t RealVfsFile::Write(const u8* data, std::size_t length, std::size_t offset) {
    std::scoped_lock lk{state->list_lock};
    reference->size.reset();
    RealVfsFilesystem::RefreshReferenceLocked(*state, *reference, perms);
    if (!reference->file || !reference->file->Seek(static_cast<s64>(offset))) {
        return 0;
    }
    const auto written = reference->file->WriteSpan(std::span{data, length});
    reference->wrote |= written != 0;
    return written;
}

bool RealVfsFile::Flush() {
    if (!IsWritable()) {
        return true;
    }
    std::scoped_lock lk{state->list_lock};
    const bool close_failed = std::exchange(reference->pending_close_error, false);
    const bool flushed = !reference->file || (reference->file->Flush() && !reference->file->HasError());
    return flushed && !close_failed;
}

bool RealVfsFile::Rename(std::string_view name) {
    std::unique_lock lk{state->list_lock};
    // The owning filesystem is gone: the cache this would re-key is no longer
    // being maintained.
    if (!state->alive.load()) {
        return false;
    }
    if (reference->detached) {
        return false;
    }
    const std::string path = reference->path;
    const auto new_path = FS::SanitizePath(FS::GetParentPath(path) + '/' + std::string(name),
                                           FS::DirectorySeparator::PlatformDefault);
    return RealVfsFilesystem::RenameFileLocked(*state, lk, path, new_path);
}

// TODO(DarkLordZach): MSVC would not let me combine the following two functions using 'if
// constexpr' because there is a compile error in the branch not used.

template <>
std::vector<VirtualFile> RealVfsDirectory::IterateEntries<RealVfsFile, VfsFile>() const {
    if (perms == OpenMode::AllowAppend) {
        return {};
    }

    std::vector<VirtualFile> out;

    const FS::DirEntryCallable callback = [this,
                                           &out](const std::filesystem::directory_entry& entry) {
        const auto full_path_string = FS::PathToUTF8String(entry.path());

        out.emplace_back(base.OpenFileFromEntry(full_path_string, entry.file_size(), perms));

        return true;
    };

    FS::IterateDirEntries(path, callback, FS::DirEntryFilter::File);

    return out;
}

template <>
std::vector<VirtualDir> RealVfsDirectory::IterateEntries<RealVfsDirectory, VfsDirectory>() const {
    if (perms == OpenMode::AllowAppend) {
        return {};
    }

    std::vector<VirtualDir> out;

    const FS::DirEntryCallable callback = [this,
                                           &out](const std::filesystem::directory_entry& entry) {
        const auto full_path_string = FS::PathToUTF8String(entry.path());

        out.emplace_back(base.OpenDirectory(full_path_string, perms));

        return true;
    };

    FS::IterateDirEntries(path, callback, FS::DirEntryFilter::Directory);

    return out;
}

RealVfsDirectory::RealVfsDirectory(RealVfsFilesystem& base_, const std::string& path_,
                                   OpenMode perms_)
    : base(base_), path(FS::RemoveTrailingSlash(path_)), parent_path(FS::GetParentPath(path)),
      path_components(FS::SplitPathComponentsCopy(path)), perms(perms_) {
    if (!FS::Exists(path) && True(perms & OpenMode::Write)) {
        void(FS::CreateDirs(path));
    }
}

RealVfsDirectory::~RealVfsDirectory() = default;

std::shared_ptr<const std::atomic_bool> RealVfsDirectory::WatchWritebackErrors() {
    auto failed = std::make_shared<std::atomic_bool>(false);
    std::scoped_lock lk{base.state->list_lock};
    std::erase_if(base.state->writeback_observers,
                  [](const auto& observer) { return observer.failed.expired(); });
    base.state->writeback_observers.push_back({path, failed});
    return failed;
}

VirtualFile RealVfsDirectory::GetFileRelative(std::string_view relative_path) const {
    const auto full_path = FS::SanitizePath(path + '/' + std::string(relative_path));
    if (!FS::Exists(full_path) || FS::IsDir(full_path)
        || !IsWithinRoot(FS::SanitizePath(path), full_path)) {
        return nullptr;
    }
    return base.OpenFile(full_path, perms);
}

VirtualDir RealVfsDirectory::GetDirectoryRelative(std::string_view relative_path) const {
    const auto full_path = FS::SanitizePath(path + '/' + std::string(relative_path));
    if (!FS::Exists(full_path) || !FS::IsDir(full_path)
        || !IsWithinRoot(FS::SanitizePath(path), full_path)) {
        return nullptr;
    }
    return base.OpenDirectory(full_path, perms);
}

VirtualFile RealVfsDirectory::GetFile(std::string_view name) const {
    return GetFileRelative(name);
}

VirtualDir RealVfsDirectory::GetSubdirectory(std::string_view name) const {
    return GetDirectoryRelative(name);
}

VirtualFile RealVfsDirectory::CreateFileRelative(std::string_view relative_path) {
    const auto full_path = FS::SanitizePath(path + '/' + std::string(relative_path));
    if (!FS::CreateParentDirs(full_path) || !IsWithinRoot(FS::SanitizePath(path), full_path)) {
        return nullptr;
    }
    return base.CreateFile(full_path, perms);
}

VirtualDir RealVfsDirectory::CreateDirectoryRelative(std::string_view relative_path) {
    const auto full_path = FS::SanitizePath(path + '/' + std::string(relative_path));
    return base.CreateDirectory(full_path, perms);
}

bool RealVfsDirectory::DeleteSubdirectoryRecursive(std::string_view name) {
    const auto full_path = FS::SanitizePath(this->path + '/' + std::string(name));
    return FS::RemoveDirRecursively(full_path);
}

std::vector<VirtualFile> RealVfsDirectory::GetFiles() const {
    return IterateEntries<RealVfsFile, VfsFile>();
}

FileTimeStampRaw RealVfsDirectory::GetFileTimeStamp(std::string_view path_) const {
    const auto full_path = FS::SanitizePath(path + '/' + std::string(path_));
    const auto fs_path = std::filesystem::path{FS::ToU8String(full_path)};

#ifdef _WIN32
    struct _stat64 file_status;
    const auto stat_result = _wstat64(fs_path.c_str(), &file_status);
#else
    struct stat file_status;
    const auto stat_result = stat(fs_path.c_str(), &file_status);
#endif

    if (stat_result != 0) {
        return {};
    }

    return {
        .created{static_cast<u64>(file_status.st_ctime)},
        .accessed{static_cast<u64>(file_status.st_atime)},
        .modified{static_cast<u64>(file_status.st_mtime)},
    };
}

std::vector<VirtualDir> RealVfsDirectory::GetSubdirectories() const {
    return IterateEntries<RealVfsDirectory, VfsDirectory>();
}

bool RealVfsDirectory::IsWritable() const {
    return True(perms & OpenMode::Write);
}

bool RealVfsDirectory::IsReadable() const {
    return True(perms & OpenMode::Read);
}

std::string RealVfsDirectory::GetName() const {
    return path_components.empty() ? "" : std::string(path_components.back());
}

VirtualDir RealVfsDirectory::GetParentDirectory() const {
    if (path_components.size() <= 1) {
        return nullptr;
    }

    return base.OpenDirectory(parent_path, perms);
}

VirtualDir RealVfsDirectory::CreateSubdirectory(std::string_view name) {
    // A name read from a game's files can hold "..", which must not lead out of this directory.
    const auto subdir_path = FS::SanitizePath((path + '/').append(name));
    if (!IsWithinRoot(FS::SanitizePath(path), subdir_path)) {
        return nullptr;
    }
    return base.CreateDirectory(subdir_path, perms);
}

VirtualFile RealVfsDirectory::CreateFile(std::string_view name) {
    const auto file_path = FS::SanitizePath((path + '/').append(name));
    if (!IsWithinRoot(FS::SanitizePath(path), file_path)) {
        return nullptr;
    }
    return base.CreateFile(file_path, perms);
}

bool RealVfsDirectory::DeleteSubdirectory(std::string_view name) {
    const std::string subdir_path = (path + '/').append(name);
    return FS::RemoveDir(subdir_path);
}

bool RealVfsDirectory::DeleteFile(std::string_view name) {
    return DeleteFileWithResult(name).IsSuccess();
}

Result RealVfsDirectory::DeleteFileWithResult(std::string_view name) {
    const std::string file_path = (path + '/').append(name);
    return base.DeleteFileWithResult(file_path);
}

bool RealVfsDirectory::Rename(std::string_view name) {
    const std::string new_name = (parent_path + '/').append(name);
    return base.MoveFile(path, new_name) != nullptr;
}

std::string RealVfsDirectory::GetFullPath() const {
    auto out = path;
    std::replace(out.begin(), out.end(), '\\', '/');
    return out;
}

std::map<std::string, VfsEntryType, std::less<>> RealVfsDirectory::GetEntries() const {
    if (perms == OpenMode::AllowAppend) {
        return {};
    }

    std::map<std::string, VfsEntryType, std::less<>> out;

    const FS::DirEntryCallable callback = [&out](const std::filesystem::directory_entry& entry) {
        const auto filename = FS::PathToUTF8String(entry.path().filename());
        out.insert_or_assign(filename,
                             entry.is_directory() ? VfsEntryType::Directory : VfsEntryType::File);
        return true;
    };

    FS::IterateDirEntries(path, callback);

    return out;
}

} // namespace FileSys
