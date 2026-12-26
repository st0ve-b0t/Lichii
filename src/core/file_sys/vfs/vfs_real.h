// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <condition_variable>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>
#include "common/intrusive_list.h"
#include "core/file_sys/fs_filesystem.h"
#include "core/file_sys/vfs/vfs.h"

namespace Common::FS {
class IOFile;
}

namespace FileSys {

struct FileReference : public Common::IntrusiveListBaseNode<FileReference> {
    std::string path;
    std::optional<u64> size;
    std::shared_ptr<Common::FS::IOFile> file{};
    bool pending_close_error{};
    bool detached{};
    bool wrote{};
    size_t active_reads{};
    size_t pending_closes{};
};

class RealVfsFile;
class RealVfsDirectory;

// State shared between a RealVfsFilesystem and every file it hands out. The
// filesystem owns one reference and each RealVfsFile holds another, so the
// block stays valid until the last file using it is gone, even when a file
// outlives its filesystem (see Lichii #1673). `alive` flips to false when the
// filesystem is destroyed; afterwards files keep using already-open handles
// but stop mutating the reference lists, cache and observer list, and
// operations that need the filesystem itself fail cleanly.
struct RealVfsSharedState {
    explicit RealVfsSharedState(std::size_t max_open_files_) : max_open_files(max_open_files_) {}

    using ReferenceListType = Common::IntrusiveListBaseTraits<FileReference>::ListType;
    struct CacheEntry {
        std::weak_ptr<VfsFile> file;
        FileReference* reference;
    };
    using FileCache = std::map<std::string, CacheEntry, std::less<>>;
    FileCache cache;
    struct WritebackObserver {
        std::string path;
        std::weak_ptr<std::atomic_bool> failed;
    };
    std::vector<WritebackObserver> writeback_observers;
    ReferenceListType open_references;
    ReferenceListType closed_references;
    std::mutex list_lock;
    std::condition_variable reads_cv;
    const std::size_t max_open_files;
    std::size_t num_open_files{};
    std::atomic_bool alive{true};
};

class RealVfsFilesystem : public VfsFilesystem {
public:
    RealVfsFilesystem();
    explicit RealVfsFilesystem(std::size_t max_open_files_);
    ~RealVfsFilesystem() override;

    std::string GetName() const override;
    bool IsReadable() const override;
    bool IsWritable() const override;
    VfsEntryType GetEntryType(std::string_view path) const override;
    VirtualFile OpenFile(std::string_view path, OpenMode perms = OpenMode::Read) override;
    VirtualFile CreateFile(std::string_view path, OpenMode perms = OpenMode::ReadWrite) override;
    VirtualFile CopyFile(std::string_view old_path, std::string_view new_path) override;
    VirtualFile MoveFile(std::string_view old_path, std::string_view new_path) override;
    // Publishes a closed staging file. Existing VFS readers reopen the destination on next use.
    std::error_code ReplaceFileContents(const std::filesystem::path& staging,
                                        const std::filesystem::path& destination);
    bool DeleteFile(std::string_view path) override;
    VirtualDir OpenDirectory(std::string_view path, OpenMode perms = OpenMode::Read) override;
    VirtualDir CreateDirectory(std::string_view path,
                               OpenMode perms = OpenMode::ReadWrite) override;
    VirtualDir CopyDirectory(std::string_view old_path, std::string_view new_path) override;
    VirtualDir MoveDirectory(std::string_view old_path, std::string_view new_path) override;
    bool DeleteDirectory(std::string_view path) override;

private:
    std::shared_ptr<RealVfsSharedState> state;

private:
    friend class RealVfsFile;
    static void RefreshReferenceLocked(RealVfsSharedState& state, FileReference& reference,
                                       OpenMode perms);
    static void DropReference(RealVfsSharedState& state, FileReference& reference);

private:
    friend class RealVfsDirectory;
    VirtualFile OpenFileFromEntry(std::string_view path, std::optional<u64> size,
                                  OpenMode perms = OpenMode::Read);

private:
    VirtualFile OpenFileLocked(const std::string& path, std::optional<u64> size, OpenMode perms);
    static bool RenameFileLocked(RealVfsSharedState& state, std::unique_lock<std::mutex>& lk,
                                 const std::string& old_path, const std::string& new_path);
    Result DeleteFileWithResult(std::string_view path);
    static void DetachReferenceLocked(RealVfsSharedState& state,
                                      RealVfsSharedState::FileCache::iterator entry);
    static void CloseCachedReferenceLocked(RealVfsSharedState& state,
                                           std::unique_lock<std::mutex>& lk,
                                           const std::string& path);
    static void CloseReferenceLocked(RealVfsSharedState& state, FileReference& reference);
    static void CloseFileLocked(RealVfsSharedState& state, FileReference& reference);
    static void EvictSingleReferenceLocked(RealVfsSharedState& state);
    static void InsertReferenceIntoListLocked(RealVfsSharedState& state, FileReference& reference);
    static void RemoveReferenceFromListLocked(RealVfsSharedState& state, FileReference& reference);
};

// An implementation of VfsFile that represents a file on the user's computer.
class RealVfsFile : public VfsFile {
    friend class RealVfsDirectory;
    friend class RealVfsFilesystem;

public:
    RealVfsFile(RealVfsFilesystem& base, std::shared_ptr<RealVfsSharedState> state,
                std::unique_ptr<FileReference> reference, OpenMode perms);
    ~RealVfsFile() override;

    std::string GetName() const override;
    std::size_t GetSize() const override;
    bool Resize(std::size_t new_size) override;
    VirtualDir GetContainingDirectory() const override;
    bool IsWritable() const override;
    bool IsReadable() const override;
    std::size_t Read(u8* data, std::size_t length, std::size_t offset) const override;
    std::size_t Write(const u8* data, std::size_t length, std::size_t offset) override;
    bool Flush() override;
    bool Rename(std::string_view name) override;

private:

    RealVfsFilesystem& base;
    std::shared_ptr<RealVfsSharedState> state;
    std::unique_ptr<FileReference> reference;
    OpenMode perms;
};

// An implementation of VfsDirectory that represents a directory on the user's computer.
class RealVfsDirectory : public VfsDirectory {
    friend class RealVfsFilesystem;

public:
    RealVfsDirectory(RealVfsFilesystem& base, const std::string& path,
                     OpenMode perms = OpenMode::Read);
    ~RealVfsDirectory() override;

    std::shared_ptr<const std::atomic_bool> WatchWritebackErrors() override;

    VirtualFile GetFileRelative(std::string_view relative_path) const override;
    VirtualDir GetDirectoryRelative(std::string_view relative_path) const override;
    VirtualFile GetFile(std::string_view name) const override;
    VirtualDir GetSubdirectory(std::string_view name) const override;
    VirtualFile CreateFileRelative(std::string_view relative_path) override;
    VirtualDir CreateDirectoryRelative(std::string_view relative_path) override;
    bool DeleteSubdirectoryRecursive(std::string_view name) override;
    std::vector<VirtualFile> GetFiles() const override;
    FileTimeStampRaw GetFileTimeStamp(std::string_view path) const override;
    std::vector<VirtualDir> GetSubdirectories() const override;
    bool IsWritable() const override;
    bool IsReadable() const override;
    std::string GetName() const override;
    VirtualDir GetParentDirectory() const override;
    VirtualDir CreateSubdirectory(std::string_view name) override;
    VirtualFile CreateFile(std::string_view name) override;
    bool DeleteSubdirectory(std::string_view name) override;
    bool DeleteFile(std::string_view name) override;
    Result DeleteFileWithResult(std::string_view name) override;
    bool Rename(std::string_view name) override;
    std::string GetFullPath() const override;
    std::map<std::string, VfsEntryType, std::less<>> GetEntries() const override;

private:
    template <typename T, typename R>
    std::vector<std::shared_ptr<R>> IterateEntries() const;

    RealVfsFilesystem& base;
    std::string path;
    std::string parent_path;
    std::vector<std::string> path_components;
    OpenMode perms;
};

} // namespace FileSys
