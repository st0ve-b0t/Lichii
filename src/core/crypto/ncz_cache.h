// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>
#include "common/common_types.h"

namespace Core::Crypto {

// Private, exclusively created, delete-on-close scratch storage. The owner serializes access.
class NczCache {
public:
    /// What a cache should leave free on its disk, as NupContainer::SpillFreeSpaceMargin.
    static constexpr u64 FreeSpaceMargin = u64{1} << 30;

    /// `size` is the most the owner writes. Nothing is reserved: it only decides the folder.
    explicit NczCache(u64 size = 0);
    NczCache(u64 size, std::vector<std::filesystem::path> folders);
    virtual ~NczCache();
    NczCache(const NczCache&) = delete;
    NczCache& operator=(const NczCache&) = delete;

    /// The "ncz" folder in the cache directory, then the system's temporary folder (none on
    /// Android). A TMPDIR set where the system has none by default goes first.
    static std::vector<std::filesystem::path> DefaultFolders();

    bool IsOpen() const;
    /// Replaces the backing file with a new, empty one, in the first folder with room for `size`
    /// and the margin, or else for `size` alone. One where a cache of this size failed comes after
    /// those, and one without room last. The most free space decides between folders short of the
    /// margin or of `size`.
    bool Open();
    void Close();
    /// Closes the file, which frees its space, after a read or write of it failed. Returns
    /// whether another folder has room for `size` and hasn't refused it; the next Open takes it.
    bool CloseAfterFault();
    /// The folder of the last file opened.
    const std::filesystem::path& Folder() const {
        return current;
    }
    /// That folder with its free space, for the log.
    std::string DescribeFolder() const;
    virtual bool Write(std::span<const u8> bytes, u64 offset);
    virtual std::size_t Read(std::span<u8> bytes, u64 offset);

    /// The bytes free to the process at a folder, or nothing when it cannot be told (it then
    /// counts as having room). std::filesystem::space by default.
    using FreeSpaceProvider = std::optional<u64> (*)(const std::filesystem::path& folder);
    /// Tests only: replaces the provider for every cache; null restores the default.
    static void SetFreeSpaceProviderForTest(FreeSpaceProvider provider);

private:
    bool OpenIn(const std::filesystem::path& folder);
    bool Seek(u64 offset);

    const u64 size;
    const std::vector<std::filesystem::path> folders;
    std::filesystem::path current;
    std::filesystem::path faulted;
    u64 written{}; ///< The end of what the open file holds
    std::FILE* file{};
};

} // namespace Core::Crypto
