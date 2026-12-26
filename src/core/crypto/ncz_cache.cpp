// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <utility>
#include <vector>
#include <fmt/format.h>
#include "common/fs/path_util.h"
#include "core/crypto/ncz_cache.h"

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <windows.h>

#include <sddl.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace Core::Crypto {

namespace {

std::atomic<NczCache::FreeSpaceProvider> free_space_provider{nullptr};

std::optional<u64> FreeSpaceAt(const std::filesystem::path& folder) {
    if (const auto provider = free_space_provider.load(std::memory_order_acquire)) {
        return provider(folder);
    }
    std::error_code ec;
    const auto info = std::filesystem::space(folder, ec);
    if (ec) {
        return std::nullopt;
    }
    return static_cast<u64>(info.available);
}

/// The smallest cache that failed in each folder although its free space had room for the rest of
/// it: a quota, or the largest file its file system can hold.
std::mutex refused_mutex;
std::map<std::filesystem::path, u64> refused_sizes;

void NoteRefusal(const std::filesystem::path& folder, u64 size) {
    std::scoped_lock lock{refused_mutex};
    const auto [it, added] = refused_sizes.try_emplace(folder, size);
    it->second = std::min(it->second, size);
}

bool WasRefused(const std::filesystem::path& folder, u64 size) {
    std::scoped_lock lock{refused_mutex};
    const auto it = refused_sizes.find(folder);
    return it != refused_sizes.end() && size >= it->second;
}

#ifndef __ANDROID__
/// macOS and Windows set a temporary folder for every process.
bool TemporaryFolderWasSet() {
#if defined(_WIN32) || defined(__APPLE__)
    return false;
#else
    const char* const value = std::getenv("TMPDIR");
    return value != nullptr && *value != '\0';
#endif
}
#endif

#ifdef _WIN32
/// Windows deletes a cache with its last handle, so only a power cut leaves one behind. Those in
/// use are open without sharing and cannot be deleted.
void RemoveLeftovers(const std::filesystem::path& folder) {
    std::error_code ec;
    for (std::filesystem::directory_iterator it{folder, ec}, end; !ec && it != end;
         it.increment(ec)) {
        std::error_code entry_ec;
        if (it->path().filename().native().starts_with(L"lichii-ncz-") &&
            it->is_regular_file(entry_ec)) {
            std::filesystem::remove(it->path(), entry_ec);
        }
    }
}
#endif

} // Anonymous namespace

std::vector<std::filesystem::path> NczCache::DefaultFolders() {
    std::vector<std::filesystem::path> result{
        Common::FS::GetEdenPath(Common::FS::EdenPath::CacheDir) / "ncz"};
#ifdef _WIN32
    static std::once_flag sweep;
    std::call_once(sweep, [&result] { RemoveLeftovers(result.front()); });
#endif
#ifndef __ANDROID__
    // Android sets no temporary directory variable, and the fallback isn't writable by apps.
    std::error_code ec;
    auto temporary = std::filesystem::temp_directory_path(ec);
    if (!ec) {
        result.insert(TemporaryFolderWasSet() ? result.begin() : result.end(),
                      std::move(temporary));
    }
#endif
    return result;
}

void NczCache::SetFreeSpaceProviderForTest(FreeSpaceProvider provider) {
    free_space_provider.store(provider, std::memory_order_release);
}

NczCache::NczCache(u64 size_) : NczCache{size_, DefaultFolders()} {}

NczCache::NczCache(u64 size_, std::vector<std::filesystem::path> folders_)
    : size{size_}, folders{std::move(folders_)} {
    Open();
}

bool NczCache::Open() {
    Close();
    enum class Rank { WithMargin, Fits, Refused, JustFaulted, NoRoom };
    struct Candidate {
        const std::filesystem::path* folder;
        Rank rank;
        u64 available;
    };
    std::vector<Candidate> candidates;
    for (const auto& folder : folders) {
        std::error_code ec;
        std::filesystem::create_directories(folder, ec);
        if (ec) {
            continue;
        }
        const u64 available = FreeSpaceAt(folder).value_or((std::numeric_limits<u64>::max)());
        if (available < size) {
            candidates.push_back({&folder, Rank::NoRoom, available});
        } else if (folder == faulted) {
            candidates.push_back({&folder, Rank::JustFaulted, 0});
        } else if (WasRefused(folder, size)) {
            candidates.push_back({&folder, Rank::Refused, 0});
        } else if (available - size < FreeSpaceMargin) {
            candidates.push_back({&folder, Rank::Fits, available});
        } else {
            candidates.push_back({&folder, Rank::WithMargin, 0});
        }
    }
    std::ranges::stable_sort(candidates, [](const Candidate& a, const Candidate& b) {
        return a.rank != b.rank ? a.rank < b.rank : a.available > b.available;
    });
    return std::ranges::any_of(candidates, [this](const Candidate& candidate) {
        if (!OpenIn(*candidate.folder)) {
            return false;
        }
        current = *candidate.folder;
        written = 0;
        return true;
    });
}

bool NczCache::CloseAfterFault() {
    // Before closing gives its space back: a disk something else filled is not a refusal.
    const auto left = IsOpen() ? FreeSpaceAt(current) : std::nullopt;
    if (left && *left >= size - std::min(size, written)) {
        NoteRefusal(current, size);
    }
    Close();
    faulted = current;
    return std::ranges::any_of(folders, [this](const std::filesystem::path& folder) {
        std::error_code ec;
        return folder != faulted && std::filesystem::is_directory(folder, ec) &&
               FreeSpaceAt(folder).value_or(size) >= size && !WasRefused(folder, size);
    });
}

std::string NczCache::DescribeFolder() const {
    if (current.empty()) {
        return "no usable folder";
    }
    const auto available = FreeSpaceAt(current);
    return fmt::format("{}, {} MiB free, up to {} MiB needed",
                       Common::FS::PathToUTF8String(current),
                       available ? fmt::to_string(*available >> 20) : "unknown", size >> 20);
}

bool NczCache::OpenIn(const std::filesystem::path& directory) {
#ifdef _WIN32
    PSECURITY_DESCRIPTOR descriptor{};
    if (!ConvertStringSecurityDescriptorToSecurityDescriptorW(L"D:P(A;;GA;;;OW)", SDDL_REVISION_1,
                                                              &descriptor, nullptr)) {
        return false;
    }
    SECURITY_ATTRIBUTES attributes{sizeof(SECURITY_ATTRIBUTES), descriptor, FALSE};
    HANDLE handle = INVALID_HANDLE_VALUE;
    try {
        std::random_device random;
        for (unsigned attempt = 0; attempt < 16; ++attempt) {
            std::wstring name = L"lichii-ncz";
            for (unsigned part = 0; part < 4; ++part) {
                name += L"-" + std::to_wstring(random());
            }
            handle = CreateFileW((directory / name).c_str(), GENERIC_READ | GENERIC_WRITE | DELETE,
                                 0, &attributes, CREATE_NEW,
                                 FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
            if (handle != INVALID_HANDLE_VALUE || GetLastError() != ERROR_FILE_EXISTS) {
                break;
            }
        }
    } catch (const std::exception&) {
        // No insecure fallback if a private temporary file cannot be created.
    }
    LocalFree(descriptor);
    if (handle == INVALID_HANDLE_VALUE) {
        return false;
    }
    const int fd = _open_osfhandle(reinterpret_cast<intptr_t>(handle), _O_BINARY | _O_RDWR);
    if (fd == -1) {
        CloseHandle(handle);
        return false;
    }
    file = _fdopen(fd, "w+b");
    if (!file) {
        _close(fd);
    }
#else
    const auto pattern = (directory / "lichii-ncz-XXXXXX").string();
    std::vector<char> name(pattern.begin(), pattern.end());
    name.push_back('\0');
    const int fd = mkstemp(name.data());
    if (fd == -1) {
        return false;
    }
    const bool private_file =
        fchmod(fd, S_IRUSR | S_IWUSR) == 0 && fcntl(fd, F_SETFD, FD_CLOEXEC) == 0;
    const bool unlinked = unlink(name.data()) == 0;
    if (!private_file || !unlinked) {
        close(fd);
        return false;
    }
    file = fdopen(fd, "w+b");
    if (!file) {
        close(fd);
    }
#endif
    if (file) {
        // Report failed disk writes immediately, not on a later buffered flush.
        if (std::setvbuf(file, nullptr, _IONBF, 0) != 0) {
            std::fclose(file);
            file = nullptr;
        }
    }
    return file != nullptr;
}

NczCache::~NczCache() {
    Close();
}

void NczCache::Close() {
    if (file) {
        std::fclose(file);
        file = nullptr;
    }
}

bool NczCache::IsOpen() const {
    return file != nullptr;
}

bool NczCache::Seek(u64 offset) {
    if (!file || offset > static_cast<u64>((std::numeric_limits<s64>::max)())) {
        return false;
    }
#ifdef _WIN32
    return _fseeki64(file, static_cast<s64>(offset), SEEK_SET) == 0;
#else
    static_assert(sizeof(off_t) >= sizeof(s64));
    return fseeko(file, static_cast<off_t>(offset), SEEK_SET) == 0;
#endif
}

bool NczCache::Write(std::span<const u8> bytes, u64 offset) {
    const auto max_offset = static_cast<u64>((std::numeric_limits<s64>::max)());
    if (offset > max_offset || bytes.size() > max_offset - offset || !Seek(offset)) {
        return false;
    }
    // A write that fails can leave part of its bytes, and the file takes their space.
    const auto count = std::fwrite(bytes.data(), 1, bytes.size(), file);
    if (count != 0) {
        written = std::max(written, offset + count);
    }
    return count == bytes.size();
}

std::size_t NczCache::Read(std::span<u8> bytes, u64 offset) {
    if (!Seek(offset)) {
        return 0;
    }
    return std::fread(bytes.data(), 1, bytes.size(), file);
}

} // namespace Core::Crypto
