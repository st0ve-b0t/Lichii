// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include "common/fs/path_util.h"
#include "core/crypto/ncz_cache.h"
#ifdef _WIN32
#include <windows.h>
#else
#include <csignal>
#include <sys/resource.h>
#endif

TEST_CASE("NCZ cache preserves random writes and backward reads", "[ncz-cache]") {
    Core::Crypto::NczCache cache;
    REQUIRE(cache.IsOpen());
    std::array<u8, 8> out{};
    REQUIRE(cache.Read(out, 0) == 0);
    const std::array<u8, 4> first{1, 2, 3, 4};
    const std::array<u8, 3> tail{8, 9, 10};
    REQUIRE(cache.Write(first, 0));
    REQUIRE(cache.Write(tail, 4));
    REQUIRE(cache.Read(out, 2) == 5);
    CHECK(out[0] == 3);
    CHECK(out[1] == 4);
    CHECK(out[2] == 8);
    CHECK(out[4] == 10);
    REQUIRE(cache.Read(out, 0) == 7);
    CHECK(out[0] == 1);
    CHECK(out[6] == 10);
}

TEST_CASE("NCZ cache instances never share their bytes", "[ncz-cache]") {
    Core::Crypto::NczCache first;
    Core::Crypto::NczCache second;
    REQUIRE(first.IsOpen());
    REQUIRE(second.IsOpen());
    const std::array<u8, 2> input{42, 43};
    REQUIRE(first.Write(input, 0));
    std::array<u8, 2> out{};
    CHECK(second.Read(out, 0) == 0);
    REQUIRE(first.Read(out, 0) == 2);
    CHECK(out == input);
}

TEST_CASE("NCZ cache rejects unrepresentable offsets", "[ncz-cache]") {
    Core::Crypto::NczCache cache;
    REQUIRE(cache.IsOpen());
    std::array<u8, 2> bytes{5, 6};
    CHECK_FALSE(cache.Write(bytes, std::numeric_limits<u64>::max()));
    CHECK(cache.Read(bytes, std::numeric_limits<u64>::max()) == 0);
    REQUIRE(cache.Write(bytes, 0));
    CHECK(cache.Read(bytes, 0) == 2);
}

namespace {
namespace fs = std::filesystem;
using Core::Crypto::NczCache;

constexpr u64 Size = u64{12} << 30;
constexpr u64 Enough = Size + NczCache::FreeSpaceMargin;

// Free space by folder name; a folder without an entry cannot be asked.
std::map<std::string, u64> free_space;
// The bytes this cache's open file takes from what the first folder has.
u64 held{};
// Whether this cache was ever open when the second folder was asked.
const NczCache* watched{};
bool asked_while_open{};

std::optional<u64> FreeSpaceOf(const fs::path& folder) {
    const bool open = watched != nullptr && watched->IsOpen();
    asked_while_open |= open && folder.filename() == "second";
    const auto it = free_space.find(folder.filename().string());
    if (it == free_space.end()) {
        return std::nullopt;
    }
    return it->second - (open && folder.filename() == "first" ? held : 0);
}

struct Folders {
    Folders() {
        static int count = 0;
        root = fs::temp_directory_path() /
               ("lichii-ncz-test-" + std::to_string(std::random_device{}()) + "-" +
                std::to_string(count++));
        fs::create_directories(root);
        NczCache::SetFreeSpaceProviderForTest(&FreeSpaceOf);
    }
    ~Folders() {
        NczCache::SetFreeSpaceProviderForTest(nullptr);
        free_space.clear();
        watched = nullptr;
        held = 0;
        asked_while_open = false;
        std::error_code ec;
        fs::remove_all(root, ec);
    }
    std::vector<fs::path> List() const {
        return {root / "first", root / "second"};
    }
    fs::path root;
};

bool Uses(const NczCache& cache, const fs::path& folder) {
    return cache.Folder() == folder;
}
} // namespace

TEST_CASE("NCZ cache takes the first folder with room", "[ncz-cache]") {
    const Folders folders;
    const auto list = folders.List();
    bool first = true;
    SECTION("room in both") {
        free_space = {{"first", Enough}, {"second", Enough * 2}};
    }
    SECTION("the first is one byte short of the margin") {
        free_space = {{"first", Enough - 1}, {"second", Enough}};
        first = false;
    }
    SECTION("no room, more in the first") {
        free_space = {{"first", 200}, {"second", 100}};
    }
    SECTION("no room, more in the second") {
        free_space = {{"first", 100}, {"second", 200}};
        first = false;
    }
    SECTION("free space that cannot be told counts as room") {
        free_space = {{"second", Enough}};
    }
    SECTION("the first cannot be made") {
        free_space = {{"first", Enough}, {"second", 0}};
        std::ofstream{list[0]} << "a file";
        first = false;
    }
    NczCache cache{Size, list};
    REQUIRE(cache.IsOpen());
    CHECK(Uses(cache, list[first ? 0 : 1]));
    const std::array<u8, 2> bytes{1, 2};
    CHECK(cache.Write(bytes, 0));
}

TEST_CASE("NCZ cache opens nowhere when no folder can be used", "[ncz-cache]") {
    const Folders folders;
    const auto list = folders.List();
    std::ofstream{list[0]} << "a file";
    NczCache cache{Size, {list[0]}};
    CHECK_FALSE(cache.IsOpen());
    CHECK_FALSE(cache.CloseAfterFault());
    CHECK_FALSE(cache.Open());
    CHECK_FALSE(cache.DescribeFolder().empty());
}

TEST_CASE("NCZ cache leaves a folder that failed for one with room", "[ncz-cache]") {
    const Folders folders;
    const auto list = folders.List();
    free_space = {{"first", Enough}, {"second", Enough}};
    NczCache cache{Size, list};
    REQUIRE(Uses(cache, list[0]));

    SECTION("another has room") {
        watched = &cache;
        CHECK(cache.CloseAfterFault());
        // The space of the failed file is back before the other folder, maybe on its disk, is asked.
        CHECK_FALSE(asked_while_open);
        watched = nullptr;
        CHECK_FALSE(cache.IsOpen());
        REQUIRE(cache.Open());
        CHECK(Uses(cache, list[1]));
        // Both failed: no reason to move, but the last one to fail comes after the other.
        CHECK_FALSE(cache.CloseAfterFault());
        REQUIRE(cache.Open());
        CHECK(Uses(cache, list[0]));
    }
    SECTION("another has room without the margin") {
        free_space = {{"first", Enough * 8}, {"second", Size}};
        CHECK(cache.CloseAfterFault());
        REQUIRE(cache.Open());
        CHECK(Uses(cache, list[1]));
    }
    SECTION("another has no room") {
        free_space["second"] = Size - 1;
        CHECK_FALSE(cache.CloseAfterFault());
        REQUIRE(cache.Open());
        CHECK(Uses(cache, list[0]));
    }
    SECTION("another was never made") {
        fs::remove(list[1]);
        CHECK_FALSE(cache.CloseAfterFault());
    }
    SECTION("no other") {
        NczCache only{Size, {list[0]}};
        CHECK_FALSE(only.CloseAfterFault());
        CHECK(only.Open());
    }
}

TEST_CASE("NCZ caches skip a folder that refused one of their size", "[ncz-cache]") {
    const Folders folders;
    const auto list = folders.List();
    free_space = {{"first", Enough}, {"second", Size}};
    {
        NczCache cache{Size, list};
        REQUIRE(Uses(cache, list[0]));
        SECTION("with free space left") {
            CHECK(cache.CloseAfterFault());
            CHECK(Uses(NczCache{Size, list}, list[1]));
            // A smaller one may still fit.
            CHECK(Uses(NczCache{Size - 1, list}, list[0]));
            // Both refused it: back to the order of the folders.
            REQUIRE(cache.Open());
            CHECK_FALSE(cache.CloseAfterFault());
            CHECK(Uses(NczCache{Size, list}, list[0]));
            // It is still better than one without room.
            free_space["second"] = Size - 1;
            CHECK(Uses(NczCache{Size, list}, list[0]));
        }
        SECTION("with room for the rest of the file") {
            constexpr u64 Start = u64{1} << 20;
            const std::array<u8, 2> bytes{1, 2};
            REQUIRE(cache.Write(bytes, Start - bytes.size()));
            watched = &cache;
            held = Enough - (Size - Start);
            SECTION("exactly") {
                CHECK(cache.CloseAfterFault());
                CHECK(Uses(NczCache{Size, list}, list[1]));
            }
            SECTION("but one byte") {
                ++held;
                CHECK(cache.CloseAfterFault());
                CHECK(Uses(NczCache{Size, list}, list[0]));
            }
        }
        SECTION("because something else filled it, and closing the file made room") {
            watched = &cache;
            held = Enough;
            CHECK(cache.CloseAfterFault());
            CHECK(Uses(NczCache{Size, list}, list[0]));
        }
        SECTION("and nobody can tell its free space") {
            free_space.erase("first");
            CHECK(cache.CloseAfterFault());
            CHECK(Uses(NczCache{Size, list}, list[0]));
        }
        SECTION("because it was full") {
            free_space["first"] = Size - 1;
            CHECK(cache.CloseAfterFault());
            free_space["first"] = Enough;
            CHECK(Uses(NczCache{Size, list}, list[0]));
        }
    }
}

#ifndef _WIN32
TEST_CASE("NCZ cache counts the bytes of a write that fails halfway", "[ncz-cache]") {
    constexpr u64 Small = 64 * 1024;
    const Folders folders;
    const auto list = folders.List();
    free_space = {{"first", Enough}, {"second", Enough}};
    NczCache cache{Small, list};
    REQUIRE(Uses(cache, list[0]));
    const std::vector<u8> part(16 * 1024);
    REQUIRE(cache.Write(part, 0));

    // Files can't grow past 24 KiB, so half of the next write goes in.
    rlimit previous{};
    REQUIRE(getrlimit(RLIMIT_FSIZE, &previous) == 0);
    rlimit limited = previous;
    limited.rlim_cur = 24 * 1024;
    const auto handler = std::signal(SIGXFSZ, SIG_IGN);
    const bool was_limited = setrlimit(RLIMIT_FSIZE, &limited) == 0;
    const bool wrote = cache.Write(part, part.size());
    setrlimit(RLIMIT_FSIZE, &previous);
    std::signal(SIGXFSZ, handler);
    REQUIRE(was_limited);
    CHECK_FALSE(wrote);

    // Exactly room for the rest of the file: the folder refused it.
    free_space["first"] = Small - 24 * 1024;
    CHECK(cache.CloseAfterFault());
    free_space["first"] = Enough;
    CHECK(Uses(NczCache{Small, list}, list[1]));
}
#endif

TEST_CASE("NCZ cache files leave nothing in their folder", "[ncz-cache]") {
    const Folders folders;
    const auto list = folders.List();
    {
        NczCache cache{Size, list};
        NczCache other{Size, list};
        REQUIRE(cache.IsOpen());
        REQUIRE(other.IsOpen());
        REQUIRE(cache.Open());
    }
    CHECK(fs::is_empty(list[0]));
}

TEST_CASE("NCZ cache prefers the cache directory to the temporary folder", "[ncz-cache]") {
    const auto cache = Common::FS::GetEdenPath(Common::FS::EdenPath::CacheDir) / "ncz";
#if defined(__ANDROID__)
    // The temporary folder isn't writable by apps.
    CHECK(NczCache::DefaultFolders() == std::vector{cache});
#elif defined(_WIN32) || defined(__APPLE__)
    CHECK(NczCache::DefaultFolders() == std::vector{cache, fs::temp_directory_path()});
#else
    const char* const value = std::getenv("TMPDIR");
    const std::optional<std::string> previous =
        value != nullptr ? std::optional<std::string>{value} : std::nullopt;
    const Folders folders;
    unsetenv("TMPDIR");
    CHECK(NczCache::DefaultFolders() == std::vector{cache, fs::temp_directory_path()});
    setenv("TMPDIR", folders.root.c_str(), 1);
    CHECK(NczCache::DefaultFolders() == std::vector{folders.root, cache});
    // Set, but not to a folder.
    setenv("TMPDIR", (folders.root / "missing").c_str(), 1);
    CHECK(NczCache::DefaultFolders() == std::vector{cache});
    if (previous) {
        setenv("TMPDIR", previous->c_str(), 1);
    } else {
        unsetenv("TMPDIR");
    }
#endif
}

#ifdef _WIN32
TEST_CASE("NCZ cache releases native handles on scope exit", "[ncz-cache]") {
    {
        Core::Crypto::NczCache warmup;
        REQUIRE(warmup.IsOpen());
    }
    DWORD before{};
    REQUIRE(GetProcessHandleCount(GetCurrentProcess(), &before));
    {
        Core::Crypto::NczCache first;
        Core::Crypto::NczCache second;
        REQUIRE(first.IsOpen());
        REQUIRE(second.IsOpen());
        DWORD during{};
        REQUIRE(GetProcessHandleCount(GetCurrentProcess(), &during));
        CHECK(during == before + 2);
    }
    DWORD after{};
    REQUIRE(GetProcessHandleCount(GetCurrentProcess(), &after));
    CHECK(after == before);
}
#endif
