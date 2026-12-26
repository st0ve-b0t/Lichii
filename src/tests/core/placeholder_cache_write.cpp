// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <limits>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include "common/fs/path_util.h"
#include "core/file_sys/registered_cache.h"
#include "core/file_sys/vfs/vfs_real.h"
#include "tests/common/temp_dir.h"

TEST_CASE("PlaceholderCache::Write stays inside the placeholder", "[core][vfs]") {
    const Tests::TempDir temp{"lichii-placeholder-write"};
    FileSys::RealVfsFilesystem real;
    const auto root = real.OpenDirectory(Common::FS::PathToUTF8String(temp.Path()),
                                         FileSys::OpenMode::ReadWrite);
    REQUIRE(root);
    const FileSys::PlaceholderCache cache{root};

    FileSys::NcaID id{};
    id.fill(0x5a);
    REQUIRE(cache.Create(id, 16));
    REQUIRE(cache.Size(id) == 16);

    const std::vector<u8> four{1, 2, 3, 4};
    CHECK(cache.Write(id, 0, four));
    CHECK(cache.Write(id, 12, four));
    CHECK(cache.Write(id, 16, {}));
    CHECK(cache.Size(id) == 16);

    CHECK_FALSE(cache.Write(id, 13, four));
    CHECK_FALSE(cache.Write(id, 17, {}));
    CHECK_FALSE(cache.Write(id, 1ULL << 40, four));
    CHECK_FALSE(cache.Write(id, std::numeric_limits<u64>::max() - 1, four));
    CHECK(cache.Size(id) == 16);

    FileSys::NcaID missing{};
    CHECK_FALSE(cache.Write(missing, 0, four));
}

TEST_CASE("PlaceholderCache::Prepare grows a placeholder left too small", "[core][vfs]") {
    const Tests::TempDir temp{"lichii-placeholder-prepare"};
    FileSys::RealVfsFilesystem real;
    const auto root = real.OpenDirectory(Common::FS::PathToUTF8String(temp.Path()),
                                         FileSys::OpenMode::ReadWrite);
    REQUIRE(root);
    const FileSys::PlaceholderCache cache{root};

    FileSys::NcaID id{};
    id.fill(0x5a);
    REQUIRE(cache.Create(id, 0));

    const std::vector<u8> four{1, 2, 3, 4};
    CHECK_FALSE(cache.Write(id, 12, four));
    CHECK(cache.Prepare(id, 16));
    CHECK(cache.Size(id) == 16);
    CHECK(cache.Write(id, 12, four));

    CHECK(cache.Prepare(id, 8));
    CHECK(cache.Size(id) == 16);

    FileSys::NcaID fresh{};
    fresh.fill(0x5b);
    CHECK(cache.Prepare(fresh, 32));
    CHECK(cache.Size(fresh) == 32);
}
