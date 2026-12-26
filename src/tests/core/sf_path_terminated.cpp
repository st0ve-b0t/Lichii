// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstring>
#include <memory>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "core/core.h"
#include "core/file_sys/errors.h"
#include "core/file_sys/fssrv/fssrv_sf_path.h"
#include "core/file_sys/vfs/vfs_vector.h"
#include "core/hle/service/filesystem/fsp/fs_i_filesystem.h"
#include "tests/core/system_test_context.h"

TEST_CASE("Sf::Path knows when the guest left it without a terminator", "[core][fs]") {
    FileSys::Sf::Path path{};
    CHECK(FileSys::Sf::Path::IsTerminated(path));

    std::memset(path.str, 'A', 0x300);
    CHECK(FileSys::Sf::Path::IsTerminated(path));
    CHECK(FileSys::Sf::Path::GetPathLength(path) == 0x300);

    path.str[0x300] = 'A';
    CHECK_FALSE(FileSys::Sf::Path::IsTerminated(path));

    // nn::fs copies the name into a buffer it does not clear.
    path.str[5] = '\0';
    CHECK(FileSys::Sf::Path::IsTerminated(path));
    CHECK(FileSys::Sf::Path::GetPathLength(path) == 5);
}

TEST_CASE("IFileSystem refuses a path without a terminator", "[core][fs]") {
    ScopedSystemTestContext environment;
    Core::System system;
    REQUIRE(system.Initialize());
    const auto root = std::make_shared<FileSys::VectorVfsDirectory>();
    root->AddFile(std::make_shared<FileSys::VectorVfsFile>(std::vector<u8>(4), "save"));
    Service::FileSystem::IFileSystem filesystem{system, root, {}};

    // The bytes after the path stand for whatever is in memory behind it.
    struct {
        FileSys::Sf::Path path;
        char after[4];
    } argument{};
    std::memset(argument.path.str, 'A', sizeof(argument.path.str));
    std::memcpy(argument.after, "BBB", 4);
    argument.path.str[0] = '/';

    u32 type{};
    CHECK(filesystem.GetEntryType(&type, argument.path) == FileSys::ResultTooLongPath);
    CHECK(filesystem.DeleteFile(argument.path) == FileSys::ResultTooLongPath);

    std::memcpy(argument.path.str, "/save", 6);
    CHECK(filesystem.GetEntryType(&type, argument.path) == ResultSuccess);
    CHECK(filesystem.RenameFile(argument.path, argument.path) != FileSys::ResultTooLongPath);
}
