// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>
#include <catch2/catch_test_macros.hpp>

#include "common/common_types.h"
#include "common/fs/path_util.h"
#include "frontend_common/mod_manager.h"

namespace {

namespace fs = std::filesystem;

constexpr u64 ProgramId = 0x0100000000010000;

// A load folder of its own, and a folder for the mods a player would import.
class ModTestDirs {
public:
    ModTestDirs() : previous{Common::FS::GetEdenPath(Common::FS::EdenPath::LoadDir)} {
        fs::create_directories(load);
        Common::FS::SetEdenPath(Common::FS::EdenPath::LoadDir, load);
    }

    ~ModTestDirs() {
        std::error_code ec;
        fs::create_directories(previous, ec);
        Common::FS::SetEdenPath(Common::FS::EdenPath::LoadDir, previous);
        fs::remove_all(root, ec);
    }

    ModTestDirs(const ModTestDirs&) = delete;
    ModTestDirs& operator=(const ModTestDirs&) = delete;

    // Everything in the load folder, relative to it.
    std::vector<std::string> LoadedFiles() const {
        std::vector<std::string> files;
        for (const auto& entry : fs::recursive_directory_iterator(load)) {
            if (!entry.is_directory()) {
                files.push_back(entry.path().lexically_relative(load).generic_string());
            }
        }
        return files;
    }

    // The staging folders that installs did not remove.
    std::size_t Leftovers() const {
        std::size_t count = 0;
        for (const auto& entry : fs::directory_iterator(title)) {
            count += entry.path().filename().string().starts_with(".lichii-") ? 1 : 0;
        }
        return count;
    }

    static void Write(const fs::path& path, const std::string& text) {
        fs::create_directories(path.parent_path());
        std::ofstream file{path, std::ios::binary};
        file << text;
    }

    static std::string Read(const fs::path& path) {
        std::ifstream file{path, std::ios::binary};
        return std::string{std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
    }

    const fs::path root =
        fs::temp_directory_path() /
        ("mod-manager-test-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const fs::path load = root / "load";
    const fs::path title = load / "0100000000010000";
    const fs::path installed = title / "Cool Mod";
    const fs::path source = root / "downloads" / "Cool Mod";

private:
    const fs::path previous;
};

} // Anonymous namespace

TEST_CASE("A mod is copied into the game's mod folder", "[mod_manager]") {
    ModTestDirs dirs;
    ModTestDirs::Write(dirs.source / "romfs/a.txt", "new");

    REQUIRE(FrontendCommon::InstallMod(dirs.source, ProgramId) == FrontendCommon::Success);
    CHECK(ModTestDirs::Read(dirs.installed / "romfs/a.txt") == "new");
    CHECK(ModTestDirs::Read(dirs.source / "romfs/a.txt") == "new");
    CHECK(dirs.Leftovers() == 0);
}

TEST_CASE("A mod is installed under the name it is given", "[mod_manager]") {
    ModTestDirs dirs;
    ModTestDirs::Write(dirs.source / "romfs/a.txt", "new");

    REQUIRE(FrontendCommon::InstallMod(dirs.source, ProgramId, "Better Mod") ==
            FrontendCommon::Success);
    CHECK(ModTestDirs::Read(dirs.title / "Better Mod/romfs/a.txt") == "new");
    CHECK(ModTestDirs::Read(dirs.source / "romfs/a.txt") == "new");
    CHECK_FALSE(fs::exists(dirs.installed));

    CHECK(FrontendCommon::InstallMod(dirs.source, ProgramId, "../Mod") == FrontendCommon::Failed);
    CHECK_FALSE(fs::exists(dirs.load / "Mod"));
}

TEST_CASE("A mod's name names one folder in the folder it goes in", "[mod_manager]") {
    for (const char* const name : {"Cool Mod", ".hidden", "Mod v1.2"}) {
        CAPTURE(name);
        CHECK(FrontendCommon::IsModName(name));
    }
    for (const char* const name : {"", ".", "..", "a/b", "a\\b", "/"}) {
        CAPTURE(name);
        CHECK_FALSE(FrontendCommon::IsModName(name));
    }
    CHECK_FALSE(FrontendCommon::IsModName(std::string_view{"a\0b", 3}));
    for (const char* const name : {"D:", "...", "Mod.", "Mod "}) {
        CAPTURE(name);
#ifdef _WIN32
        CHECK_FALSE(FrontendCommon::IsModName(name));
#else
        CHECK(FrontendCommon::IsModName(name));
#endif
    }
}

TEST_CASE("An installed mod is replaced as a whole or not at all", "[mod_manager]") {
    ModTestDirs dirs;
    ModTestDirs::Write(dirs.installed / "romfs/a.txt", "old");
    ModTestDirs::Write(dirs.title / "Other Mod/romfs/c.txt", "other");
    const auto check_kept = [&dirs] {
        CHECK(ModTestDirs::Read(dirs.installed / "romfs/a.txt") == "old");
        CHECK(ModTestDirs::Read(dirs.title / "Other Mod/romfs/c.txt") == "other");
        CHECK(dirs.LoadedFiles().size() == 2);
        CHECK(dirs.Leftovers() == 0);
    };

    SECTION("The new mod takes its place") {
        ModTestDirs::Write(dirs.source / "romfs/b.txt", "new");
        REQUIRE(FrontendCommon::InstallMod(dirs.source, ProgramId) == FrontendCommon::Success);
        CHECK(ModTestDirs::Read(dirs.installed / "romfs/b.txt") == "new");
        CHECK_FALSE(fs::exists(dirs.installed / "romfs/a.txt"));
        CHECK(ModTestDirs::Read(dirs.title / "Other Mod/romfs/c.txt") == "other");
        CHECK(dirs.Leftovers() == 0);
    }

    SECTION("The game's folder is a link") {
        const fs::path elsewhere = dirs.root / "read-only" / "game";
        fs::create_directory(elsewhere.parent_path());
        fs::rename(dirs.title, elsewhere);
        std::error_code ec;
        fs::create_directory_symlink(elsewhere, dirs.title, ec);
        if (ec) {
            SKIP("Symlinks cannot be made here");
        }
        ModTestDirs::Write(dirs.source / "romfs/b.txt", "new");
        fs::permissions(elsewhere.parent_path(), fs::perms::owner_read | fs::perms::owner_exec);
        const auto result = FrontendCommon::InstallMod(dirs.source, ProgramId);
        fs::permissions(elsewhere.parent_path(), fs::perms::owner_all);
        REQUIRE(result == FrontendCommon::Success);
        CHECK(fs::is_symlink(dirs.title));
        CHECK(ModTestDirs::Read(elsewhere / "Cool Mod/romfs/b.txt") == "new");
        CHECK_FALSE(fs::exists(elsewhere / "Cool Mod/romfs/a.txt"));
        CHECK(dirs.Leftovers() == 0);
    }

    SECTION("The folder to import is gone") {
        CHECK(FrontendCommon::InstallMod(dirs.source, ProgramId) == FrontendCommon::Failed);
        check_kept();
    }

    SECTION("The copy fails halfway") {
        ModTestDirs::Write(dirs.source / "romfs/b.txt", "new");
        std::error_code ec;
        fs::create_symlink("missing", dirs.source / "romfs/broken.txt", ec);
        if (ec) {
            SKIP("Symlinks cannot be made here");
        }
        CHECK(FrontendCommon::InstallMod(dirs.source, ProgramId) == FrontendCommon::Failed);
        check_kept();
    }

    SECTION("The installed mod cannot be moved") {
        ModTestDirs::Write(dirs.source / "romfs/b.txt", "new");
#ifdef _WIN32
        std::ifstream in_use{dirs.installed / "romfs/a.txt"};
        REQUIRE(in_use.is_open());
        CHECK(FrontendCommon::InstallMod(dirs.source, ProgramId) == FrontendCommon::Failed);
        in_use.close();
#else
        fs::permissions(dirs.installed, fs::perms::owner_read | fs::perms::owner_exec);
        if (std::ofstream{dirs.installed / "probe"}.is_open()) {
            SKIP("This user can write to read-only folders");
        }
        CHECK(FrontendCommon::InstallMod(dirs.source, ProgramId) == FrontendCommon::Failed);
        fs::permissions(dirs.installed, fs::perms::owner_all);
#endif
        check_kept();
    }

    SECTION("The installed mod is imported from its own folder") {
        CHECK(FrontendCommon::InstallMod(dirs.installed, ProgramId) == FrontendCommon::Success);
        check_kept();
    }

    SECTION("The folder to import holds the game's mod folder") {
        for (const fs::path& path : {dirs.title, dirs.load, dirs.root}) {
            CHECK(FrontendCommon::InstallMod(path, ProgramId, "Mod") == FrontendCommon::Failed);
        }
        check_kept();
    }

    SECTION("The path does not name a folder") {
        for (const fs::path& path : {dirs.source / "", dirs.source / ".", dirs.source / ".."}) {
            ModTestDirs::Write(dirs.source / "romfs/b.txt", "new");
            CHECK(FrontendCommon::InstallMod(path, ProgramId) == FrontendCommon::Failed);
        }
        check_kept();
    }
}
