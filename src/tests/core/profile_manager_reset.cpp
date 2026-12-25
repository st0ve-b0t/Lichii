// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <system_error>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/fs/path_util.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/hle/service/acc/profile_manager.h"
#include "tests/common/restore_eden_path.h"

namespace {

using Common::FS::EdenPath;
using Service::Account::ProfileManager;

// ResetUserSaveFile read the users back closed; the eden-cli resets once the config names the
// NAND, so a game booted from it found no open user. A reset now opens the current user, and
// makes the default one on an empty NAND, as the constructor does.
struct NandFixture {
    NandFixture() {
        std::random_device random;
        do {
            nand = std::filesystem::temp_directory_path() /
                   ("lichii-profile-reset-" + std::to_string(random()));
        } while (!std::filesystem::create_directory(nand));
        Common::FS::SetEdenPath(EdenPath::NANDDir, nand);
        Common::FS::SetEdenPath(EdenPath::SaveDir, nand);
    }
    ~NandFixture() {
        Tests::RestoreEdenPath(EdenPath::NANDDir, previous_nand);
        Tests::RestoreEdenPath(EdenPath::SaveDir, previous_saves);
        Settings::values.current_user = previous_user;
        std::error_code error;
        std::filesystem::remove_all(nand, error);
    }

    const std::filesystem::path previous_nand = Common::FS::GetEdenPath(EdenPath::NANDDir);
    const std::filesystem::path previous_saves = Common::FS::GetEdenPath(EdenPath::SaveDir);
    const s32 previous_user = Settings::values.current_user.GetValue();
    std::filesystem::path nand;
};

TEST_CASE("A profile reset on an empty NAND makes and opens the default user", "[core][acc]") {
    NandFixture fixture;
    Settings::values.current_user = 0;
    ProfileManager manager;
    // The configured NAND holds no profiles yet.
    std::error_code error;
    std::filesystem::remove_all(fixture.nand / "system", error);

    manager.ResetUserSaveFile();
    CHECK(manager.GetUserCount() == 1);
    CHECK(manager.GetOpenUserCount() == 1);
}

TEST_CASE("A profile reset opens the current user", "[core][acc]") {
    NandFixture fixture;
    Settings::values.current_user = 0;
    ProfileManager manager;
    REQUIRE(manager.CreateNewUser(Common::UUID::MakeRandom(), "Second").IsSuccess());
    manager.WriteUserSaveFile();
    REQUIRE(manager.GetUserCount() == 2);

    Settings::values.current_user = 1;
    manager.ResetUserSaveFile();
    REQUIRE(manager.GetOpenUserCount() == 1);
    const auto second = manager.GetUser(1);
    REQUIRE(second.has_value());
    CHECK(manager.GetOpenUsers()[0] == *second);
}

TEST_CASE("A profile reset says whether it read profiles.dat", "[core][acc]") {
    NandFixture fixture;
    Settings::values.current_user = 0;
    ProfileManager manager;
    std::error_code error;
    std::filesystem::remove_all(fixture.nand / "system", error);
    manager.ResetUserSaveFile();
    CHECK_FALSE(manager.UserSaveFileRead());

    manager.WriteUserSaveFile();
    manager.ResetUserSaveFile();
    CHECK(manager.UserSaveFileRead());
}

// FindOrphanedProfiles took every folder under save/0000000000000000 for a user ID, so a title
// folder copied in by hand showed the orphaned-profile dialog at every start. Detection now
// reports only 32-hex user IDs with save data and leaves all folders alone.
TEST_CASE("Only user ID folders count as orphaned profiles", "[core][acc]") {
    NandFixture fixture;
    Settings::values.current_user = 0;
    ProfileManager manager;
    const auto saves = fixture.nand / "user/save/0000000000000000";
    const auto title = saves / "0400486024DEC000";
    const auto other = saves / "foo";
    const auto orphan = std::string{"11111111111111111111111111111111"};
    const auto empty_orphan = std::string{"2222222222222222222222222222222a"};
    for (const auto& dir : {title / "sub", other / "sub", saves / orphan / "0100000000010000",
                            saves / empty_orphan / "0100000000010000"}) {
        REQUIRE(std::filesystem::create_directories(dir));
    }
    std::ofstream{saves / orphan / "0100000000010000/save.bin"} << "save";
    std::ofstream{saves / orphan / "0100000000010000/.yuzu_save_size"} << "metadata";
    std::ofstream{saves / empty_orphan / "0100000000010000/.yuzu_save_size"} << "metadata";
    std::ofstream{title / "save.bin"} << "save";

    const auto orphaned = manager.FindOrphanedProfiles();
    CHECK(orphaned == std::vector{orphan});
    CHECK(std::filesystem::exists(title / "save.bin"));
    CHECK(std::filesystem::exists(other / "sub"));
    CHECK(std::filesystem::exists(saves / orphan / "0100000000010000/save.bin"));
    CHECK(std::filesystem::exists(saves / empty_orphan / "0100000000010000/.yuzu_save_size"));

    // Empty title and other folders are not removed either.
    std::filesystem::remove(title / "save.bin");
    CHECK(manager.FindOrphanedProfiles() == std::vector{orphan});
    CHECK(std::filesystem::exists(title / "sub"));
    CHECK(std::filesystem::exists(other / "sub"));
}

std::filesystem::path ProfilesDat(const NandFixture& fixture) {
    return fixture.nand / "system/save/8000000000000010/su/avators/profiles.dat";
}

TEST_CASE("An unreadable profiles.dat is kept beside the new one", "[core][acc]") {
    NandFixture fixture;
    Settings::values.current_user = 0;
    ProfileManager manager;
    const auto path = ProfilesDat(fixture);
    std::filesystem::create_directories(path.parent_path());
    std::ofstream{path, std::ios::binary | std::ios::trunc} << "short";

    manager.ResetUserSaveFile();
    CHECK_FALSE(manager.UserSaveFileRead());
    REQUIRE(manager.GetUserCount() == 1);
    const auto unreadable = std::filesystem::path{path.string() + ".unreadable"};
    REQUIRE(std::filesystem::exists(unreadable));
    CHECK(std::filesystem::file_size(unreadable) == 5);

    manager.ResetUserSaveFile();
    CHECK(manager.UserSaveFileRead());
}

TEST_CASE("Every damaged profiles.dat is kept", "[core][acc]") {
    NandFixture fixture;
    Settings::values.current_user = 0;
    ProfileManager manager;
    const auto path = ProfilesDat(fixture);
    const auto read = [](const std::filesystem::path& file) {
        std::ifstream input{file, std::ios::binary};
        return std::string{std::istreambuf_iterator<char>{input}, {}};
    };
    for (const char* content : {"first", "second"}) {
        std::ofstream{path, std::ios::binary | std::ios::trunc} << content;
        manager.ResetUserSaveFile();
    }
    CHECK(read(path.string() + ".unreadable") == "first");
    CHECK(read(path.string() + ".unreadable-1") == "second");
    manager.ResetUserSaveFile();
    CHECK(manager.UserSaveFileRead());
}

#ifdef __linux__
// /proc/self/mem opens, but reading its start fails with EIO, as a file on a failing disk does.
TEST_CASE("A profiles.dat that fails while it is read is left alone", "[core][acc]") {
    NandFixture fixture;
    Settings::values.current_user = 0;
    ProfileManager manager;
    const auto path = ProfilesDat(fixture);
    std::filesystem::remove(path);
    std::filesystem::create_symlink("/proc/self/mem", path);

    manager.ResetUserSaveFile();
    CHECK(manager.UserSaveFileLocked());
    CHECK(manager.GetOpenUserCount() == 1);
    REQUIRE(manager.CreateNewUser(Common::UUID::MakeRandom(), "Second").IsSuccess());
    manager.WriteUserSaveFile();
    CHECK(std::filesystem::is_symlink(path));
    CHECK_FALSE(std::filesystem::exists(path.string() + ".unreadable"));

    // Readable again: the next reset finds the users that were there.
    std::filesystem::remove(path);
    ProfileManager other;
    const auto user = other.GetUser(0);
    manager.ResetUserSaveFile();
    CHECK_FALSE(manager.UserSaveFileLocked());
    CHECK(manager.GetUser(0) == user);
}
#endif

// A profiles.dat that is there but won't open still names the users whose saves are on disk.
TEST_CASE("A profiles.dat that won't open is left alone", "[core][acc]") {
    NandFixture fixture;
    Settings::values.current_user = 0;
    ProfileManager manager;
    const auto path = ProfilesDat(fixture);
    std::error_code error;
    std::filesystem::remove(path, error);
    // A folder in its place: something is there, but not a file that can be read.
    REQUIRE(std::filesystem::create_directories(path / "held"));
    const auto saves = fixture.nand / "user/save/0000000000000000/11111111111111111111111111111111";
    REQUIRE(std::filesystem::create_directories(saves / "01007EF00011E000"));
    std::ofstream{saves / "01007EF00011E000/game_data.sav"} << "save";

    manager.ResetUserSaveFile();
    CHECK(manager.GetOpenUserCount() == 1);
    REQUIRE(manager.CreateNewUser(Common::UUID::MakeRandom(), "Second").IsSuccess());
    manager.WriteUserSaveFile();
    CHECK(std::filesystem::exists(path / "held"));
    CHECK_FALSE(std::filesystem::exists(path.string() + ".tmp"));
    CHECK(manager.FindOrphanedProfiles().empty());
    CHECK(std::filesystem::exists(saves / "01007EF00011E000/game_data.sav"));
}

TEST_CASE("Recovery registers a user for saves outside the configured NAND", "[core][acc]") {
    NandFixture fixture;
    Settings::values.current_user = 0;
    ProfileManager manager;
    const auto current = manager.GetUser(0);
    const Common::UUID orphan{"1a02030405060708090a0b0c0d0e0f10"};
    const std::string folder{"100F0E0D0C0B0A09080706050403021A"};
    const auto saves = fixture.nand / "custom-saves";
    const auto title = saves / "user/save/0000000000000000" / folder / "01007EF00011E000";
    REQUIRE(std::filesystem::create_directories(title));
    std::ofstream{title / "save.bin"} << "original game progress";
    const auto wrong_location = fixture.nand / "user/save/0000000000000000" /
                                "11111111111111111111111111111111" / "01007EF00011E000";
    REQUIRE(std::filesystem::create_directories(wrong_location));
    std::ofstream{wrong_location / "save.bin"} << "not in the game's save directory";
    Common::FS::SetEdenPath(EdenPath::SaveDir, saves);

    REQUIRE(manager.FindOrphanedProfiles() == std::vector{folder});
    REQUIRE(manager.RestoreUser(orphan, "Recovered saves"));
    CHECK(manager.GetUser(0) == current);
    CHECK(manager.GetUser(1) == orphan);
    CHECK(manager.FindOrphanedProfiles().empty());

    ProfileManager restarted;
    CHECK(restarted.GetUser(0) == current);
    CHECK(restarted.GetUser(1) == orphan);
    CHECK(restarted.FindOrphanedProfiles().empty());
    std::string saved;
    std::getline(std::ifstream{title / "save.bin"}, saved);
    CHECK(saved == "original game progress");
}

TEST_CASE("Recovery will not replace a changed user table", "[core][acc]") {
    NandFixture fixture;
    Settings::values.current_user = 0;
    ProfileManager manager;
    ProfileManager other;
    const auto other_user = Common::UUID::MakeRandom();
    REQUIRE(other.CreateNewUser(other_user, "Other user").IsSuccess());
    other.WriteUserSaveFile();

    const auto orphan = Common::UUID::MakeRandom();
    CHECK_FALSE(manager.RestoreUser(orphan, "Recovered saves"));
    CHECK(manager.GetUserCount() == 1);
    ProfileManager restarted;
    CHECK(restarted.GetUser(1) == other_user);
    CHECK_FALSE(restarted.UserExists(orphan));
}

} // namespace
