// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include "frontend_common/save_recovery.h"

namespace {

namespace fs = std::filesystem;
using namespace FrontendCommon::SaveRecovery;
using namespace std::chrono_literals;

struct Fixture {
    const fs::path base =
        fs::temp_directory_path() /
        ("lichii-save-recovery-" +
         std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const fs::path eden = base / "eden";
    const fs::path save = eden / "nand/user/save";
    const fs::path group = save / "0000000000000000";
    const fs::path source = group / "A123456789ABCDEF0123456789ABCDEF";
    const Target target{group / "B123456789ABCDEF0123456789ABCDEF",
                        save / "account/efcdab8967452301efcdab89674523b1"};

    Fixture() {
        fs::create_directories(source);
    }

    ~Fixture() {
        std::error_code error;
        fs::remove_all(base, error);
    }
};

void Write(const fs::path& path, std::string_view bytes) {
    fs::create_directories(path.parent_path());
    std::ofstream file(path, std::ios::binary);
    file << bytes;
    REQUIRE(file.good());
}

std::string Read(const fs::path& path) {
    std::ifstream file(path, std::ios::binary);
    REQUIRE(file.good());
    return {std::istreambuf_iterator<char>{file}, std::istreambuf_iterator<char>{}};
}

struct BlockRead {
    const fs::path path;
#ifdef _WIN32
    const HANDLE handle =
        CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                    OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
#endif

    explicit BlockRead(const fs::path& file) : path(file) {
#ifdef _WIN32
        REQUIRE(handle != INVALID_HANDLE_VALUE);
#else
        fs::permissions(path, fs::perms::none);
#endif
    }

    ~BlockRead() {
#ifdef _WIN32
        CloseHandle(handle);
#else
        std::error_code error;
        fs::permissions(path, fs::perms::owner_read | fs::perms::owner_write, error);
#endif
    }
};

} // namespace

TEST_CASE("Save recovery merges a title and backs up the complete verified source",
          "[save_recovery]") {
    if (!SupportsMoves()) {
        SKIP("This host does not support no-replace directory moves");
    }
    const Fixture f;
    const auto title = f.source / "0400ab1234567800";
    const auto bytes = std::string(140'000, 'a') + '\0' + "progress";
    Write(title / "data.bin", bytes);
    fs::create_directories(title / "empty/also-empty");
    const auto old =
        std::chrono::floor<std::chrono::seconds>(fs::file_time_type::clock::now()) - 24h;
    fs::last_write_time(title / "data.bin", old);
    fs::last_write_time(title / "empty", old - 1h);
    fs::last_write_time(title / "empty/also-empty", old - 2h);
    fs::last_write_time(title, old - 3h);
    fs::last_write_time(f.source, old - 4h);

    const auto plan = Inspect(f.source, f.target);
    REQUIRE(plan.titles.size() == 1);
    CHECK(plan.titles[0].path == title);
    CHECK(plan.titles[0].latest_write == old);
    CHECK(plan.latest_write == old);
    CHECK(plan.titles[0].conflicts.empty());
    const auto result = Execute(plan, f.eden, Action::Merge);
    CHECK(result.merged_titles == std::vector<std::string>{"0400AB1234567800"});
    CHECK_FALSE(result.original_differs);
    CHECK_FALSE(fs::exists(f.source));
    const auto merged = f.target.legacy / "0400AB1234567800";
    const auto backup = result.backup_directory / title.filename();
    CHECK(result.retained_original.parent_path() == f.source.parent_path());
    for (const auto& path : {merged, backup, result.retained_original / title.filename()}) {
        CHECK(Read(path / "data.bin") == bytes);
        CHECK(fs::is_empty(path / "empty/also-empty"));
        CHECK(fs::last_write_time(path / "data.bin") == old);
        CHECK(fs::last_write_time(path / "empty") == old - 1h);
        CHECK(fs::last_write_time(path / "empty/also-empty") == old - 2h);
        CHECK(fs::last_write_time(path) == old - 3h);
    }
    CHECK(fs::last_write_time(result.backup_directory) == old - 4h);
}

TEST_CASE("Save recovery keeps conflicts in both save layouts and merges only the free title",
          "[save_recovery]") {
    if (!SupportsMoves()) {
        SKIP("This host does not support no-replace directory moves");
    }
    const Fixture f;
    const auto overlap = f.source / "0100DEADBEEF0000/legacy.bin";
    const auto alternate =
        f.group / "b123456789abcdef0123456789abcdef" / "0100deadbeef0000/legacy.bin";
    const auto future = f.source / "0400FEDCBA987601/future.bin";
    const auto existing_future = f.target.future / "0400fedcba987600/0/future.bin";
    const auto free = f.source / "0400AB1234567800/free.bin";
    Write(overlap, "source old layout");
    Write(alternate, "target old layout");
    Write(future, "source new layout");
    Write(existing_future, "target new layout");
    Write(free, "source only");

    const auto plan = Inspect(f.source, f.target);
    REQUIRE(plan.titles.size() == 3);
    REQUIRE(plan.titles[0].conflicts.size() == 1);
    REQUIRE(plan.titles[2].conflicts.size() == 1);
    CHECK(plan.titles[0].conflicts[0].path == alternate.parent_path());
    CHECK(plan.titles[2].conflicts[0].path == existing_future.parent_path());
    CHECK(plan.titles[2].conflicts[0].latest_write ==
          std::max(fs::last_write_time(existing_future),
                   fs::last_write_time(existing_future.parent_path())));
    const auto result = Execute(plan, f.eden, Action::Merge);
    CHECK(result.merged_titles == std::vector<std::string>{"0400AB1234567800"});
    CHECK_FALSE(fs::exists(f.source));
    CHECK(Read(alternate) == "target old layout");
    CHECK(Read(existing_future) == "target new layout");
    CHECK(Read(f.target.legacy / free.lexically_relative(f.source)) == "source only");
    CHECK_FALSE(fs::exists(f.target.legacy / future.lexically_relative(f.source)));
    CHECK(Read(result.backup_directory / overlap.lexically_relative(f.source)) ==
          "source old layout");
    CHECK(Read(result.backup_directory / future.lexically_relative(f.source)) ==
          "source new layout");
}

TEST_CASE("Save recovery leaves the source intact if copying fails after a file",
          "[save_recovery]") {
    if (!SupportsMoves()) {
        SKIP("This host does not support no-replace directory moves");
    }
#ifndef _WIN32
    if (geteuid() == 0) {
        SKIP("Root can read files even when their mode forbids access");
    }
#endif
    const Fixture f;
    const auto first = f.source / "0400AB1234567800/a.bin";
    const auto blocked = f.source / "0400AB1234567800/z.bin";
    Write(first, "first file");
    Write(blocked, "unreadable second file");
    const auto plan = Inspect(f.source, f.target);
    {
        const BlockRead lock(blocked);
        try {
            static_cast<void>(Execute(plan, f.eden, Action::Merge));
            FAIL("The second copy must fail");
        } catch (const fs::filesystem_error& error) {
            CHECK(error.path1() == blocked);
            CHECK(error.path2().filename() == blocked.filename());
        }
    }
    CHECK(Read(first) == "first file");
    CHECK(Read(blocked) == "unreadable second file");
    CHECK_FALSE(fs::exists(f.target.legacy));
    CHECK(fs::is_empty(f.eden / "save-recovery"));
}

TEST_CASE("Full recovery backups preserve non-title entries in unique dated folders",
          "[save_recovery]") {
    if (!SupportsMoves()) {
        SKIP("This host does not support no-replace directory moves");
    }
    const Fixture f;
    Write(f.source / "notes.txt", "first backup");
    fs::create_directories(f.source / "other/empty");
    const auto plan = Inspect(f.source, f.target);
    CHECK_FALSE(plan.merge_blocker.empty());
    CHECK_THROWS(Execute(plan, f.eden, Action::Merge));
    const auto first = Execute(plan, f.eden, Action::Backup);
    CHECK_FALSE(fs::exists(f.source));
    CHECK(first.backup_directory.parent_path().parent_path() == f.eden / "save-recovery");
    CHECK(first.backup_directory.filename() == f.source.filename());
    REQUIRE(first.backup_directory.parent_path().filename().string().size() >= 17);
    CHECK(first.backup_directory.parent_path().filename().string().substr(8, 1) == "T");
    CHECK(first.backup_directory.parent_path().filename().string().substr(15, 2) == "Z-");
    CHECK(fs::is_empty(first.backup_directory / "other/empty"));

    Write(f.source / "notes.txt", "second backup");
    const auto second = Execute(Inspect(f.source), f.eden, Action::Backup);
    CHECK(second.backup_directory != first.backup_directory);
    CHECK(Read(first.backup_directory / "notes.txt") == "first backup");
    CHECK(Read(second.backup_directory / "notes.txt") == "second backup");
    CHECK(Read(first.retained_original / "notes.txt") == "first backup");
    CHECK(Read(second.retained_original / "notes.txt") == "second backup");
}

TEST_CASE("Save recovery rechecks newly occupied destinations against the preview",
          "[save_recovery]") {
    const Fixture f;
    const auto title = f.source / "0400AB1234567800";
    Write(title / "data.bin", "orphaned data");
    const auto plan = Inspect(f.source, f.target);
    fs::create_directories(f.target.legacy / title.filename());
    CHECK_THROWS_AS(Execute(plan, f.eden, Action::Merge), fs::filesystem_error);
    CHECK(fs::is_empty(f.target.legacy / title.filename()));
    CHECK(Read(title / "data.bin") == "orphaned data");
    CHECK_FALSE(fs::exists(f.eden / "save-recovery"));
}

TEST_CASE("Save recovery copies read-only saves and keeps them read-only", "[save_recovery]") {
    if (!SupportsMoves()) {
        SKIP("This host does not support no-replace directory moves");
    }
    const auto action = GENERATE(Action::Merge, Action::Backup);
    const Fixture f;
    const auto save = fs::path{"0400AB1234567800"} / "data.bin";
    Write(f.source / save, "read-only progress");
    constexpr auto write = fs::perms::owner_write | fs::perms::group_write | fs::perms::others_write;
    fs::permissions(f.source / save, write, fs::perm_options::remove);

    const auto result = Execute(Inspect(f.source, f.target), f.eden, action);
    std::vector<fs::path> copies{result.backup_directory, result.retained_original};
    if (action == Action::Merge) {
        copies.push_back(f.target.legacy);
    }
    for (const auto& copy : copies) {
        CHECK(Read(copy / save) == "read-only progress");
        CHECK((fs::status(copy / save).permissions() & write) == fs::perms::none);
        fs::permissions(copy / save, fs::perms::owner_write, fs::perm_options::add);
    }
}
