// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <string_view>
#include <tuple>

#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>

#include "tests/common/temp_dir.h"

#if defined(_WIN32) || (defined(__linux__) && defined(__GLIBC__))

namespace {

/// The record that the helper leaves when it fails this way, or nothing.
std::string RecordOf(const char* how) {
    const Tests::TempDir directory{"lichii-crash-record"};
    std::string command =
        fmt::format("\"{}\" \"{}\" {}", CRASH_HELPER, directory.Path().string(), how);
#ifdef _WIN32
    // cmd.exe removes the outer quotes.
    command = '"' + command + '"';
#endif
    REQUIRE(std::system(command.c_str()) != 0);
    std::string text;
    for (const auto& item : std::filesystem::directory_iterator{directory.Path()}) {
        if (item.path().extension() == ".txt") {
            std::ifstream file{item.path(), std::ios::binary};
            text.assign(std::istreambuf_iterator<char>{file}, {});
        }
    }
    return text;
}

bool Has(const std::string& record, const std::string& line) {
    return record.find("\n" + line) != std::string::npos;
}

} // Anonymous namespace

TEST_CASE("A crash leaves a whole record", "[common][crash_record]") {
#ifdef _WIN32
    constexpr const char* BadAccess = "code 0xc0000005\n";
    constexpr const char* Abort = "code abort()\n";
    constexpr const char* OwnFrame = "frame lichii.exe 0x";
#else
    constexpr const char* BadAccess = "code SIGSEGV\n";
    constexpr const char* Abort = "code SIGABRT\n";
    constexpr const char* OwnFrame = "frame lichii 0x";
#endif
    for (const auto& [how, kind, code] : {std::tuple{"segv", "kind crash\n", BadAccess},
                                          std::tuple{"abort", "kind crash\n", Abort},
                                          std::tuple{"throw", "kind crash\n", Abort},
                                          std::tuple{"recovered", "kind crash\n", Abort},
                                          std::tuple{"memory", "kind out_of_memory\n", Abort}}) {
        const std::string record = RecordOf(how);
        INFO(how << ":\n" << record);
        CHECK(record.starts_with("lichii-crash-record 1\ncontext a context\n"));
        CHECK(Has(record, kind));
        CHECK(Has(record, code));
        CHECK(Has(record, "thread GPU\n"));
        CHECK(Has(record, OwnFrame));
        CHECK(record.ends_with("\nend\n"));
        CHECK(record.find("Name in an exception") == std::string::npos);
        // Only a file's name, never its folder
        CHECK(record.find_first_of("/\\") == std::string::npos);
    }
}

TEST_CASE("A crash record has the memory numbers", "[common][crash_record]") {
    for (const auto& [how, refused] :
         {std::tuple{"abort", ""}, std::tuple{"recovered", ""},
          std::tuple{"memory", "memory refused_graphics 0x4000000\n"},
          std::tuple{"guest_memory", "memory refused_pc 0x30000\n"},
#ifdef __linux__
          std::tuple{"nothing_left", ""},
#endif
         }) {
        const std::string record = RecordOf(how);
        INFO(how << ":\n" << record);
        CHECK(Has(record, "memory pc_limit 0x"));
        CHECK(Has(record, "memory pc_left 0x"));
        CHECK(Has(record, "memory pc_lichii 0x"));
        CHECK(Has(record, refused));
        CHECK(Has(record, "memory refused_") == !std::string_view{refused}.empty());
        // No graphics device is open.
        CHECK_FALSE(Has(record, "memory graphics_"));
        CHECK(record.ends_with("\nend\n"));
    }
}

TEST_CASE("A lost graphics device leaves a record", "[common][crash_record]") {
    const std::string record = RecordOf("device");
    INFO(record);
    CHECK(Has(record, "kind device_lost\n"));
    CHECK(Has(record, "code \n"));
    CHECK(Has(record, "where crash_helper.cpp\n"));
    CHECK(Has(record, "frame lichii"));
    CHECK(record.ends_with("\nend\n"));
    CHECK(Has(RecordOf("queries"), "code queries_missing\n"));
}

#if defined(__linux__) && defined(__x86_64__)
TEST_CASE("A breakpoint still ends Lichii", "[common][crash_record]") {
    const std::string record = RecordOf("trap");
    INFO(record);
    CHECK(Has(record, "code SIGTRAP\n"));
    CHECK(record.ends_with("\nend\n"));
}
#endif

#ifndef _WIN32
TEST_CASE("Turning reports on leaves a game's fault handler in place", "[common][crash_record]") {
    const Tests::TempDir directory{"lichii-crash-record"};
    const std::string command =
        fmt::format("\"{}\" \"{}\" game", CRASH_HELPER, directory.Path().string());
    CHECK(std::system(command.c_str()) == 0);
    CHECK(std::filesystem::is_empty(directory.Path()));
}
#endif

TEST_CASE("Nothing is recorded while reports are off", "[common][crash_record]") {
    CHECK(RecordOf("off").empty());
}

#endif
