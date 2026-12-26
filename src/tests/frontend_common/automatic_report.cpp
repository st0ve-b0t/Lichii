// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cctype>
#include <regex>
#include <string>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "common/memory_numbers.h"
#include "common/settings.h"
#include "frontend_common/automatic_report.h"

namespace {

using nlohmann::json;

constexpr const char* Secret = "zortosecret";

BugReports::SessionFacts Facts() {
    return {.in_game = true,
            .program_id = 0x0400C3F00006E000,
            .game_version = "1.4.0",
            .game_title = "Mario Kart World",
            .gpu = "NVIDIA GeForce RTX 3060",
            .gpu_driver = "NVIDIA 621.47.0.0",
            .gpu_api = "1.4.312",
            .system = "ubuntu",
            .system_version = "24.04",
            .kernel_version = "10.0.26200"};
}

std::string Record(const BugReports::SessionFacts& facts, const std::string& rest) {
    return "lichii-crash-record 1\ncontext " + BugReports::SessionContext(facts) + "\n" + rest;
}

/// Every key and text in a report.
void Collect(const json& value, std::vector<std::string>& texts) {
    if (value.is_string()) {
        texts.push_back(value);
    }
    if (value.is_object()) {
        for (const auto& [key, item] : value.items()) {
            texts.push_back(key);
            Collect(item, texts);
        }
    } else if (value.is_array()) {
        for (const json& item : value) {
            Collect(item, texts);
        }
    }
}

} // Anonymous namespace

TEST_CASE("A crash record becomes a report", "[frontend_common][automatic_report]") {
    const auto report = BugReports::ReadCrashRecord(
        Record(Facts(), "kind crash\ncode 0xc0000005\nwhere \nthread GPU\npresented\n"
                        "frame lichii.exe 0x1c4e7a2\nframe nvoglv64.dll 0x10\nframe guest 0x0\n"
                        "end\n"));
    REQUIRE(report);
    CHECK(report->title == "Mario Kart World");
    const json& body = report->body;
    CHECK(body["schema"] == 1);
    CHECK(body["kind"] == "crash");
    CHECK(body["state"] == "running");
    CHECK(body["game"] == json{{"program_id", "0400C3F00006E000"}, {"version", "1.4.0"}});
    CHECK(body["hardware"]["gpu"] == "NVIDIA GeForce RTX 3060");
    CHECK(body["hardware"]["gpu_driver"] == "621.47.0.0");
    CHECK(body["failure"]["code"] == "0xc0000005");
    CHECK(body["failure"]["thread"] == "GPU");
    CHECK(body["failure"]["frames"] ==
          json::array({{{"module", "lichii.exe"}, {"offset", "0x1c4e7a2"}},
                       {{"module", "nvoglv64.dll"}, {"offset", "0x10"}},
                       {{"module", "guest"}, {"offset", "0x0"}}}));
    CHECK(body.dump().find("Mario") == std::string::npos);
    CHECK(std::regex_match(body["day"].get<std::string>(), std::regex{R"(\d{4}-\d\d-\d\d)"}));
}

TEST_CASE("A report tells a lost device from query results that never came",
          "[frontend_common][automatic_report]") {
    for (const char* const code : {"", "queries_missing"}) {
        const auto report = BugReports::ReadCrashRecord(
            Record(Facts(), fmt::format("kind device_lost\ncode {}\nwhere vk_query_cache.cpp\n"
                                        "thread \nframe lichii 0x10\nend\n",
                                        code)));
        REQUIRE(report);
        CHECK(report->body["failure"]["code"] == code);
    }
}

TEST_CASE("A crash report has the memory numbers of its record",
          "[frontend_common][automatic_report]") {
    const auto memory = [](const std::string& lines) {
        const auto report = BugReports::ReadCrashRecord(
            Record(Facts(), "kind out_of_memory\ncode SIGABRT\n" + lines + "frame lichii 0x10\nend\n"));
        REQUIRE(report);
        return report->body.value("memory", json{});
    };
    // 31.4 GiB, 430.5 MiB, 12 GiB, 7.5 GiB, 7.9 GiB, 64 MiB
    CHECK(memory("memory pc_limit 0x7d999999a\nmemory pc_left 0x1ae80000\n"
                 "memory pc_lichii 0x300000000\nmemory graphics_used 0x1e0000000\n"
                 "memory graphics_available 0x1f999999a\nmemory refused_graphics 0x4000000\n") ==
          json{{"pc_limit_mib", 31 * 1024},
               {"pc_left_mib", 431},
               {"pc_lichii_mib", 12 * 1024},
               {"graphics_used_mib", 7680},
               {"graphics_available_mib", 8064},
               {"refused_graphics_kib", 65536}});
    CHECK(memory("memory refused_pc 0x10000\n") == json{{"refused_pc_kib", 64}});
    CHECK(memory("memory pc_left 0x0\n") == json{{"pc_left_mib", 0}});
    CHECK(memory("") == json{});
    // The server would refuse these.
    CHECK(memory("memory\nmemory pc_left\nmemory pc_left 12\nmemory pc_left 0x\n"
                 "memory pc_left 0x1g\nmemory pc_left -0x1\nmemory pc_left 0x1 \n"
                 "memory other 0x100000\nmemory pc_left 0xffffffffffffffff\n"
                 "memory pc_left 0x1ffffffffffffffff\nmemory pc_limit 0x100000000001\n") == json{});
    CHECK(memory("memory pc_limit 0x100000000000\n") == json{{"pc_limit_mib", 16 << 20}});
}

TEST_CASE("The report of a failed start says what memory or the graphics driver refused",
          "[frontend_common][automatic_report]") {
    const Common::MemoryNumbers::Numbers numbers{.pc_left = u64{100} << 20,
                                                 .refused_pc = u64{256} << 20};
    const json memory{{"pc_left_mib", 100}, {"refused_pc_kib", 256 << 10}};
    const auto failure = [&](std::string_view reason, const BugReports::LaunchNumbers& known) {
        json body = BugReports::LaunchFailure(Facts(), reason, known).body;
        return std::pair{body.value("memory", json{}), body.value("graphics_start", json{})};
    };

    CHECK(failure("memory", {.memory = numbers}) == std::pair{memory, json{}});
    CHECK(failure("video_core", {.vulkan_error = "VK_ERROR_INITIALIZATION_FAILED",
                                 .graphics_cards = 0}) ==
          std::pair{json{}, json{{"error", "VK_ERROR_INITIALIZATION_FAILED"}, {"cards", 0}}});
    CHECK(failure("video_core", {.memory = numbers,
                                 .vulkan_error = "VK_ERROR_OUT_OF_DEVICE_MEMORY",
                                 .graphics_cards = 2}) ==
          std::pair{memory, json{{"error", "VK_ERROR_OUT_OF_DEVICE_MEMORY"}, {"cards", 2}}});
    // Memory that was refused earlier in the same start didn't end it.
    CHECK(failure("video_core", {.memory = numbers, .vulkan_error = "VK_ERROR_DEVICE_LOST"}) ==
          std::pair{json{}, json{{"error", "VK_ERROR_DEVICE_LOST"}}});
    CHECK(failure("video_core", {.vulkan_error = "Unhandled VkResult", .graphics_cards = 65}) ==
          std::pair{json{}, json{}});
    CHECK(failure("video_core", {}) == std::pair{json{}, json{}});
    // Left from an earlier start
    CHECK(failure("system_files", {.memory = numbers,
                                   .vulkan_error = "VK_ERROR_DEVICE_LOST",
                                   .graphics_cards = 1}) == std::pair{json{}, json{}});
}

TEST_CASE("A record that is cut short or broken is safe to read",
          "[frontend_common][automatic_report]") {
    const std::string whole =
        Record(Facts(), "kind crash\ncode SIGSEGV\nwhere \nthread main\nframe lichii 0x10\nend\n");
    REQUIRE(BugReports::ReadCrashRecord(whole));
    for (size_t size = 0; size < whole.size(); ++size) {
        const auto report = BugReports::ReadCrashRecord(std::string_view{whole}.substr(0, size));
        if (report) {
            CHECK_FALSE(report->body["failure"]["frames"].empty());
        }
    }
    for (const char* const context : {"", "null", "[]", "{\"report\":3}", "{\"report\":null}",
                                      "{\"title\":7,\"report\":{}}", "{"}) {
        INFO(context);
        CHECK_NOTHROW(BugReports::ReadCrashRecord(
            fmt::format("lichii-crash-record 1\ncontext {}\nkind crash\ncode SIGSEGV\n", context)));
    }
}

TEST_CASE("A report holds no text of the player, a folder or another program",
          "[frontend_common][automatic_report][privacy]") {
    // Every setting that holds text gets the secret, whether a report lists it or not.
    std::vector<std::pair<Settings::BasicSetting*, std::string>> before;
    for (const auto& [name, setting] : Settings::values.linkage.by_key) {
        if (setting->TypeId() == "string") {
            before.emplace_back(setting, setting->ToString());
            setting->LoadString(Secret);
        }
    }
    auto facts = Facts();
    const std::string path = fmt::format("C:\\Users\\{0}\\{0}.nsp", Secret);
    facts.game_version = fmt::format("1.0 {}", Secret);
    facts.game_title = path;
    facts.gpu = fmt::format("{} GPU", Secret);
    facts.gpu_driver = fmt::format("NVIDIA {}", Secret);
    facts.gpu_api = path;
    facts.system = Secret;
    facts.system_version = path;
    facts.kernel_version = fmt::format("6.1.0-{}", Secret);
    const auto crash = BugReports::ReadCrashRecord(Record(
        facts, fmt::format("kind crash\ncode {0}\nwhere {0}\nthread {0}\nframe {0} 0x10\nend\n"
                           "code SIGSEGV\nframe {0}.dll 0x10\nframe lib{0}.so 0x10\n"
                           "frame lichii {0}\nwhere {0}.cpp.txt\nunknown {0}\n"
                           "memory {0} 0x100000\nmemory pc_left {0}\nmemory pc_limit 0x{0}\n"
                           "memory pc_lichii 0x100000 {0}\nmemory refused_pc 0x100000\n",
                           Secret)));
    REQUIRE(crash);
    const auto launch = BugReports::LaunchFailure(
        facts, "video_core", {.vulkan_error = "VK_ERROR_DEVICE_LOST", .graphics_cards = 1});
    const auto unnamed =
        BugReports::LaunchFailure(facts, "video_core", {.vulkan_error = path, .graphics_cards = 1});
    CHECK(crash->body["memory"] == json{{"refused_pc_kib", 1024}});
    CHECK(unnamed.body["graphics_start"] == json{{"cards", 1}});
    for (const auto& [setting, value] : before) {
        setting->LoadString(value);
    }
    const auto listed = BugReports::ReportedSettings();
    for (const auto& [body, numbers] : {std::pair{crash->body, "memory"},
                                        std::pair{launch.body, "graphics_start"},
                                        std::pair{unnamed.body, "graphics_start"}}) {
        INFO(body.dump(2));
        std::vector<std::string> texts;
        Collect(body, texts);
        for (std::string text : texts) {
            std::ranges::transform(text, text.begin(),
                                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            CHECK(text.find(Secret) == std::string::npos);
            CHECK(text.find('\\') == std::string::npos);
        }
        for (const auto& [name, value] : body["settings"].items()) {
            CHECK((value.is_boolean() || value.is_number_integer()));
            CHECK(std::ranges::find(listed, name) != listed.end());
        }
        // A new field has to be added to docs/nx2/bug-report-privacy.md and the server too.
        std::vector<std::string> keys;
        for (const auto& [key, value] : body.items()) {
            keys.push_back(key);
        }
        std::vector<std::string> expected{"build",    "day",  "failure",  "game",   "hardware",
                                          "kind",     "platform", "schema", "settings", "state",
                                          numbers};
        std::ranges::sort(expected);
        CHECK(keys == expected);
    }
}

TEST_CASE("Every reported setting exists and is a switch or a number",
          "[frontend_common][automatic_report][privacy]") {
    for (const std::string_view name : BugReports::ReportedSettings()) {
        INFO(name);
        const auto found = Settings::values.linkage.by_key.find(std::string{name});
        CHECK(found != Settings::values.linkage.by_key.end());
        CHECK((found == Settings::values.linkage.by_key.end() ||
               found->second->TypeId() != "string"));
    }
}

TEST_CASE("The same failure is told from another", "[frontend_common][automatic_report]") {
    const auto a = BugReports::LaunchFailure(Facts(), "video_core");
    auto other = Facts();
    other.program_id = 0x0400DDB020648000;
    CHECK(BugReports::SameFailure(a.body, BugReports::LaunchFailure(Facts(), "video_core").body));
    CHECK_FALSE(BugReports::SameFailure(a.body, BugReports::LaunchFailure(Facts(), "memory").body));
    CHECK_FALSE(BugReports::SameFailure(a.body, BugReports::LaunchFailure(other, "video_core").body));
}
