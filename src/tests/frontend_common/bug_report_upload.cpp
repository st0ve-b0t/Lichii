// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <atomic>
#include <condition_variable>
#include <fstream>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "common/httplib.h"
#include "frontend_common/bug_report_upload.h"
#include "tests/common/temp_dir.h"

namespace {

using namespace std::chrono_literals;
using nlohmann::json;
using State = BugReports::Update::State;
using Problem = BugReports::Update::Problem;

constexpr u64 PartBytes = 1000;

/// The upload API in memory. `fail` can answer a request first.
class FakeServer {
public:
    struct Report {
        std::string id;
        u64 bytes{};
        std::map<u64, std::string> parts;
        bool received{};
        json outcome;
    };

    FakeServer() {
        const auto route = [this](auto handler) {
            return [this, handler](const httplib::Request& request, httplib::Response& response) {
                std::scoped_lock lock{mutex};
                calls.push_back(request.method + " " + request.path);
                if (fail && fail(request, response)) {
                    return;
                }
                handler(request, response);
            };
        };
        server.Post("/v1/reports", route([this](const auto& request, auto& response) {
                        const json summary = json::parse(request.body);
                        last_summary = summary;
                        const std::string key = request.get_header_value("Authorization");
                        auto& report = reports[key];
                        if (report.id.empty()) {
                            report.id = fmt::format("LR-7K3M-{:04}", ++created);
                            report.bytes = summary["file"]["bytes"];
                        }
                        Show(report, response);
                    }));
        server.Post("/v1/auto-reports", route([this](const auto& request, auto& response) {
                        last_summary = json::parse(request.body);
                        auto& report = reports[request.get_header_value("Authorization")];
                        if (report.id.empty()) {
                            report.id = fmt::format("LR-7K3M-{:04}", ++created);
                            report.received = true;
                        }
                        Show(report, response);
                    }));
        server.Get(R"(/v1/reports/([^/]+))", route([this](const auto& request, auto& response) {
                       if (Report* const report = Find(request, response)) {
                           Show(*report, response);
                       }
                   }));
        server.Put(R"(/v1/reports/([^/]+)/parts/(\d+))",
                   route([this](const auto& request, auto& response) {
                       if (Report* const report = Find(request, response)) {
                           report->parts[std::stoull(request.matches[2].str())] = request.body;
                           response.status = 204;
                       }
                   }));
        server.Post(R"(/v1/reports/([^/]+)/complete)",
                    route([this](const auto& request, auto& response) {
                        if (Report* const report = Find(request, response)) {
                            report->received = true;
                            Show(*report, response);
                        }
                    }));
        server.Post(R"(/v1/reports/([^/]+)/still-happens)",
                    route([this](const auto& request, auto& response) {
                        if (Report* const report = Find(request, response)) {
                            last_build = json::parse(request.body)["build"];
                            report->outcome = {{"status", "not_fixed"},
                                               {"answer", ""},
                                               {"reopened_in", {{"tag", last_build}}}};
                            Show(*report, response);
                        }
                    }));
        server.Delete(R"(/v1/reports/([^/]+))", route([this](const auto& request, auto& response) {
                          if (Find(request, response)) {
                              reports.erase(request.get_header_value("Authorization"));
                              response.status = 204;
                          }
                      }));
        port = server.bind_to_any_port("127.0.0.1");
        thread = std::thread{[this] { server.listen_after_bind(); }};
        server.wait_until_ready();
    }

    ~FakeServer() {
        server.stop();
        thread.join();
    }

    std::string Url() const {
        return fmt::format("http://127.0.0.1:{}", port);
    }

    static void Refuse(httplib::Response& response, int status, const std::string& code) {
        response.status = status;
        response.set_content(json{{"error", {{"code", code}, {"message", ""}}}}.dump(),
                             "application/json");
    }

    /// The bytes of the one report that arrived.
    std::string Received() {
        std::scoped_lock lock{mutex};
        std::string out;
        for (const auto& [key, report] : reports) {
            if (report.received) {
                for (const auto& [index, part] : report.parts) {
                    out += part;
                }
            }
        }
        return out;
    }

    size_t Count(const std::string& call) {
        std::scoped_lock lock{mutex};
        return static_cast<size_t>(std::ranges::count(calls, call));
    }

    bool WaitCount(const std::string& call, size_t count) {
        const auto until = std::chrono::steady_clock::now() + 20s;
        while (Count(call) < count) {
            if (std::chrono::steady_clock::now() > until) {
                return false;
            }
            std::this_thread::sleep_for(5ms);
        }
        return true;
    }

    std::mutex mutex;
    std::map<std::string, Report> reports;
    std::vector<std::string> calls;
    std::function<bool(const httplib::Request&, httplib::Response&)> fail;
    json last_summary;
    std::string last_build;

private:
    Report* Find(const httplib::Request& request, httplib::Response& response) {
        const auto it = reports.find(request.get_header_value("Authorization"));
        if (it == reports.end() || it->second.id != request.matches[1].str()) {
            Refuse(response, 404, "not_found");
            return nullptr;
        }
        return &it->second;
    }

    static void Show(const Report& report, httplib::Response& response) {
        json out = {{"id", report.id}, {"state", report.received ? "received" : "uploading"}};
        if (!report.received) {
            out["part_bytes"] = PartBytes;
            out["part_count"] = (report.bytes + PartBytes - 1) / PartBytes;
            out["received_parts"] = json::array();
            for (const auto& [index, part] : report.parts) {
                out["received_parts"].push_back(index);
            }
        }
        if (!report.outcome.is_null()) {
            out["outcome"] = report.outcome;
        }
        response.set_content(out.dump(), "application/json");
    }

    httplib::Server server;
    std::thread thread;
    int port{};
    int created{};
};

class Updates {
public:
    BugReports::Queue::Listener Listener() {
        return [this](const BugReports::Update& update) {
            std::scoped_lock lock{mutex};
            all.push_back(update);
            changed.notify_all();
        };
    }

    std::optional<BugReports::Update> Wait(State state) {
        return WaitAny({state});
    }

    std::optional<BugReports::Update> WaitAny(std::initializer_list<State> states) {
        std::unique_lock lock{mutex};
        const auto find = [&] {
            return std::ranges::find_first_of(all, states, {}, &BugReports::Update::state);
        };
        if (!changed.wait_for(lock, 20s, [&] { return find() != all.end(); })) {
            return std::nullopt;
        }
        return *find();
    }

private:
    std::mutex mutex;
    std::condition_variable changed;
    std::vector<BugReports::Update> all;
};

struct Setup {
    Setup() {
        for (int i = 0; content.size() < PartBytes * 3 + 500; ++i) {
            content += std::to_string(i);
        }
        content.resize(PartBytes * 3 + 500);
        std::ofstream{zip, std::ios::binary} << content;
    }

    BugReports::Queue::Options Options(const std::string& url) const {
        return {.server = url,
                .directory = directory / "queue",
                .automatic = true,
                .first_retry = 5ms};
    }

    json Summary() const {
        return BugReports::Summary({{"created", "2026-12-23T15:04:05Z"},
                                    {"game", {{"title", "Lychee Kart"}, {"switch2", true}}}});
    }

    Tests::TempDir directory{"lichii-report-upload"};
    std::filesystem::path zip = directory / "lichii-bug-test.zip";
    std::string content;
};

} // Anonymous namespace

TEST_CASE("A bug report goes only to a safe address", "[frontend_common][report_upload]") {
    using BugReports::CheckedServer;
    REQUIRE(CheckedServer("https://bugs.example.org/") == "https://bugs.example.org");
    REQUIRE(CheckedServer("http://127.0.0.1:8770") == "http://127.0.0.1:8770");
    for (const char* const url :
         {"", "http://bugs.example.org", "http://127.0.0.1.example.org", "https://", "ftp://a",
          "bugs.example.org", "https://user@example.org", "https://example.org/path"}) {
        INFO(url);
        REQUIRE(CheckedServer(url).empty());
    }
}

TEST_CASE("A report's summary keeps to the server's limits", "[frontend_common][report_upload]") {
    std::string title;
    for (int i = 0; i < 300; ++i) {
        title += "\u00e9";
    }
    const json summary = BugReports::Summary(
        {{"created", "2026-12-23T15:04:05Z"},
         {"description", "Road went pink"},
         {"build", {{"tag", "build-731"}, {"scm_rev", "0d1788a"}, {"branch", "nx2"}}},
         {"system", {{"os", "Windows 11"}, {"cpu", "secret"}}},
         {"game", {{"title", title}, {"program_id", "0400486024DEC000"}, {"switch2", true}}},
         {"gpu", nullptr},
         {"state", "stuck"}});
    REQUIRE(summary["schema"] == 1);
    REQUIRE(summary["kind"] == "manual");
    REQUIRE(summary["build"]["commit"] == "0d1788a");
    REQUIRE(summary["platform"]["os_version"] == "Windows 11");
    REQUIRE(summary["game"]["title"].get<std::string>().size() == 400);
    REQUIRE(summary["gpu"].is_null());
    REQUIRE(summary["state"] == "stuck");
    REQUIRE(summary.dump().find("secret") == std::string::npos);
}

TEST_CASE("A report arrives whole, and its ZIP goes after that",
          "[frontend_common][report_upload]") {
    const Setup setup;
    FakeServer server;
    Updates updates;
    const auto options = setup.Options(server.Url());
    BugReports::Queue queue{options, updates.Listener()};
    queue.Add(setup.zip, setup.Summary());
    const auto sent = updates.Wait(State::Sent);
    REQUIRE(sent);
    REQUIRE(sent->id == "LR-7K3M-0001");
    REQUIRE(server.Received() == setup.content);
    REQUIRE(server.last_summary["file"]["bytes"] == setup.content.size());
    REQUIRE_FALSE(std::filesystem::exists(setup.zip));
    const auto reports = BugReports::SentReports(options.directory);
    REQUIRE(reports.size() == 1);
    REQUIRE(reports[0].id == "LR-7K3M-0001");
    REQUIRE(reports[0].game == "Lychee Kart");
}

TEST_CASE("Failed parts are sent again", "[frontend_common][report_upload]") {
    const Setup setup;
    FakeServer server;
    int requests = 0;
    server.fail = [&](const httplib::Request& request, httplib::Response& response) {
        if (request.method != "PUT" || ++requests % 2 == 0) {
            return false;
        }
        FakeServer::Refuse(response, requests % 3 == 0 ? 422 : 503,
                           requests % 3 == 0 ? "part_mismatch" : "not_accepting");
        return true;
    };
    Updates updates;
    BugReports::Queue queue{setup.Options(server.Url()), updates.Listener()};
    queue.Add(setup.zip, setup.Summary());
    REQUIRE(updates.Wait(State::Sent));
    REQUIRE(server.Received() == setup.content);
}

TEST_CASE("An unfinished upload goes on after a restart", "[frontend_common][report_upload]") {
    const Setup setup;
    FakeServer server;
    server.fail = [](const httplib::Request& request, httplib::Response& response) {
        if (request.method != "PUT" || !request.path.ends_with("/2")) {
            return false;
        }
        FakeServer::Refuse(response, 503, "not_accepting");
        return true;
    };
    const auto options = setup.Options(server.Url());
    {
        Updates updates;
        BugReports::Queue queue{options, updates.Listener()};
        queue.Add(setup.zip, setup.Summary());
        const auto waiting = updates.Wait(State::Waiting);
        REQUIRE(waiting);
        REQUIRE(waiting->problem == Problem::Busy);
        REQUIRE(waiting->id == "LR-7K3M-0001");
    }
    REQUIRE(std::filesystem::exists(setup.zip));
    {
        std::scoped_lock lock{server.mutex};
        server.fail = nullptr;
    }
    Updates updates;
    BugReports::Queue queue{options, updates.Listener()};
    const auto sent = updates.Wait(State::Sent);
    REQUIRE(sent);
    REQUIRE(sent->id == "LR-7K3M-0001");
    REQUIRE(server.Received() == setup.content);
    REQUIRE(server.Count("PUT /v1/reports/LR-7K3M-0001/parts/0") == 1);
}

TEST_CASE("A report waits while there is no connection", "[frontend_common][report_upload]") {
    const Setup setup;
    std::string dead;
    {
        FakeServer server;
        dead = server.Url();
    }
    Updates updates;
    BugReports::Queue queue{setup.Options(dead), updates.Listener()};
    queue.Add(setup.zip, setup.Summary());
    const auto waiting = updates.Wait(State::Waiting);
    REQUIRE(waiting);
    REQUIRE(waiting->problem == Problem::Offline);
    REQUIRE(waiting->id.empty());
    REQUIRE(std::filesystem::exists(setup.zip));
}

TEST_CASE("A report the server lost is made again once", "[frontend_common][report_upload]") {
    const Setup setup;
    FakeServer server;
    bool always = false;
    SECTION("and arrives") {}
    SECTION("then given up") {
        always = true;
    }
    bool lost = false;
    server.fail = [&](const httplib::Request& request, httplib::Response&) {
        if (request.path.ends_with("/parts/1") && (always || !lost)) {
            lost = true;
            server.reports.clear();
        }
        return false;
    };
    Updates updates;
    BugReports::Queue queue{setup.Options(server.Url()), updates.Listener()};
    queue.Add(setup.zip, setup.Summary());
    if (always) {
        const auto failed = updates.Wait(State::Failed);
        REQUIRE(failed);
        REQUIRE(failed->problem == Problem::Refused);
        REQUIRE(std::filesystem::exists(setup.zip));
        {
            std::scoped_lock lock{server.mutex};
            server.fail = nullptr;
        }
        queue.Retry(setup.zip);
    }
    const auto sent = updates.Wait(State::Sent);
    REQUIRE(sent);
    REQUIRE(sent->id == (always ? "LR-7K3M-0003" : "LR-7K3M-0002"));
    REQUIRE(server.Received() == setup.content);
}

TEST_CASE("A report over the server's limit is given back", "[frontend_common][report_upload]") {
    const Setup setup;
    FakeServer server;
    server.fail = [](const httplib::Request&, httplib::Response& response) {
        response.status = 413;
        response.set_content(R"({"error":{"code":"too_large","message":"","max_bytes":3000}})",
                             "application/json");
        return true;
    };
    Updates updates;
    BugReports::Queue queue{setup.Options(server.Url()), updates.Listener()};
    queue.Add(setup.zip, setup.Summary());
    const auto failed = updates.Wait(State::Failed);
    REQUIRE(failed);
    REQUIRE(failed->problem == Problem::TooLarge);
    REQUIRE(failed->max_bytes == 3000);
    REQUIRE(std::filesystem::exists(setup.zip));
}

TEST_CASE("A cancelled report is deleted on the server and kept on the PC",
          "[frontend_common][report_upload]") {
    const Setup setup;
    FakeServer server;
    server.fail = [](const httplib::Request& request, httplib::Response& response) {
        if (request.method != "PUT") {
            return false;
        }
        FakeServer::Refuse(response, 503, "not_accepting");
        return true;
    };
    Updates updates;
    const auto options = setup.Options(server.Url());
    BugReports::Queue queue{options, updates.Listener()};
    queue.Add(setup.zip, setup.Summary());
    REQUIRE(updates.Wait(State::Waiting));
    queue.Cancel(setup.zip);
    REQUIRE(updates.Wait(State::Cancelled));
    const auto until = std::chrono::steady_clock::now() + 20s;
    while (server.Count("DELETE /v1/reports/LR-7K3M-0001") == 0 &&
           std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(5ms);
    }
    {
        std::scoped_lock lock{server.mutex};
        REQUIRE(server.reports.empty());
    }
    REQUIRE(std::filesystem::exists(setup.zip));
}

TEST_CASE("A report cancelled just before Lichii closes is not sent later",
          "[frontend_common][report_upload]") {
    const Setup setup;
    FakeServer server;
    server.fail = [](const httplib::Request& request, httplib::Response&) {
        if (request.method == "PUT") {
            std::this_thread::sleep_for(300ms);
        }
        return false;
    };
    const auto options = setup.Options(server.Url());
    {
        Updates updates;
        BugReports::Queue queue{options, updates.Listener()};
        queue.Add(setup.zip, setup.Summary());
        const auto until = std::chrono::steady_clock::now() + 20s;
        while (server.Count("PUT /v1/reports/LR-7K3M-0001/parts/0") == 0 &&
               std::chrono::steady_clock::now() < until) {
            std::this_thread::sleep_for(5ms);
        }
        queue.Cancel(setup.zip);
    }
    Updates updates;
    BugReports::Queue queue{options, updates.Listener()};
    const auto until = std::chrono::steady_clock::now() + 20s;
    while (server.Count("DELETE /v1/reports/LR-7K3M-0001") == 0 &&
           std::chrono::steady_clock::now() < until) {
        std::this_thread::sleep_for(5ms);
    }
    {
        std::scoped_lock lock{server.mutex};
        REQUIRE(server.reports.empty());
    }
    REQUIRE(server.Count("POST /v1/reports/LR-7K3M-0001/complete") == 0);
    REQUIRE(std::filesystem::exists(setup.zip));
}

TEST_CASE("A report is either sent or cancelled, never half of each",
          "[frontend_common][report_upload]") {
    for (int i = 0; i < 60; ++i) {
        INFO(i);
        const Setup setup;
        FakeServer server;
        Updates updates;
        BugReports::Queue queue{setup.Options(server.Url()), updates.Listener()};
        queue.Add(setup.zip, setup.Summary());
        const auto until = std::chrono::steady_clock::now() + 20s;
        while (server.Received().empty() && std::chrono::steady_clock::now() < until) {
            std::this_thread::yield();
        }
        std::this_thread::sleep_for(std::chrono::microseconds{i * 20});
        queue.Cancel(setup.zip);
        const auto end = updates.WaitAny({State::Sent, State::Cancelled});
        REQUIRE(end);
        if (end->state == State::Sent) {
            REQUIRE_FALSE(std::filesystem::exists(setup.zip));
            REQUIRE_FALSE(server.Received().empty());
            continue;
        }
        REQUIRE(std::filesystem::exists(setup.zip));
        while (!server.Received().empty() && std::chrono::steady_clock::now() < until) {
            std::this_thread::yield();
        }
        REQUIRE(server.Received().empty());
    }
}

TEST_CASE("A refused delete of a cancelled report is kept for later",
          "[frontend_common][report_upload]") {
    const Setup setup;
    FakeServer server;
    server.fail = [](const httplib::Request& request, httplib::Response& response) {
        if (request.method == "PUT") {
            FakeServer::Refuse(response, 503, "not_accepting");
            return true;
        }
        if (request.method == "DELETE") {
            response.status = 403;
            return true;
        }
        return false;
    };
    const auto options = setup.Options(server.Url());
    {
        Updates updates;
        BugReports::Queue queue{options, updates.Listener()};
        queue.Add(setup.zip, setup.Summary());
        REQUIRE(updates.Wait(State::Waiting));
        queue.Cancel(setup.zip);
        REQUIRE(server.WaitCount("DELETE /v1/reports/LR-7K3M-0001", 1));
    }
    {
        std::scoped_lock lock{server.mutex};
        server.fail = nullptr;
    }
    Updates updates;
    BugReports::Queue queue{options, updates.Listener()};
    REQUIRE(server.WaitCount("DELETE /v1/reports/LR-7K3M-0001", 2));
    std::scoped_lock lock{server.mutex};
    REQUIRE(server.reports.empty());
}

TEST_CASE("A cancel that can't be saved still leaves nothing to send later",
          "[frontend_common][report_upload]") {
    const Setup setup;
    FakeServer server;
    server.fail = [](const httplib::Request& request, httplib::Response& response) {
        if (request.method != "PUT") {
            return false;
        }
        FakeServer::Refuse(response, 503, "not_accepting");
        return true;
    };
    const auto options = setup.Options(server.Url());
    const auto record = options.directory / "lichii-bug-test.json";
    {
        Updates updates;
        BugReports::Queue queue{options, updates.Listener()};
        queue.Add(setup.zip, setup.Summary());
        REQUIRE(updates.Wait(State::Waiting));
        // A folder in its place keeps the mark from being written.
        std::filesystem::create_directories(options.directory / "lichii-bug-test.json.cancelled" /
                                            "x");
        queue.Cancel(setup.zip);
        REQUIRE_FALSE(std::filesystem::exists(record));
        REQUIRE(server.WaitCount("DELETE /v1/reports/LR-7K3M-0001", 1));
    }
    REQUIRE(std::filesystem::exists(setup.zip));
}

#ifndef _WIN32
TEST_CASE("A cancel that can't be saved is not undone by a save already running",
          "[frontend_common][report_upload]") {
    const Setup setup;
    FakeServer server;
    const auto options = setup.Options(server.Url());
    const auto record = options.directory / "lichii-bug-test.json";
    const auto partial = options.directory / "lichii-bug-test.json.partial";
    int pipe = -1;
    server.fail = [&](const httplib::Request& request, httplib::Response& response) {
        // The new ID is saved into this pipe, which is too small for the record. The save can't end
        // before the test has read all of it.
        if (request.method == "POST" && request.path == "/v1/reports") {
            mkfifo(partial.c_str(), 0600);
            pipe = open(partial.c_str(), O_RDONLY | O_NONBLOCK);
            return false;
        }
        // Nothing else is accepted, so the report is never sent before a late cancel.
        FakeServer::Refuse(response, 503, "not_accepting");
        return true;
    };
    Updates updates;
    BugReports::Queue queue{options, updates.Listener()};
    auto summary = setup.Summary();
    summary["padding"] = std::string(300'000, 'x');
    queue.Add(setup.zip, summary);
    REQUIRE(server.WaitCount("POST /v1/reports", 1));

    const auto until = std::chrono::steady_clock::now() + 20s;
    const auto wait_read = [&](auto done) {
        std::array<char, 4096> part;
        while (!done(read(pipe, part.data(), part.size()))) {
            if (std::chrono::steady_clock::now() > until) {
                return false;
            }
            std::this_thread::sleep_for(100us);
        }
        return true;
    };
    const bool save_began = wait_read([](ssize_t size) { return size > 0; });
    std::filesystem::create_directories(options.directory / "lichii-bug-test.json.cancelled" / "x");
    auto cancel = std::async(std::launch::async, [&] { queue.Cancel(setup.zip); });
    // Cancel waits for the save. One that doesn't gets the time to end first.
    cancel.wait_for(200ms);
    const bool save_ended = wait_read([](ssize_t size) { return size == 0; });
    // After a timeout, a save that still runs fails at the closed pipe, and none opens it again.
    if (!save_ended) {
        std::filesystem::remove(partial);
    }
    close(pipe);
    cancel.get();
    const bool deleted = server.WaitCount("DELETE /v1/reports/LR-7K3M-0001", 1);
    REQUIRE(save_began);
    REQUIRE(save_ended);
    REQUIRE(deleted);
    REQUIRE_FALSE(std::filesystem::exists(record));
    REQUIRE(std::filesystem::exists(setup.zip));
}
#endif

namespace {

BugReports::AutomaticReport Crash(const std::string& code = "SIGSEGV",
                                  const std::string& day = "2026-12-24") {
    return {.title = "Lychee Kart",
            .body = {{"kind", "crash"},
                     {"day", day},
                     {"build", {{"tag", "build-999"}}},
                     {"game", {{"program_id", "0400C3F00006E000"}}},
                     {"failure", {{"code", code}}}}};
}

} // Anonymous namespace

TEST_CASE("An automatic report is sent once a day and can be deleted",
          "[frontend_common][report_upload]") {
    const Setup setup;
    FakeServer server;
    Updates updates;
    const auto options = setup.Options(server.Url());
    BugReports::Queue queue{options, updates.Listener()};
    REQUIRE_FALSE(queue.WasReported(Crash()));
    const auto name = queue.AddAutomatic(Crash());
    REQUIRE_FALSE(name.has_extension());
    const auto sent = updates.Wait(State::Sent);
    REQUIRE(sent);
    REQUIRE(sent->zip == name);
    REQUIRE(server.last_summary == Crash().body);

    REQUIRE(queue.WasReported(Crash()));
    REQUIRE_FALSE(queue.WasReported(Crash("SIGABRT")));
    REQUIRE_FALSE(queue.WasReported(Crash("SIGSEGV", "2026-12-25")));

    const auto reports = BugReports::SentReports(options.directory);
    REQUIRE(reports.size() == 1);
    REQUIRE(reports[0].game == "Lychee Kart");
    REQUIRE(reports[0].automatic == Crash().body);
    REQUIRE(BugReports::DeleteSentReport(server.Url(), options.directory, sent->id));
    REQUIRE(server.reports.empty());
    REQUIRE(BugReports::SentReports(options.directory).empty());
}

TEST_CASE("An earlier yes sends no memory or graphics numbers before the player was told",
          "[frontend_common][report_upload][privacy]") {
    const Setup setup;
    const json numbers{{"pc_left_mib", 430}, {"refused_graphics_kib", 65536}};
    const json start{{"error", "VK_ERROR_INITIALIZATION_FAILED"}, {"cards", 0}};
    for (const bool told : {false, true}) {
        FakeServer server;
        Updates updates;
        auto options = setup.Options(server.Url());
        options.directory /= told ? "told" : "not told";
        BugReports::Queue queue{options, updates.Listener()};
        auto report = Crash();
        report.body["memory"] = numbers;
        report.body["graphics_start"] = start;
        queue.AddAutomatic(BugReports::Sendable(report, told));
        REQUIRE(updates.Wait(State::Sent));
        CHECK(server.last_summary == (told ? report : Crash()).body);
    }
}

TEST_CASE("An automatic report waits from its first failure", "[frontend_common][report_upload]") {
    const Setup setup;
    FakeServer server;
    server.fail = [failed = false](const httplib::Request&, httplib::Response& response) mutable {
        if (std::exchange(failed, true)) {
            return false;
        }
        FakeServer::Refuse(response, 503, "not_accepting");
        return true;
    };
    Updates updates;
    BugReports::Queue queue{setup.Options(server.Url()), updates.Listener()};
    const auto name = queue.AddAutomatic(Crash());
    REQUIRE(updates.Wait(State::Sent));
    const auto waiting = updates.Wait(State::Waiting);
    REQUIRE(waiting);
    REQUIRE(waiting->zip == name);
    REQUIRE(waiting->problem == Problem::Busy);
}

TEST_CASE("A sent report stays listed when the server can't delete it",
          "[frontend_common][report_upload]") {
    const Setup setup;
    FakeServer server;
    Updates updates;
    const auto options = setup.Options(server.Url());
    BugReports::Queue queue{options, updates.Listener()};
    queue.AddAutomatic(Crash());
    const auto sent = updates.Wait(State::Sent);
    REQUIRE(sent);
    {
        std::scoped_lock lock{server.mutex};
        server.fail = [](const httplib::Request&, httplib::Response& response) {
            FakeServer::Refuse(response, 503, "not_accepting");
            return true;
        };
    }
    REQUIRE_FALSE(BugReports::DeleteSentReport(server.Url(), options.directory, sent->id));
    REQUIRE(BugReports::SentReports(options.directory).size() == 1);
}

TEST_CASE("Nothing is sent after a no", "[frontend_common][report_upload]") {
    const Setup setup;
    FakeServer server;
    auto options = setup.Options(server.Url());
    server.fail = [](const httplib::Request&, httplib::Response& response) {
        FakeServer::Refuse(response, 503, "not_accepting");
        return true;
    };
    const auto takes_nothing = [&server] {
        {
            std::scoped_lock lock{server.mutex};
            server.calls.clear();
            server.fail = nullptr;
        }
        std::this_thread::sleep_for(200ms);
        std::scoped_lock lock{server.mutex};
        return server.calls.empty() && server.reports.empty();
    };
    SECTION("to one report") {
        Updates updates;
        BugReports::Queue queue{options, updates.Listener()};
        queue.Cancel(queue.AddAutomatic(Crash()));
        REQUIRE(updates.Wait(State::Cancelled));
        REQUIRE(takes_nothing());
    }
    SECTION("to all of them while they wait") {
        Updates updates;
        BugReports::Queue queue{options, updates.Listener()};
        queue.AddAutomatic(Crash());
        queue.CancelAutomatic();
        REQUIRE(updates.Wait(State::Cancelled));
        REQUIRE(takes_nothing());
    }
    SECTION("that came before the next start") {
        {
            BugReports::Queue queue{options, {}};
            queue.AddAutomatic(Crash());
        }
        options.automatic = false;
        BugReports::Queue queue{options, {}};
        REQUIRE(takes_nothing());
    }
    REQUIRE(std::filesystem::is_empty(options.directory));
}

TEST_CASE("A no while an automatic report is on its way deletes it",
          "[frontend_common][report_upload]") {
    const Setup setup;
    FakeServer server;
    Updates updates;
    std::optional<BugReports::Queue> queue;
    std::atomic<bool> arrived{};
    std::atomic<bool> cancelled{};
    server.fail = [&](const httplib::Request& request, httplib::Response&) {
        if (request.path == "/v1/auto-reports") {
            arrived = true;
            while (!cancelled) {
                std::this_thread::sleep_for(1ms);
            }
        }
        return false;
    };
    queue.emplace(setup.Options(server.Url()), updates.Listener());
    queue->AddAutomatic(Crash());
    while (!arrived) {
        std::this_thread::sleep_for(1ms);
    }
    queue->CancelAutomatic();
    cancelled = true;
    REQUIRE(server.WaitCount("DELETE /v1/reports/LR-7K3M-0001", 1));
    queue.reset();
    REQUIRE(server.reports.empty());
}

namespace {

using Kind = BugReports::News::Kind;
using BugReports::Build;
using BugReports::Player;

const Build OldNightly{"nightly-0123456789", 1'798'000'000};
const Build NewNightly{"nightly-66ed645124", 1'798'087'380};
const Player OnNightly{.nightly = true, .running = OldNightly};
const Player OnStable{.nightly = false, .running = {"build-753"}};

json FixedOutcome() {
    return {{"status", "should_be_fixed"},
            {"answer", ""},
            {"nightly", {{"tag", NewNightly.tag}, {"date", "2026-12-24T04:43:00Z"}}},
            {"stable", nullptr},
            {"reopened_in", nullptr}};
}

/// Sent reports, a server that knows them and a watch that doesn't wait long.
struct News {
    explicit News(int reports) {
        Updates updates;
        BugReports::Queue queue{setup.Options(server.Url()), updates.Listener()};
        for (int i = 0; i < reports; ++i) {
            queue.AddAutomatic(Crash(fmt::format("SIG{}", i)));
        }
        const auto until = std::chrono::steady_clock::now() + 20s;
        while (Reports().size() < static_cast<size_t>(reports) &&
               std::chrono::steady_clock::now() < until) {
            std::this_thread::sleep_for(5ms);
        }
        REQUIRE(Reports().size() == static_cast<size_t>(reports));
    }

    BugReports::OutcomeWatch::Options Options(const Player& player) const {
        return {.server = server.Url(),
                .directory = directory,
                .player = player,
                .start = 5ms,
                .pause = 4ms,
                .short_pause = 2ms,
                .retry = 20ms};
    }

    std::vector<BugReports::SentReport> Reports() const {
        return BugReports::SentReports(directory);
    }

    void SetOutcome(const json& outcome) {
        std::scoped_lock lock{server.mutex};
        for (auto& [key, report] : server.reports) {
            report.outcome = outcome;
        }
    }

    void SetFail(decltype(FakeServer::fail) fail) {
        std::scoped_lock lock{server.mutex};
        server.fail = std::move(fail);
    }

    template <typename Done>
    static bool Wait(Done done) {
        const auto until = std::chrono::steady_clock::now() + 20s;
        while (!done()) {
            if (std::chrono::steady_clock::now() > until) {
                return false;
            }
            std::this_thread::sleep_for(5ms);
        }
        return true;
    }

    bool WaitAsked() const {
        return Wait([this] {
            return std::ranges::all_of(Reports(), [](const auto& report) {
                return report.asked.time_since_epoch() != 0s;
            });
        });
    }

    size_t Questions() {
        std::scoped_lock lock{server.mutex};
        return static_cast<size_t>(std::ranges::count_if(
            server.calls, [](const std::string& call) { return call.starts_with("GET"); }));
    }

    Setup setup;
    std::filesystem::path directory = setup.directory / "queue";
    FakeServer server;
};

bool Refuse(const httplib::Request&, httplib::Response& response) {
    FakeServer::Refuse(response, 503, "not_accepting");
    return true;
}

} // Anonymous namespace

TEST_CASE("A nightly's name gives its date", "[frontend_common][report_outcome]") {
    using BugReports::NightlyDate;
    REQUIRE(NightlyDate("Nightly \u00b7 24 Dec 2026 \u00b7 04:43 UTC") == NewNightly.date);
    REQUIRE(NightlyDate("Nightly \u00b7 1 Jan 1970 \u00b7 00:01 UTC") == 60);
    for (const char* const name :
         {"", "Lichii 2026.12.4", "Test build 731", "Nightly \u00b7 24 Foo 2026 \u00b7 04:43 UTC",
          "Nightly \u00b7 31 Feb 2026 \u00b7 04:43 UTC"}) {
        INFO(name);
        REQUIRE(NightlyDate(name) == 0);
    }
}

TEST_CASE("The player's channel and build decide what a report says",
          "[frontend_common][report_outcome]") {
    const auto tell = [](const json& outcome, const Player& player) {
        return BugReports::Tell(*BugReports::ReadOutcome(outcome), player);
    };
    json outcome = FixedOutcome();
    const Player updated{.nightly = true, .running = NewNightly};
    const Player newer{.nightly = true, .running = {"nightly-ffffffffff", NewNightly.date + 60}};
    REQUIRE(tell(outcome, OnNightly) == BugReports::News{Kind::FixOut, NewNightly, ""});
    REQUIRE(tell(outcome, updated) == BugReports::News{Kind::FixInstalled, NewNightly, ""});
    REQUIRE(tell(outcome, newer).kind == Kind::FixInstalled);
    REQUIRE(tell(outcome, OnStable) == BugReports::News{Kind::FixComing, {}, ""});

    outcome["stable"] = {{"tag", "build-780"}, {"date", nullptr}};
    REQUIRE(tell(outcome, OnStable) == BugReports::News{Kind::FixOut, {"build-780"}, ""});
    REQUIRE(tell(outcome, {.nightly = false, .running = {"build-780"}}).kind == Kind::FixInstalled);
    // The stable build has it, whatever comes next.
    REQUIRE(tell(outcome, {.nightly = true, .running = {"build-781"}}) ==
            BugReports::News{Kind::FixInstalled, {"build-780"}, ""});
    // A build of one's own has no known fixes.
    REQUIRE(tell(outcome, {.nightly = true, .running = {}}).kind == Kind::FixOut);

    outcome = {{"status", "not_fixed"},
               {"reopened_in", {{"tag", NewNightly.tag}, {"date", "2026-12-24T04:43:00Z"}}}};
    REQUIRE(tell(outcome, OnNightly) == BugReports::News{Kind::NotFixed, NewNightly, ""});
    REQUIRE(tell(outcome, OnStable) == BugReports::News{Kind::NotFixed, {}, ""});
    REQUIRE(tell({{"status", "closed"}}, OnStable).kind == Kind::Closed);
    REQUIRE(tell({{"status", "closed"}, {"answer", "Turn off the mod"}}, OnStable) ==
            BugReports::News{Kind::Answered, {}, "Turn off the mod"});
    REQUIRE(tell({{"status", "something new"}}, OnStable).kind == Kind::Received);
    REQUIRE_FALSE(BugReports::ReadOutcome(nullptr));
    REQUIRE_FALSE(BugReports::ReadOutcome(json::array()));
}

TEST_CASE("Lichii asks about each report once a day", "[frontend_common][report_outcome]") {
    News news{3};
    news.SetOutcome({{"status", "in_progress"}, {"answer", ""}});
    {
        BugReports::OutcomeWatch watch{news.Options(OnNightly), {}};
        REQUIRE(news.WaitAsked());
    }
    for (const auto& report : news.Reports()) {
        REQUIRE(report.Tell(OnNightly).kind == Kind::InProgress);
        REQUIRE(report.unseen);
    }
    REQUIRE(news.Questions() == 3);
    BugReports::MarkSeen(news.directory);
    BugReports::OutcomeWatch watch{news.Options(OnNightly), {}};
    std::this_thread::sleep_for(100ms);
    // The list shows what is known from a moment ago.
    watch.AskNow();
    REQUIRE_FALSE(watch.GetState().asking);
    std::this_thread::sleep_for(100ms);
    REQUIRE(news.Questions() == 3);
    REQUIRE_FALSE(news.Reports().front().unseen);
}

TEST_CASE("A server that gives no outcome changes nothing", "[frontend_common][report_outcome]") {
    News news{1};
    BugReports::OutcomeWatch watch{news.Options(OnNightly), {}};
    REQUIRE(news.WaitAsked());
    const auto report = news.Reports().front();
    REQUIRE(report.Tell(OnNightly).kind == Kind::Sent);
    REQUIRE_FALSE(report.unseen);
    REQUIRE_FALSE(report.CanStillHappen(OnNightly));
}

TEST_CASE("Offline, the last answers stay", "[frontend_common][report_outcome]") {
    News news{2};
    news.SetOutcome(FixedOutcome());
    {
        BugReports::OutcomeWatch watch{news.Options(OnNightly), {}};
        REQUIRE(news.WaitAsked());
    }
    auto options = news.Options(OnNightly);
    options.start = 1h;
    BugReports::OutcomeWatch watch{options, {}};
    news.SetFail(Refuse);
    // Answers from less than five minutes ago are not asked for again, so say something.
    watch.StillHappens(news.Reports().front().id);
    REQUIRE(News::Wait([&] { return watch.GetState().offline; }));
    const auto reports = news.Reports();
    REQUIRE(reports.back().Tell(OnNightly).kind == Kind::FixOut);
    REQUIRE(reports.front().Tell(OnNightly).kind == Kind::StillHappens);
    REQUIRE_FALSE(reports.front().still_happens_told);
}

TEST_CASE("A report that is gone is not asked about again", "[frontend_common][report_outcome]") {
    News news{1};
    {
        std::scoped_lock lock{news.server.mutex};
        news.server.reports.clear();
    }
    for (int i = 0; i < 2; ++i) {
        BugReports::OutcomeWatch watch{news.Options(OnNightly), {}};
        REQUIRE(News::Wait([&] { return news.Reports().front().gone; }));
        watch.AskNow();
        std::this_thread::sleep_for(50ms);
    }
    REQUIRE(news.Questions() == 1);
    REQUIRE(news.Reports().front().Tell(OnNightly).kind == Kind::Deleted);
    BugReports::ForgetSentReport(news.directory, news.Reports().front().id);
    REQUIRE(news.Reports().empty());
}

TEST_CASE("Still happens is told once the server answers", "[frontend_common][report_outcome]") {
    News news{1};
    news.SetOutcome(FixedOutcome());
    const Player player{.nightly = true, .running = NewNightly};
    const std::string id = news.Reports().front().id;
    {
        BugReports::OutcomeWatch watch{news.Options(player), {}};
        REQUIRE(news.WaitAsked());
        BugReports::MarkSeen(news.directory);
        REQUIRE(news.Reports().front().CanStillHappen(player));
        news.SetFail(Refuse);
        watch.StillHappens(id);
        REQUIRE(news.server.WaitCount("POST /v1/reports/" + id + "/still-happens", 2));
    }
    REQUIRE_FALSE(news.Reports().front().still_happens_told);
    news.SetFail(nullptr);
    // Lichii was closed before it could.
    BugReports::OutcomeWatch watch{news.Options(player), {}};
    REQUIRE(News::Wait([&] { return news.Reports().front().still_happens_told; }));
    REQUIRE(news.server.last_build == NewNightly.tag);
    const auto report = news.Reports().front();
    REQUIRE(report.Tell(player) == BugReports::News{Kind::StillHappens, NewNightly, ""});
    REQUIRE_FALSE(report.CanStillHappen(player));
    // The player knows this one.
    REQUIRE_FALSE(report.unseen);
}

TEST_CASE("A sent report can change while the list is read", "[frontend_common][report_outcome]") {
    News news{2};
    news.SetOutcome(FixedOutcome());
    {
        BugReports::OutcomeWatch watch{news.Options(OnNightly), {}};
        REQUIRE(news.WaitAsked());
    }
    std::atomic<bool> stop{};
    std::jthread reader{[&] {
        while (!stop) {
            void(news.Reports());
        }
    }};
    int lost = 0;
    for (s64 i = 0; i < 200; ++i) {
        const Build build{NewNightly.tag, NewNightly.date + i};
        BugReports::CloseFixed(news.directory, {.nightly = true, .running = build});
        const auto reports = news.Reports();
        lost += reports.size() != 2 ||
                std::ranges::count(reports, build, &BugReports::SentReport::closed_in) != 2;
    }
    stop = true;
    REQUIRE(lost == 0);
}

TEST_CASE("After an update, the fixes that came with it are told once",
          "[frontend_common][report_outcome]") {
    News news{2};
    news.SetOutcome(FixedOutcome());
    {
        BugReports::OutcomeWatch watch{news.Options(OnNightly), {}};
        REQUIRE(news.WaitAsked());
    }
    using BugReports::CloseFixed;
    using BugReports::FixedReports;
    const Player updated{.nightly = true, .running = NewNightly};
    const Player later{.nightly = true, .running = {"nightly-ffffffffff", NewNightly.date + 90}};
    REQUIRE(FixedReports(news.directory, OnNightly).empty());
    using BugReports::FixesIn;
    REQUIRE(FixesIn(news.Reports(), NewNightly, OnNightly).size() == 2);
    REQUIRE(FixesIn(news.Reports(), OldNightly, OnNightly).empty());
    REQUIRE(FixesIn(news.Reports(), {"build-999"}, OnNightly).empty());
    REQUIRE(FixesIn(news.Reports(), later.running, updated).empty());
    REQUIRE(FixedReports(news.directory, updated).size() == 2);
    CloseFixed(news.directory, updated);
    REQUIRE(FixedReports(news.directory, updated).empty());
    REQUIRE(FixedReports(news.directory, later).empty());
}
