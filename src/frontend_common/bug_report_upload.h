// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <chrono>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "common/common_types.h"
#include "frontend_common/automatic_report.h"

/// Sends bug-report ZIPs to the Lichii report server (docs/nx2/bug-bundle.md, "Sending").
namespace BugReports {

/// The report server this build sends to (LICHII_BUG_REPORT_URL), or empty when it has none and
/// reports are only saved on this PC.
std::string BuiltInServer();

/// The address without a trailing slash, or empty when reports may not be sent there: only https,
/// or plain http to 127.0.0.1 for tests.
std::string CheckedServer(std::string_view url);

/// What the server is told about this build: stable, nightly or dev, its system and its processor.
std::string_view Channel();
std::string_view HostOs();
std::string_view HostArch();
/// build-731, nightly-<the commit's first 10 digits>, or empty for a build that isn't published.
std::string PublishedBuildTag();

struct ServerStatus {
    /// False when the server gave no usable answer; the other values are then defaults.
    bool answered{};
    bool accepting{true};
    u64 max_bytes{256ULL << 20};
    /// Plain text from the server for the player, usually empty
    std::string message;
};

/// Asks what the server takes now. Blocks for at most a few seconds.
ServerStatus AskServer(const std::string& server);

/// What the server is told about a report before its ZIP: a part of the ZIP's bundle.json.
nlohmann::json Summary(const nlohmann::json& bundle);

struct Update {
    enum class State {
        Sending,
        /// Not possible now; the queue tries again by itself.
        Waiting,
        Sent,
        /// Given up. The ZIP is still on this PC, except for Problem::FileGone.
        Failed,
        Cancelled,
    };
    enum class Problem {
        None,
        /// The server gave no answer.
        Offline,
        /// The server answered that it can't take the report now.
        Busy,
        /// The ZIP is over the server's limit, which is in max_bytes.
        TooLarge,
        /// The server refused the report.
        Refused,
        /// It could not be sent within a week.
        Expired,
        /// The ZIP is missing or was changed.
        FileGone,
    };

    /// The ZIP, or what AddAutomatic returned
    std::filesystem::path zip;
    State state{};
    Problem problem{};
    /// LR-XXXX-XXXX, empty until the server has given one
    std::string id;
    u64 sent{};
    u64 bytes{};
    u64 max_bytes{};
};

struct SentReport {
    std::string id;
    /// The game's title, empty for a report without a game
    std::string game;
    std::chrono::system_clock::time_point sent;
    /// All that an automatic report holds, or null for a report the player made
    nlohmann::json automatic;
};

/// The reports sent from this PC, newest first.
std::vector<SentReport> SentReports(const std::filesystem::path& directory);

/// Asks the server to delete a sent report, and forgets it once it has. Blocks for at most a few
/// seconds. False when the server gave no usable answer.
bool DeleteSentReport(const std::string& server, const std::filesystem::path& directory,
                      const std::string& id);

/// Where the queue keeps one small file per report.
std::filesystem::path DefaultQueueDirectory();

/// Uploads reports one at a time from a low-priority thread. What is not finished when the queue is
/// destroyed goes on with the next queue on the same directory.
class Queue {
public:
    struct Options {
        std::string server;
        std::filesystem::path directory;
        /// False drops the automatic reports that are still to be sent.
        bool automatic{};
        /// The first wait after a failure; it doubles up to 150 times this.
        std::chrono::milliseconds first_retry{2000};
    };
    /// Called on the queue's thread, never after the queue is destroyed.
    using Listener = std::function<void(const Update&)>;

    Queue(Options options, Listener listener);
    ~Queue();

    Queue(const Queue&) = delete;
    Queue& operator=(const Queue&) = delete;

    /// Queues a ZIP with its Summary. Reads the whole file once. Throws std::runtime_error.
    void Add(const std::filesystem::path& zip, nlohmann::json summary);
    /// Whether the same failure was reported that day.
    bool WasReported(const AutomaticReport& report) const;
    /// Queues an automatic report. Returns what stands for its ZIP in Update, Cancel and Retry.
    /// Throws std::runtime_error.
    std::filesystem::path AddAutomatic(AutomaticReport report);
    /// Cancels every automatic report that is not sent.
    void CancelAutomatic();
    /// Starts a failed report again as a new one.
    void Retry(const std::filesystem::path& zip);
    /// Stops sending and asks the server to delete what it has. The ZIP stays on this PC.
    void Cancel(const std::filesystem::path& zip);

private:
    class Worker;
    std::shared_ptr<Worker> worker;
};

} // namespace BugReports
