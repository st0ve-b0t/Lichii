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
#include "frontend_common/bug_report_outcome.h"

/// Sends bug-report ZIPs to the Lichii report server (docs/nx2/bug-bundle.md, "Sending").
namespace BugReports {

/// The report server this build sends to (LICHII_BUG_REPORT_URL), or empty when it has none and
/// reports are only saved on this PC.
std::string BuiltInServer();

/// The address without a trailing slash, or empty when reports may not be sent there: only https,
/// or plain http to 127.0.0.1 for tests.
std::string CheckedServer(std::string_view url);

/// The first `limit` characters of UTF-8 text.
std::string Clip(std::string text, size_t limit);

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
    /// 16 digits, or empty
    std::string program_id;
    std::chrono::system_clock::time_point sent;
    /// The published build it was made with, if that is known
    Build build;
    /// What the player wrote
    std::string description;
    /// All that an automatic report holds, or null for a report the player made
    nlohmann::json automatic;

    /// The server's last answer, if it had one
    std::optional<Outcome> outcome;
    /// When the server last answered, or 0 in Unix seconds
    std::chrono::system_clock::time_point asked;
    /// It is no longer on the server.
    bool gone{};
    /// The player has not seen the last change.
    bool unseen{};
    /// The build in which the player said that it still happens, and whether the server knows
    std::optional<Build> still_happens;
    bool still_happens_told{};
    /// The build in which the player closed the message that this should be fixed now
    Build closed_in;

    News Tell(const Player& player) const;
    /// Whether the player can say that it still happens.
    bool CanStillHappen(const Player& player) const;
};

/// The reports sent from this PC, newest first.
std::vector<SentReport> SentReports(const std::filesystem::path& directory);

/// The player saw the last change of every report.
void MarkSeen(const std::filesystem::path& directory);

/// The reports to tell the player about after an update: the fixes that came with the running
/// build. Empty once CloseFixed was called in this build.
std::vector<SentReport> FixedReports(const std::filesystem::path& directory, const Player& player);
void CloseFixed(const std::filesystem::path& directory, const Player& player);

/// The reports that a release should fix and the running build doesn't.
std::vector<SentReport> FixesIn(std::vector<SentReport> reports, const Build& release,
                                const Player& player);

/// Asks the server to delete a sent report, and forgets it once it has. Blocks for at most a few
/// seconds. False when the server gave no usable answer.
bool DeleteSentReport(const std::string& server, const std::filesystem::path& directory,
                      const std::string& id);

/// Forgets a report that the server no longer has.
void ForgetSentReport(const std::filesystem::path& directory, const std::string& id);

/// Asks the server what happened to the sent reports, from a low-priority thread. Each report is
/// asked about on its own, in random order and some time apart, so that the questions don't show
/// that the reports come from one PC.
class OutcomeWatch {
public:
    struct Options {
        std::string server;
        std::filesystem::path directory;
        Player player;
        /// Before the first question
        std::chrono::milliseconds start{20'000};
        /// Between two questions, half as long up to one and a half times as long
        std::chrono::milliseconds pause{40'000};
        /// The same while the player waits
        std::chrono::milliseconds short_pause{1500};
        /// Until "still happens" is sent again after a failure
        std::chrono::milliseconds retry{600'000};
    };
    struct State {
        /// The player waits for answers.
        bool asking{};
        /// The last question got no usable answer.
        bool offline{};
    };
    /// Called on the watch's thread when a report or the state changed, never after the watch is
    /// destroyed.
    using Listener = std::function<void()>;

    /// Asks about each report that it didn't ask about for a day.
    OutcomeWatch(Options options, Listener listener);
    ~OutcomeWatch();

    OutcomeWatch(const OutcomeWatch&) = delete;
    OutcomeWatch& operator=(const OutcomeWatch&) = delete;

    void SetNightly(bool nightly);
    Player GetPlayer() const;
    State GetState() const;
    /// The player opened the list or asked to try again.
    void AskNow();
    /// Saves that the problem still happens in the running build, and tells the server.
    void StillHappens(const std::string& id);

private:
    class Worker;
    std::shared_ptr<Worker> worker;
};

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
