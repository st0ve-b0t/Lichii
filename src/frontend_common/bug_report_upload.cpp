// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <condition_variable>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <limits>
#include <mutex>
#include <optional>
#include <random>
#include <set>
#include <span>
#include <stdexcept>
#include <thread>
#include <utility>

#include <fmt/format.h>
#include <openssl/evp.h>
#include <openssl/rand.h>

#include "common/fs/path_util.h"
#include "common/httplib.h"
#include "common/logging.h"
#include "common/net/ca_store.h"
#include "common/scm_rev.h"
#include "common/thread.h"
#include "frontend_common/bug_report_upload.h"

namespace BugReports {

namespace {

using nlohmann::json;
using Clock = std::chrono::steady_clock;
using SystemClock = std::chrono::system_clock;
using namespace std::chrono_literals;

constexpr size_t BlockSize = 64 * 1024;
constexpr size_t TextLimit = 200;
constexpr size_t DescriptionLimit = 4000;
constexpr size_t AnswerLimit = 1024 * 1024;
/// The protocol's ceilings
constexpr u64 MaxParts = 128;
constexpr u64 MaxPartBytes = 64ULL << 20;
constexpr int MaxBackoffFactor = 150;
constexpr size_t KeptSentReports = 50;
constexpr auto GiveUpAfter = std::chrono::days{7};
constexpr auto ProgressInterval = 100ms;
constexpr auto AskAgainAfter = 24h;
/// With the list open
constexpr auto AskAgainSoon = 5min;
constexpr auto KeptOnServer = std::chrono::days{90};
/// Failures in a row before the player is told that the report waits. An automatic report has no
/// progress to show, so its first failure is told.
constexpr int QuietFailures = 3;
constexpr auto QuietWait = 10s;

std::string Hex(std::span<const unsigned char> bytes) {
    std::string out;
    out.reserve(bytes.size() * 2);
    for (const unsigned char byte : bytes) {
        out += fmt::format("{:02x}", byte);
    }
    return out;
}

/// SHA-256 of `size` bytes from `offset`, or nothing when the file has fewer.
std::optional<std::string> HashFile(const std::filesystem::path& path, u64 offset, u64 size) {
    std::ifstream file{path, std::ios::binary};
    file.seekg(static_cast<std::streamoff>(offset));
    const std::unique_ptr<EVP_MD_CTX, decltype(&EVP_MD_CTX_free)> context{EVP_MD_CTX_new(),
                                                                          &EVP_MD_CTX_free};
    if (!file || !context || EVP_DigestInit_ex(context.get(), EVP_sha256(), nullptr) != 1) {
        return std::nullopt;
    }
    std::vector<char> block(BlockSize);
    while (size != 0) {
        const auto count = static_cast<std::streamsize>(std::min<u64>(size, block.size()));
        if (!file.read(block.data(), count) ||
            EVP_DigestUpdate(context.get(), block.data(), static_cast<size_t>(count)) != 1) {
            return std::nullopt;
        }
        size -= static_cast<u64>(count);
    }
    std::array<unsigned char, EVP_MAX_MD_SIZE> digest{};
    unsigned int length = 0;
    if (EVP_DigestFinal_ex(context.get(), digest.data(), &length) != 1) {
        return std::nullopt;
    }
    return Hex(std::span{digest}.first(length));
}

/// 32 random bytes as 43 characters of base64url.
std::string NewKey() {
    std::array<unsigned char, 32> raw{};
    if (RAND_bytes(raw.data(), static_cast<int>(raw.size())) != 1) {
        throw std::runtime_error{"the system gave no random bytes"};
    }
    std::array<unsigned char, 45> text{};
    EVP_EncodeBlock(text.data(), raw.data(), static_cast<int>(raw.size()));
    std::string key{reinterpret_cast<const char*>(text.data()), 43};
    std::ranges::replace(key, '+', '-');
    std::ranges::replace(key, '/', '_');
    return key;
}

std::string Text(const json& object, const char* key, size_t limit = TextLimit) {
    const auto it = object.find(key);
    return it != object.end() && it->is_string() ? Clip(it->get<std::string>(), limit)
                                                 : std::string{};
}

u64 Number(const json& object, const char* key) {
    const auto it = object.find(key);
    return it != object.end() && it->is_number_unsigned() ? it->get<u64>() : 0;
}

bool IsReportId(std::string_view id) {
    const auto group = [](std::string_view text) {
        return std::ranges::all_of(
            text, [](char c) { return (c >= '0' && c <= '9') || (c >= 'A' && c <= 'Z'); });
    };
    return id.size() == 12 && id.starts_with("LR-") && id[7] == '-' && group(id.substr(3, 4)) &&
           group(id.substr(8, 4));
}

void Configure(httplib::Client& client) {
    client.set_connection_timeout(15s);
    client.set_read_timeout(60s);
    client.set_write_timeout(60s);
    client.set_follow_location(false);
    client.set_keep_alive(true);
    client.set_tcp_nodelay(true);
    client.set_payload_max_length(AnswerLimit);
    client.set_default_headers({{"User-Agent", fmt::format("Lichii/{}", Common::g_build_version)},
                                {"Accept", "application/json"}});
    Common::Net::ConfigureCaStore(client);
}

struct Reply {
    /// 0 when no answer arrived
    int status{};
    json body = json::object();
    /// The error code of the server's own errors, empty for those of a proxy before it
    std::string code;
    std::optional<std::chrono::seconds> retry_after;

    bool Ok() const {
        return status >= 200 && status < 300;
    }
};

Reply Read(const httplib::Result& result) {
    Reply reply;
    if (!result) {
        return reply;
    }
    reply.status = result->status;
    if (auto body = json::parse(result->body, nullptr, false); body.is_object()) {
        reply.body = std::move(body);
        if (const auto error = reply.body.find("error");
            error != reply.body.end() && error->is_object()) {
            reply.code = Text(*error, "code");
        }
    }
    if (const auto header = result->get_header_value("Retry-After"); !header.empty()) {
        const long seconds = std::strtol(header.c_str(), nullptr, 10);
        if (seconds > 0) {
            reply.retry_after = std::chrono::seconds{std::min(seconds, 24L * 60 * 60)};
        }
    }
    return reply;
}

s64 UnixSeconds(SystemClock::time_point time) {
    return std::chrono::duration_cast<std::chrono::seconds>(time.time_since_epoch()).count();
}

json BuildToJson(const Build& build) {
    return {{"tag", build.tag}, {"date", build.date}};
}

Build BuildFromJson(const json& build) {
    return build.is_object() ? Build{build.value("tag", ""), build.value("date", s64{})} : Build{};
}

/// Held while records are read, replaced or removed. Windows refuses to replace a file that is
/// open.
std::mutex record_files;

/// A report as its queue file keeps it. A sent one stays as the player's list of report IDs.
struct Entry {
    std::filesystem::path record;
    /// For an automatic report, a name that no file has
    std::filesystem::path zip;
    /// The ZIP's Summary, or all of an automatic report
    json summary;
    bool automatic{};
    /// The game's title for the player, which is not in an automatic report
    std::string title;
    std::string key;
    std::string id;
    u64 bytes{};
    std::string sha256;
    s64 queued{};
    s64 sent{};
    int refusals{};
    bool recreated{};
    bool resent{};
    bool cancelled{};
    Build build;
    // What is known about a sent report
    json outcome;
    s64 asked{};
    bool gone{};
    bool unseen{};
    std::optional<Build> still_happens;
    bool still_happens_told{};
    Build closed_in;
    // Kept in memory only
    bool failed{};
    /// A cancel that could not be saved removed the record, which must not come back.
    bool dropped{};
    int failures{};
    u64 delivered{};
    Clock::time_point due{};

    json ToJson() const {
        json out = {{"version", 1},     {"id", id},         {"key", key},   {"bytes", bytes},
                    {"sha256", sha256}, {"queued", queued}, {"sent", sent}, {"summary", summary}};
        if (automatic) {
            out["automatic"] = true;
            out["title"] = title;
        }
        out["build"] = BuildToJson(build);
        if (sent == 0) {
            const std::u8string path = zip.generic_u8string();
            out["zip"] = std::string{path.begin(), path.end()};
            out["refusals"] = refusals;
            out["recreated"] = recreated;
            out["resent"] = resent;
            return out;
        }
        out["outcome"] = outcome;
        out["asked"] = asked;
        out["gone"] = gone;
        out["unseen"] = unseen;
        if (still_happens) {
            out["still_happens"] = BuildToJson(*still_happens);
            out["still_happens_told"] = still_happens_told;
        }
        out["closed_in"] = BuildToJson(closed_in);
        return out;
    }

    /// With `record_files` held.
    static std::optional<Entry> Load(const std::filesystem::path& record) {
        std::ifstream file{record, std::ios::binary};
        const json data = json::parse(file, nullptr, false);
        if (!data.is_object() || data.value("version", 0) != 1) {
            return std::nullopt;
        }
        try {
            const std::string path = data.value("zip", "");
            Entry entry{.record = record,
                        .zip = std::u8string{path.begin(), path.end()},
                        .summary = data.at("summary"),
                        .automatic = data.value("automatic", false),
                        .title = data.value("title", ""),
                        .key = data.at("key").get<std::string>(),
                        .id = data.at("id").get<std::string>(),
                        .bytes = data.at("bytes").get<u64>(),
                        .sha256 = data.at("sha256").get<std::string>(),
                        .queued = data.at("queued").get<s64>(),
                        .sent = data.at("sent").get<s64>(),
                        .refusals = data.value("refusals", 0),
                        .recreated = data.value("recreated", false),
                        .resent = data.value("resent", false),
                        .build = BuildFromJson(data.value("build", json{})),
                        .outcome = data.value("outcome", json{}),
                        .asked = data.value("asked", s64{}),
                        .gone = data.value("gone", false),
                        .unseen = data.value("unseen", false),
                        .still_happens_told = data.value("still_happens_told", false),
                        .closed_in = BuildFromJson(data.value("closed_in", json{}))};
            if (const auto said = data.find("still_happens"); said != data.end()) {
                entry.still_happens = BuildFromJson(*said);
            }
            std::error_code error;
            entry.cancelled = std::filesystem::exists(entry.CancelMark(), error);
            if (!entry.id.empty() && !IsReportId(entry.id)) {
                return std::nullopt;
            }
            return entry;
        } catch (const json::exception&) {
            return std::nullopt;
        }
    }

    /// An empty file that says the player cancelled this report. It is a file of its own so that
    /// Cancel can keep it at once while the thread still writes the record.
    std::filesystem::path CancelMark() const {
        auto mark = record;
        mark += ".cancelled";
        return mark;
    }

    void RemoveRecord() const {
        std::scoped_lock lock{record_files};
        std::error_code error;
        std::filesystem::remove(record, error);
        std::filesystem::remove(CancelMark(), error);
    }

    bool Save() const {
        if (dropped) {
            return false;
        }
        auto partial = record;
        partial += ".partial";
        std::scoped_lock lock{record_files};
        {
            std::ofstream file{partial, std::ios::binary | std::ios::trunc};
            file << ToJson().dump(2, ' ', false, json::error_handler_t::replace);
            file.close();
            if (!file) {
                return false;
            }
        }
        std::error_code error;
        std::filesystem::rename(partial, record, error);
        return !error;
    }
};

std::vector<Entry> LoadEntries(const std::filesystem::path& directory) {
    std::vector<Entry> entries;
    std::error_code error;
    std::scoped_lock lock{record_files};
    for (const auto& item : std::filesystem::directory_iterator{directory, error}) {
        if (item.path().extension() == ".json") {
            if (auto entry = Entry::Load(item.path())) {
                entries.push_back(std::move(*entry));
            }
        }
    }
    return entries;
}

} // namespace

std::string Clip(std::string text, size_t limit) {
    size_t characters = 0;
    for (size_t i = 0; i < text.size(); ++i) {
        if ((static_cast<unsigned char>(text[i]) & 0xC0) != 0x80 && ++characters > limit) {
            text.resize(i);
            break;
        }
    }
    return text;
}

std::string_view Channel() {
    const std::string_view tag{Common::g_build_release_tag};
    // An unpublished build has a build number too (tools/ci/build_label.py).
    if (std::string_view{Common::g_build_label}.starts_with("Test build")) {
        return "dev";
    }
    return tag == "nightly" ? "nightly" : tag.starts_with("build-") ? "stable" : "dev";
}

std::string_view HostOs() {
#if defined(_WIN32)
    return "windows";
#elif defined(__APPLE__)
    return "macos";
#elif defined(__ANDROID__)
    return "android";
#else
    return "linux";
#endif
}

std::string_view HostArch() {
#if defined(__aarch64__) || defined(_M_ARM64)
    return "arm64";
#elif defined(__riscv)
    return "riscv64";
#elif defined(__loongarch64)
    return "loongarch64";
#else
    return "x86_64";
#endif
}

std::string PublishedBuildTag() {
    const std::string_view channel = Channel();
    return channel == "stable" ? std::string{Common::g_build_release_tag}
           : channel == "nightly"
               ? fmt::format("nightly-{}", std::string_view{Common::g_scm_rev}.substr(0, 10))
               : std::string{};
}

std::string CheckedServer(std::string_view url) {
    while (url.ends_with('/')) {
        url.remove_suffix(1);
    }
    std::string_view host;
    if (url.starts_with("https://")) {
        host = url.substr(8);
    } else if (url.starts_with("http://")) {
        host = url.substr(7);
        if (host != "127.0.0.1" && !host.starts_with("127.0.0.1:")) {
            return {};
        }
    }
    const bool valid = !host.empty() && std::ranges::all_of(host, [](char c) {
        return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
               c == '.' || c == '-' || c == ':';
    });
    return valid ? std::string{url} : std::string{};
}

std::string BuiltInServer() {
    return CheckedServer(Common::g_build_bug_report_url);
}

ServerStatus AskServer(const std::string& server) {
    httplib::Client client{server};
    Configure(client);
    client.set_connection_timeout(5s);
    client.set_max_timeout(5s);
    const Reply reply = Read(client.Get("/v1/status"));
    ServerStatus status;
    const auto accepting = reply.body.find("accepting");
    const u64 max_bytes = Number(reply.body, "max_bytes");
    if (!reply.Ok() || accepting == reply.body.end() || !accepting->is_boolean() ||
        max_bytes == 0) {
        return status;
    }
    status.answered = true;
    status.accepting = accepting->get<bool>();
    status.max_bytes = max_bytes;
    status.message = Text(reply.body, "message");
    return status;
}

json Summary(const json& bundle) {
    const json none = json::object();
    const auto object = [&](const char* key) -> const json& {
        const auto it = bundle.find(key);
        return it != bundle.end() && it->is_object() ? *it : none;
    };
    const json& build = object("build");
    json out = {
        {"schema", 1},
        {"kind", "manual"},
        {"created_at", Text(bundle, "created")},
        {"description", Text(bundle, "description", DescriptionLimit)},
        {"build",
         {{"tag", Text(build, "tag")}, {"commit", Text(build, "scm_rev")}, {"channel", Channel()}}},
        {"platform",
         {{"os", HostOs()}, {"os_version", Text(object("system"), "os")}, {"arch", HostArch()}}},
        {"game", nullptr},
        {"gpu", nullptr},
        {"state", Text(bundle, "state")},
    };
    if (const json& game = object("game"); !game.empty()) {
        out["game"] = {{"program_id", Text(game, "program_id")},
                       {"version", Text(game, "version")},
                       {"title", Text(game, "title")},
                       {"switch2", game.value("switch2", false)}};
    }
    if (const json& gpu = object("gpu"); !gpu.empty()) {
        out["gpu"] = {{"name", Text(gpu, "device")},
                      {"driver", Text(gpu, "driver")},
                      {"api", Text(gpu, "api")}};
    }
    return out;
}

std::filesystem::path DefaultQueueDirectory() {
    return Common::FS::GetEdenPath(Common::FS::EdenPath::EdenDir) / "bug-reports";
}

News SentReport::Tell(const Player& player) const {
    if (gone) {
        return {.kind = SystemClock::now() - sent > KeptOnServer ? News::Kind::Expired
                                                                 : News::Kind::Deleted};
    }
    if (still_happens) {
        return {.kind = News::Kind::StillHappens,
                .build = *still_happens,
                .answer = outcome ? outcome->answer : std::string{}};
    }
    return outcome ? BugReports::Tell(*outcome, player) : News{};
}

bool SentReport::CanStillHappen(const Player& player) const {
    return Tell(player).kind == News::Kind::FixInstalled;
}

namespace {

SentReport ToSentReport(const Entry& entry) {
    const auto part = entry.summary.find("game");
    const json game = part != entry.summary.end() && part->is_object() ? *part : json::object();
    return {.id = entry.id,
            .game = entry.automatic ? entry.title : Text(game, "title"),
            .program_id = Text(game, "program_id"),
            .sent = SystemClock::time_point{std::chrono::seconds{entry.sent}},
            .build = entry.build,
            .description = entry.automatic ? std::string{}
                                           : Text(entry.summary, "description", DescriptionLimit),
            .automatic = entry.automatic ? entry.summary : json{},
            .outcome = ReadOutcome(entry.outcome),
            .asked = SystemClock::time_point{std::chrono::seconds{entry.asked}},
            .gone = entry.gone,
            .unseen = entry.unseen,
            .still_happens = entry.still_happens,
            .still_happens_told = entry.still_happens_told,
            .closed_in = entry.closed_in};
}

/// Held to change the record of a sent report, which the interface and both threads do.
std::mutex sent_records;

/// Calls `change` for every sent report, or for one, and saves those for which it returns true.
template <typename Change>
void ChangeSent(const std::filesystem::path& directory, std::string_view id, Change change) {
    std::scoped_lock lock{sent_records};
    for (Entry& entry : LoadEntries(directory)) {
        if (entry.sent != 0 && (id.empty() || entry.id == id) && change(entry) && !entry.Save()) {
            LOG_ERROR(Frontend, "Bug report {}: its record could not be saved", entry.id);
        }
    }
}

std::optional<Entry> FindSent(const std::filesystem::path& directory, const std::string& id) {
    auto entries = LoadEntries(directory);
    const auto entry = std::ranges::find_if(
        entries, [&](const Entry& other) { return other.sent != 0 && other.id == id; });
    return entry == entries.end() ? std::nullopt : std::optional{std::move(*entry)};
}

} // namespace

std::vector<SentReport> SentReports(const std::filesystem::path& directory) {
    std::vector<SentReport> reports;
    for (const Entry& entry : LoadEntries(directory)) {
        if (entry.sent != 0) {
            reports.push_back(ToSentReport(entry));
        }
    }
    std::ranges::sort(reports, std::ranges::greater{}, &SentReport::sent);
    return reports;
}

void MarkSeen(const std::filesystem::path& directory) {
    ChangeSent(directory, {}, [](Entry& entry) { return std::exchange(entry.unseen, false); });
}

std::vector<SentReport> FixedReports(const std::filesystem::path& directory, const Player& player) {
    auto reports = SentReports(directory);
    if (player.running.tag.empty() ||
        std::ranges::find(reports, player.running, &SentReport::closed_in) != reports.end()) {
        return {};
    }
    std::erase_if(reports, [&](const SentReport& report) {
        // The fix didn't come with an update, or the player was told before.
        return report.Tell(player).kind != News::Kind::FixInstalled ||
               report.outcome->IsFixedIn(report.build) ||
               report.outcome->IsFixedIn(report.closed_in);
    });
    return reports;
}

void CloseFixed(const std::filesystem::path& directory, const Player& player) {
    ChangeSent(directory, {}, [&](Entry& entry) {
        const auto kind = ToSentReport(entry).Tell(player).kind;
        if (kind != News::Kind::FixInstalled && kind != News::Kind::StillHappens) {
            return false;
        }
        entry.closed_in = player.running;
        return true;
    });
}

std::vector<SentReport> FixesIn(std::vector<SentReport> reports, const Build& release,
                                const Player& player) {
    std::erase_if(reports, [&](const SentReport& report) {
        return report.gone || report.still_happens || !report.outcome ||
               !report.outcome->IsFixedIn(release) || report.outcome->IsFixedIn(player.running);
    });
    return reports;
}

bool DeleteSentReport(const std::string& server, const std::filesystem::path& directory,
                      const std::string& id) {
    const auto entry = FindSent(directory, id);
    if (!entry) {
        // Without its key, the server's copy can't be deleted.
        return false;
    }
    httplib::Client client{server};
    Configure(client);
    client.set_connection_timeout(5s);
    client.set_max_timeout(10s);
    const Reply reply = Read(
        client.Delete("/v1/reports/" + id,
                      httplib::Headers{{"Authorization", "Bearer " + entry->key}}));
    // An expired report is gone too.
    if (!reply.Ok() && reply.code != "not_found") {
        return false;
    }
    std::scoped_lock lock{sent_records};
    entry->RemoveRecord();
    return true;
}

void ForgetSentReport(const std::filesystem::path& directory, const std::string& id) {
    std::scoped_lock lock{sent_records};
    if (const auto entry = FindSent(directory, id)) {
        entry->RemoveRecord();
    }
}

class Queue::Worker {
public:
    Worker(Options options_, Listener listener_)
        : options{std::move(options_)}, listener{std::move(listener_)} {
        std::error_code error;
        std::filesystem::create_directories(options.directory, error);
        for (Entry& entry : LoadEntries(options.directory)) {
            if (entry.sent != 0) {
                continue;
            }
            entry.cancelled |= entry.automatic && !options.automatic;
            if (entry.cancelled && entry.id.empty()) {
                entry.RemoveRecord();
                continue;
            }
            entries.push_back(std::make_shared<Entry>(std::move(entry)));
        }
    }

    void Add(const std::filesystem::path& zip, json summary) {
        auto entry = std::make_shared<Entry>();
        entry->record = options.directory / zip.stem();
        entry->record += ".json";
        entry->zip = zip;
        entry->key = NewKey();
        entry->queued = UnixSeconds(SystemClock::now());
        std::error_code error;
        entry->bytes = std::filesystem::file_size(zip, error);
        auto hash = error ? std::nullopt : HashFile(zip, 0, entry->bytes);
        if (!hash) {
            throw std::runtime_error{"the report's ZIP can't be read"};
        }
        entry->sha256 = std::move(*hash);
        entry->build = RunningBuild();
        summary["file"] = {{"format", "lichii-bug-bundle"},
                           {"format_version", 1},
                           {"bytes", entry->bytes},
                           {"sha256", entry->sha256}};
        entry->summary = std::move(summary);
        std::filesystem::remove(entry->CancelMark(), error);
        if (!entry->Save()) {
            throw std::runtime_error{"the report can't be added to the list of reports to send"};
        }
        std::scoped_lock lock{mutex};
        std::erase_if(entries, [&](const auto& other) { return other->zip == zip; });
        entries.push_back(std::move(entry));
        changed.notify_all();
    }

    bool WasReported(const AutomaticReport& report) const {
        return std::ranges::any_of(LoadEntries(options.directory), [&](const Entry& other) {
            return other.automatic &&
                   other.summary.value("day", "") == report.body.value("day", "") &&
                   SameFailure(other.summary, report.body);
        });
    }

    std::filesystem::path AddAutomatic(AutomaticReport report) {
        auto entry = std::make_shared<Entry>();
        entry->automatic = true;
        entry->title = std::move(report.title);
        entry->summary = std::move(report.body);
        // The report of a crash can be from the build before an update.
        const auto made_in = entry->summary.find("build");
        entry->build = RunningBuild();
        if (made_in != entry->summary.end() && made_in->is_object() &&
            Text(*made_in, "tag") != entry->build.tag) {
            entry->build = {.tag = Text(*made_in, "tag")};
        }
        entry->key = NewKey();
        // A part of its own for the name. The key stays secret.
        entry->zip = options.directory / ("auto-" + NewKey().substr(0, 16));
        entry->record = entry->zip;
        entry->record += ".json";
        entry->queued = UnixSeconds(SystemClock::now());
        if (!entry->Save()) {
            throw std::runtime_error{"the report can't be added to the list of reports to send"};
        }
        auto zip = entry->zip;
        std::scoped_lock lock{mutex};
        entries.push_back(std::move(entry));
        changed.notify_all();
        return zip;
    }

    void CancelAutomatic() {
        std::vector<std::filesystem::path> open;
        {
            std::scoped_lock lock{mutex};
            for (const auto& entry : entries) {
                if (entry->automatic) {
                    open.push_back(entry->zip);
                }
            }
        }
        for (const auto& zip : open) {
            Cancel(zip);
        }
    }

    void Retry(const std::filesystem::path& zip) {
        std::scoped_lock lock{mutex};
        const auto entry = Find(zip);
        if (!entry || !entry->failed) {
            return;
        }
        Renew(*entry);
        entry->queued = UnixSeconds(SystemClock::now());
        entry->recreated = entry->resent = entry->failed = false;
        entry->refusals = entry->failures = 0;
        entry->due = {};
        entry->Save();
        changed.notify_all();
    }

    void Cancel(const std::filesystem::path& zip) {
        {
            std::scoped_lock lock{mutex};
            const auto entry = Find(zip);
            // Finish sets `sent` under the same lock: a report is either sent or cancelled.
            if (!entry || entry->sent != 0) {
                return;
            }
            // Lichii may close before the thread gets to it. Without room for the mark, the record
            // goes, so that nothing is left to send at the next start.
            if (!std::ofstream{entry->CancelMark(), std::ios::binary}) {
                LOG_ERROR(Frontend, "Bug report {}: the cancel could not be saved", entry->id);
                entry->dropped = true;
                entry->RemoveRecord();
            }
            // An automatic report that is on its way arrives whole, so its answer has to be seen: it
            // has the ID to delete it with.
            if (current == entry && !entry->automatic) {
                interrupt = true;
                if (client) {
                    client->stop();
                }
            }
            cancels.push_back(entry);
            changed.notify_all();
        }
    }

    void Stop() {
        std::scoped_lock lock{mutex};
        stopping = true;
        if (client) {
            client->stop();
        }
        changed.notify_all();
    }

    /// Whether the thread ended in time.
    bool WaitEnded(std::chrono::milliseconds limit) {
        std::unique_lock lock{mutex};
        return changed.wait_for(lock, limit, [this] { return ended; });
    }

    /// Returns once no listener call runs or can start.
    void DropListener() {
        std::scoped_lock lock{listener_mutex};
        listener = nullptr;
    }

    void Run() {
        Common::SetCurrentThreadName("BugReportUpload");
        Common::SetCurrentThreadPriority(Common::ThreadPriority::Low);
        std::unique_lock lock{mutex};
        while (!stopping) {
            for (const auto& entry : std::exchange(cancels, {})) {
                entry->cancelled = true;
                entry->due = {};
                entry->failures = 0;
                if (entry->failed || entry->id.empty()) {
                    Forget(entry);
                }
                Tell({.zip = entry->zip, .state = Update::State::Cancelled});
            }
            std::shared_ptr<Entry> next;
            for (const auto& entry : entries) {
                if (!entry->failed && (!next || entry->due < next->due)) {
                    next = entry;
                }
            }
            if (!next) {
                changed.wait(lock);
                continue;
            }
            if (next->due > Clock::now()) {
                changed.wait_until(lock, next->due);
                continue;
            }
            current = next;
            interrupt = false;
            lock.unlock();
            try {
                Send(next);
            } catch (const std::exception& failure) {
                LOG_ERROR(Frontend, "Bug report upload: {}", failure.what());
                Later(*next, {});
            }
            lock.lock();
            current.reset();
        }
        ended = true;
        changed.notify_all();
    }

private:
    struct Upload {
        u64 part_bytes{};
        u64 part_count{};
        std::set<u64> received;
    };

    std::shared_ptr<Entry> Find(const std::filesystem::path& zip) {
        const auto it =
            std::ranges::find(entries, zip, [](const auto& entry) { return entry->zip; });
        return it == entries.end() ? nullptr : *it;
    }

    void Forget(const std::shared_ptr<Entry>& entry) {
        std::erase(entries, entry);
        entry->RemoveRecord();
    }

    /// Saves the record, but never while Cancel removes it.
    void Keep(const Entry& entry) {
        std::scoped_lock lock{mutex};
        entry.Save();
    }

    static void Renew(Entry& entry) {
        entry.key = NewKey();
        entry.id.clear();
        entry.delivered = 0;
    }

    void Tell(const Update& update) {
        std::scoped_lock lock{listener_mutex};
        if (listener) {
            listener(update);
        }
    }

    void TellSending(const Entry& entry) {
        if (entry.failures < QuietFailures) {
            Tell({.zip = entry.zip,
                  .state = Update::State::Sending,
                  .id = entry.id,
                  .sent = entry.delivered,
                  .bytes = entry.bytes});
        }
    }

    /// Whether the player cancelled the report and Run has yet to see it (mutex held).
    bool IsCancelPending(const std::shared_ptr<Entry>& entry) const {
        return std::ranges::find(cancels, entry) != cancels.end();
    }

    bool Interrupted() {
        std::scoped_lock lock{mutex};
        return stopping || interrupt;
    }

    void Later(Entry& entry, const Reply& reply,
               std::optional<std::chrono::milliseconds> wait = {}) {
        if (Interrupted()) {
            return;
        }
        if (!wait && reply.retry_after) {
            wait = *reply.retry_after;
        }
        if (!wait) {
            const int factor = std::min(1 << std::min(entry.failures, 10), MaxBackoffFactor);
            std::uniform_real_distribution<double> jitter{0.8, 1.2};
            wait = std::chrono::milliseconds{static_cast<s64>(
                static_cast<double>(options.first_retry.count() * factor) * jitter(random))};
        }
        ++entry.failures;
        entry.due = Clock::now() + *wait;
        LOG_WARNING(Frontend, "Bug report {}: status {} {}, trying again in {} ms", entry.id,
                    reply.status, reply.code, wait->count());
        if (!entry.cancelled &&
            (entry.automatic || entry.failures >= QuietFailures || *wait >= QuietWait)) {
            Tell({.zip = entry.zip,
                  .state = Update::State::Waiting,
                  .problem = reply.status == 0 ? Update::Problem::Offline : Update::Problem::Busy,
                  .id = entry.id,
                  .sent = entry.delivered,
                  .bytes = entry.bytes});
        }
    }

    void Fail(const std::shared_ptr<Entry>& entry, Update::Problem problem, u64 max_bytes = 0) {
        {
            std::scoped_lock lock{mutex};
            if (IsCancelPending(entry)) {
                return;
            }
            entry->failed = true;
            entry->RemoveRecord();
        }
        LOG_ERROR(Frontend, "Bug report {} was not sent, reason {}", entry->id,
                  static_cast<int>(problem));
        Tell({.zip = entry->zip,
              .state = Update::State::Failed,
              .problem = problem,
              .id = entry->id,
              .bytes = entry->bytes,
              .max_bytes = max_bytes});
    }

    void Finish(const std::shared_ptr<Entry>& entry) {
        {
            std::scoped_lock lock{mutex};
            if (IsCancelPending(entry)) {
                return;
            }
            entry->sent = UnixSeconds(SystemClock::now());
        }
        const bool saved = entry->Save();
        LOG_INFO(Frontend, "Bug report {} sent, {} bytes", entry->id, entry->bytes);
        std::error_code error;
        if (saved) {
            std::filesystem::remove(entry->zip, error);
        }
        {
            std::scoped_lock lock{mutex};
            std::erase(entries, entry);
        }
        {
            std::scoped_lock lock{sent_records};
            auto sent = LoadEntries(options.directory);
            std::erase_if(sent, [](const Entry& other) { return other.sent == 0; });
            std::ranges::sort(sent, std::ranges::greater{}, &Entry::sent);
            for (size_t i = KeptSentReports; i < sent.size(); ++i) {
                sent[i].RemoveRecord();
            }
        }
        Tell({.zip = entry->zip,
              .state = Update::State::Sent,
              .id = entry->id,
              .sent = entry->bytes,
              .bytes = entry->bytes});
    }

    /// What to do after an answer no step handles itself. True to go on, with a new report when the
    /// ID is empty.
    bool Handle(const std::shared_ptr<Entry>& entry, const Reply& reply) {
        if (Interrupted()) {
            return false;
        }
        const int status = reply.status;
        if (status == 404 || reply.code == "key_reused") {
            if (entry->recreated) {
                Fail(entry, Update::Problem::Refused);
                return false;
            }
            Renew(*entry);
            entry->recreated = true;
            Keep(*entry);
            return true;
        }
        if (status == 403) {
            if (++entry->refusals > 3) {
                Fail(entry, Update::Problem::Refused);
            } else {
                Keep(*entry);
                Later(*entry, reply, 1h);
            }
            return false;
        }
        if (status == 413) {
            const auto error = reply.body.find("error");
            Fail(entry, Update::Problem::TooLarge,
                 error != reply.body.end() && error->is_object() ? Number(*error, "max_bytes") : 0);
            return false;
        }
        if (status >= 400 && status < 500 && status != 408 && status != 425 && status != 429) {
            Fail(entry, Update::Problem::Refused);
            return false;
        }
        Later(*entry, reply);
        return false;
    }

    static std::optional<Upload> ReadUpload(const Entry& entry, const json& body) {
        Upload upload{.part_bytes = Number(body, "part_bytes"),
                      .part_count = Number(body, "part_count")};
        if (upload.part_bytes == 0 || upload.part_bytes > MaxPartBytes ||
            upload.part_count != (entry.bytes + upload.part_bytes - 1) / upload.part_bytes ||
            upload.part_count > MaxParts) {
            return std::nullopt;
        }
        if (const auto received = body.find("received_parts");
            received != body.end() && received->is_array()) {
            for (const auto& part : *received) {
                if (part.is_number_unsigned() && part.get<u64>() < upload.part_count) {
                    upload.received.insert(part.get<u64>());
                }
            }
        }
        return upload;
    }

    static u64 PartSize(const Entry& entry, const Upload& upload, u64 index) {
        return std::min(upload.part_bytes, entry.bytes - index * upload.part_bytes);
    }

    static u64 Delivered(const Entry& entry, const Upload& upload) {
        u64 total = 0;
        for (const u64 index : upload.received) {
            total += PartSize(entry, upload, index);
        }
        return total;
    }

    Reply PutPart(httplib::Client& http, Entry& entry, const Upload& upload, u64 index,
                  const std::string& path, const httplib::Headers& headers, bool& unreadable) {
        const u64 offset = index * upload.part_bytes;
        const u64 size = PartSize(entry, upload, index);
        const auto hash = HashFile(entry.zip, offset, size);
        std::ifstream file{entry.zip, std::ios::binary};
        if (!hash || !file) {
            unreadable = true;
            return {};
        }
        auto part_headers = headers;
        part_headers.emplace("X-Part-SHA256", *hash);
        const u64 before = Delivered(entry, upload);
        std::vector<char> block(BlockSize);
        auto told = Clock::now();
        return Read(http.Put(
            fmt::format("{}/parts/{}", path, index), part_headers, static_cast<size_t>(size),
            [&](size_t at, size_t length, httplib::DataSink& sink) {
                if (Interrupted()) {
                    return false;
                }
                const size_t count = std::min(length, block.size());
                file.seekg(static_cast<std::streamoff>(offset + at));
                if (!file.read(block.data(), static_cast<std::streamsize>(count))) {
                    unreadable = true;
                    return false;
                }
                if (!sink.write(block.data(), count)) {
                    return false;
                }
                if (const auto now = Clock::now(); now - told >= ProgressInterval) {
                    told = now;
                    entry.delivered = before + at + count;
                    TellSending(entry);
                }
                return true;
            },
            "application/octet-stream"));
    }

    void SendAutomatic(httplib::Client& http, const std::shared_ptr<Entry>& entry, bool expired) {
        if (expired) {
            Fail(entry, Update::Problem::Expired);
            return;
        }
        TellSending(*entry);
        for (;;) {
            {
                std::scoped_lock lock{mutex};
                if (stopping || IsCancelPending(entry)) {
                    return;
                }
            }
            const Reply reply = Read(http.Post(
                "/v1/auto-reports", httplib::Headers{{"Authorization", "Bearer " + entry->key}},
                entry->summary.dump(-1, ' ', false, json::error_handler_t::replace),
                "application/json"));
            const std::string id = Text(reply.body, "id");
            if (reply.Ok() && IsReportId(id)) {
                entry->id = id;
                Keep(*entry);
                Finish(entry);
                return;
            }
            if (reply.Ok()) {
                Later(*entry, reply);
                return;
            }
            if (!Handle(entry, reply)) {
                return;
            }
        }
    }

    void Send(const std::shared_ptr<Entry>& entry) {
        httplib::Client http{options.server};
        Configure(http);
        {
            std::scoped_lock lock{mutex};
            if (stopping || interrupt) {
                return;
            }
            client = &http;
        }
        const struct ClientGuard {
            Worker& worker;
            ~ClientGuard() {
                std::scoped_lock lock{worker.mutex};
                worker.client = nullptr;
            }
        } guard{*this};

        const auto expired = [&] {
            return SystemClock::now() -
                       SystemClock::time_point{std::chrono::seconds{entry->queued}} >
                   GiveUpAfter;
        };
        const auto headers = [&] {
            return httplib::Headers{{"Authorization", "Bearer " + entry->key}};
        };
        const auto path = [&] { return "/v1/reports/" + entry->id; };

        if (entry->cancelled) {
            const Reply reply = Read(http.Delete(path(), headers()));
            if (Interrupted()) {
                return;
            }
            if (reply.Ok() || reply.status == 404 || expired()) {
                std::scoped_lock lock{mutex};
                Forget(entry);
            } else if (reply.status == 403) {
                Later(*entry, reply, 1h);
            } else {
                Later(*entry, reply);
            }
            return;
        }
        if (entry->automatic) {
            SendAutomatic(http, entry, expired());
            return;
        }
        std::error_code error;
        if (std::filesystem::file_size(entry->zip, error) != entry->bytes || error) {
            // Another Lichii that runs on the same data may have sent it.
            const auto now = [&] {
                std::scoped_lock lock{record_files};
                return Entry::Load(entry->record);
            }();
            if (now && now->sent != 0) {
                std::scoped_lock lock{mutex};
                std::erase(entries, entry);
                return;
            }
            Fail(entry, Update::Problem::FileGone);
            return;
        }
        if (expired()) {
            Fail(entry, Update::Problem::Expired);
            return;
        }

        std::optional<Upload> upload;
        int mismatches = 0;
        int surprises = 0;
        TellSending(*entry);
        for (;;) {
            if (Interrupted()) {
                return;
            }
            if (!upload) {
                const bool create = entry->id.empty();
                const Reply reply =
                    create ? Read(http.Post("/v1/reports", headers(),
                                            entry->summary.dump(-1, ' ', false,
                                                                json::error_handler_t::replace),
                                            "application/json"))
                           : Read(http.Get(path(), headers()));
                if (!reply.Ok()) {
                    if (!Handle(entry, reply)) {
                        return;
                    }
                    continue;
                }
                const std::string id = Text(reply.body, "id");
                const std::string state = Text(reply.body, "state");
                if (!IsReportId(id) || (!create && id != entry->id)) {
                    Later(*entry, reply);
                    return;
                }
                if (create) {
                    entry->id = id;
                    Keep(*entry);
                }
                if (state == "received") {
                    Finish(entry);
                    return;
                }
                if (state == "rejected") {
                    Fail(entry, Update::Problem::Refused);
                    return;
                }
                upload = ReadUpload(*entry, reply.body);
                if (!upload || ++surprises > 3) {
                    Later(*entry, reply);
                    return;
                }
            }

            u64 index = 0;
            while (upload->received.contains(index)) {
                ++index;
            }
            entry->delivered = Delivered(*entry, *upload);
            TellSending(*entry);
            if (index < upload->part_count) {
                bool unreadable = false;
                const Reply reply =
                    PutPart(http, *entry, *upload, index, path(), headers(), unreadable);
                if (reply.Ok()) {
                    upload->received.insert(index);
                    entry->failures = 0;
                    mismatches = 0;
                } else if (unreadable) {
                    Fail(entry, Update::Problem::FileGone);
                    return;
                } else if (reply.code == "already_complete") {
                    upload.reset();
                } else if (reply.code == "part_mismatch") {
                    if (++mismatches >= 3) {
                        Fail(entry, Update::Problem::Refused);
                        return;
                    }
                } else {
                    upload.reset();
                    if (!Handle(entry, reply)) {
                        return;
                    }
                }
                continue;
            }

            http.set_read_timeout(120s);
            const Reply reply =
                Read(http.Post(path() + "/complete", headers(), "", "application/json"));
            http.set_read_timeout(60s);
            if (reply.Ok() && Text(reply.body, "state") == "received") {
                Finish(entry);
                return;
            }
            upload.reset();
            if (reply.code == "parts_missing") {
                continue;
            }
            if (reply.code == "file_mismatch") {
                if (HashFile(entry->zip, 0, entry->bytes) != entry->sha256) {
                    Fail(entry, Update::Problem::FileGone);
                    return;
                }
                if (entry->resent) {
                    Fail(entry, Update::Problem::Refused);
                    return;
                }
                entry->resent = true;
                Keep(*entry);
                continue;
            }
            if (!Handle(entry, reply)) {
                return;
            }
        }
    }

    const Options options;
    std::mutex listener_mutex;
    Listener listener;
    std::minstd_rand random{std::random_device{}()};

    std::mutex mutex;
    std::condition_variable changed;
    std::vector<std::shared_ptr<Entry>> entries;
    std::vector<std::shared_ptr<Entry>> cancels;
    std::shared_ptr<Entry> current;
    httplib::Client* client{};
    bool interrupt{};
    bool stopping{};
    bool ended{};
};

Queue::Queue(Options options, Listener listener)
    : worker{std::make_shared<Worker>(std::move(options), std::move(listener))} {
    std::thread{[worker = worker] { worker->Run(); }}.detach();
}

Queue::~Queue() {
    worker->Stop();
    worker->DropListener();
    // A connection attempt can't be cut short, and nothing is lost by leaving it behind.
    void(worker->WaitEnded(2s));
}

void Queue::Add(const std::filesystem::path& zip, json summary) {
    worker->Add(zip, std::move(summary));
}

bool Queue::WasReported(const AutomaticReport& report) const {
    return worker->WasReported(report);
}

std::filesystem::path Queue::AddAutomatic(AutomaticReport report) {
    return worker->AddAutomatic(std::move(report));
}

void Queue::CancelAutomatic() {
    worker->CancelAutomatic();
}

void Queue::Retry(const std::filesystem::path& zip) {
    worker->Retry(zip);
}

void Queue::Cancel(const std::filesystem::path& zip) {
    worker->Cancel(zip);
}

class OutcomeWatch::Worker {
public:
    Worker(Options options_, Listener listener_)
        : options{std::move(options_)}, listener{std::move(listener_)}, player{options.player} {
        for (const Entry& entry : LoadEntries(options.directory)) {
            if (entry.sent != 0 && entry.still_happens && !entry.still_happens_told) {
                said.push_back(entry.id);
            }
        }
        FindDue(AskAgainAfter);
        ask_at = say_at = Clock::now() + options.start;
    }

    void SetNightly(bool nightly) {
        std::scoped_lock lock{mutex};
        player.nightly = nightly;
    }

    Player GetPlayer() const {
        std::scoped_lock lock{mutex};
        return player;
    }

    State GetState() const {
        std::scoped_lock lock{mutex};
        return {.asking = hurry, .offline = offline};
    }

    void AskNow() {
        std::scoped_lock lock{mutex};
        FindDue(offline ? 0s : std::chrono::seconds{AskAgainSoon});
        hurry = !due.empty() || !said.empty();
        ask_at = say_at = Clock::now();
        changed.notify_all();
    }

    void StillHappens(const std::string& id) {
        const Build build = GetPlayer().running;
        ChangeSent(options.directory, id, [&](Entry& entry) {
            entry.still_happens = build;
            entry.still_happens_told = false;
            return true;
        });
        std::scoped_lock lock{mutex};
        if (std::ranges::find(said, id) == said.end()) {
            said.push_back(id);
        }
        say_at = Clock::now();
        changed.notify_all();
    }

    void Stop() {
        std::scoped_lock lock{mutex};
        stopping = true;
        if (client) {
            client->stop();
        }
        changed.notify_all();
    }

    bool WaitEnded(std::chrono::milliseconds limit) {
        std::unique_lock lock{mutex};
        return changed.wait_for(lock, limit, [this] { return ended; });
    }

    void DropListener() {
        std::scoped_lock lock{listener_mutex};
        listener = nullptr;
    }

    void Run() {
        Common::SetCurrentThreadName("BugReportNews");
        Common::SetCurrentThreadPriority(Common::ThreadPriority::Low);
        std::unique_lock lock{mutex};
        while (!stopping) {
            const bool saying = !said.empty() && (due.empty() || say_at <= ask_at);
            if (!saying && due.empty()) {
                changed.wait(lock);
                continue;
            }
            if (const auto at = saying ? say_at : ask_at; at > Clock::now()) {
                changed.wait_until(lock, at);
                continue;
            }
            const std::string id = saying ? said.front() : due.back();
            lock.unlock();
            const bool answered = Ask(id, saying);
            lock.lock();
            if (stopping) {
                break;
            }
            offline = !answered;
            if (saying) {
                say_at = Clock::now() + (answered ? 0ms : options.retry);
            }
            if (answered) {
                std::erase(saying ? said : due, id);
                ask_at = Clock::now() + Pause();
            } else {
                // The other questions would fare no better.
                due.clear();
            }
            hurry &= answered && (!due.empty() || !said.empty());
            lock.unlock();
            {
                std::scoped_lock told{listener_mutex};
                if (listener) {
                    listener();
                }
            }
            lock.lock();
        }
        ended = true;
        changed.notify_all();
    }

private:
    /// The reports that were not asked about for so long, in random order.
    void FindDue(std::chrono::seconds age) {
        due.clear();
        const s64 now = UnixSeconds(SystemClock::now());
        for (const Entry& entry : LoadEntries(options.directory)) {
            if (entry.sent != 0 && !entry.gone &&
                (entry.asked > now || now - entry.asked >= age.count())) {
                due.push_back(entry.id);
            }
        }
        std::ranges::shuffle(due, random);
    }

    std::chrono::milliseconds Pause() {
        const auto pause = hurry ? options.short_pause : options.pause;
        return std::chrono::milliseconds{
            std::uniform_int_distribution<s64>{pause.count() / 2, pause.count() * 3 / 2}(random)};
    }

    /// Asks about one report, or tells that it still happens. False without a usable answer.
    bool Ask(const std::string& id, bool still_happens) {
        const auto entry = FindSent(options.directory, id);
        if (!entry || entry->gone) {
            return true;
        }
        httplib::Client http{options.server};
        Configure(http);
        http.set_keep_alive(false);
        http.set_connection_timeout(5s);
        http.set_max_timeout(10s);
        {
            std::scoped_lock lock{mutex};
            if (stopping) {
                return false;
            }
            client = &http;
        }
        const struct ClientGuard {
            Worker& worker;
            ~ClientGuard() {
                std::scoped_lock lock{worker.mutex};
                worker.client = nullptr;
            }
        } guard{*this};
        const std::string path = "/v1/reports/" + id;
        const httplib::Headers headers{{"Authorization", "Bearer " + entry->key}};
        Reply reply;
        if (still_happens && entry->still_happens) {
            reply = Read(http.Post(path + "/still-happens", headers,
                                   json{{"build", entry->still_happens->tag}}.dump(),
                                   "application/json"));
        }
        // A server that doesn't know the call, or not this build, still tells what it knows.
        if (!still_happens || reply.status == 404 || reply.status == 400) {
            reply = Read(http.Get(path, headers));
        }
        const bool gone = reply.status == 404 && reply.code == "not_found";
        if (!gone && (!reply.Ok() || Text(reply.body, "id") != id)) {
            return false;
        }
        const Player now = GetPlayer();
        ChangeSent(options.directory, id, [&](Entry& saved) {
            // The player said so while this question was on its way.
            if (!still_happens && saved.still_happens && !saved.still_happens_told) {
                return false;
            }
            const News before = ToSentReport(saved).Tell(now);
            saved.asked = UnixSeconds(SystemClock::now());
            saved.gone = gone;
            if (const auto outcome = reply.body.find("outcome");
                outcome != reply.body.end() && ReadOutcome(*outcome)) {
                saved.outcome = *outcome;
                saved.still_happens_told = true;
                if (ReadOutcome(*outcome)->status != Outcome::Status::NotFixed) {
                    saved.still_happens.reset();
                }
            }
            const News after = ToSentReport(saved).Tell(now);
            saved.unseen |= after != before && !gone && after.kind != News::Kind::StillHappens &&
                            (after.kind != News::Kind::Received || !after.answer.empty());
            return true;
        });
        return true;
    }

    const Options options;
    std::mutex listener_mutex;
    Listener listener;
    std::minstd_rand random{std::random_device{}()};

    mutable std::mutex mutex;
    std::condition_variable changed;
    Player player;
    std::vector<std::string> due;
    std::vector<std::string> said;
    Clock::time_point ask_at;
    Clock::time_point say_at;
    httplib::Client* client{};
    bool hurry{};
    bool offline{};
    bool stopping{};
    bool ended{};
};

OutcomeWatch::OutcomeWatch(Options options, Listener listener)
    : worker{std::make_shared<Worker>(std::move(options), std::move(listener))} {
    std::thread{[worker = worker] { worker->Run(); }}.detach();
}

OutcomeWatch::~OutcomeWatch() {
    worker->Stop();
    worker->DropListener();
    // As with the queue, a connection attempt can't be cut short.
    void(worker->WaitEnded(2s));
}

void OutcomeWatch::SetNightly(bool nightly) {
    worker->SetNightly(nightly);
}

Player OutcomeWatch::GetPlayer() const {
    return worker->GetPlayer();
}

OutcomeWatch::State OutcomeWatch::GetState() const {
    return worker->GetState();
}

void OutcomeWatch::AskNow() {
    worker->AskNow();
}

void OutcomeWatch::StillHappens(const std::string& id) {
    worker->StillHappens(id);
}

} // namespace BugReports
