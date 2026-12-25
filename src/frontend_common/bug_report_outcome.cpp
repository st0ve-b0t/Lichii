// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <cstdio>

#include "common/scm_rev.h"
#include "frontend_common/bug_report_outcome.h"
#include "frontend_common/bug_report_upload.h"

namespace BugReports {

namespace {

using nlohmann::json;

constexpr size_t AnswerCharacters = 280;

s64 UnixTime(int year, unsigned month, unsigned day, int hour, int minute, int second) {
    const std::chrono::year_month_day date{std::chrono::year{year}, std::chrono::month{month},
                                           std::chrono::day{day}};
    if (!date.ok()) {
        return 0;
    }
    return std::chrono::sys_seconds{std::chrono::sys_days{date}}.time_since_epoch().count() +
           hour * 3600 + minute * 60 + second;
}

std::string Text(const json& object, const char* key) {
    const auto it = object.find(key);
    return it != object.end() && it->is_string() ? it->get<std::string>() : std::string{};
}

std::optional<Build> ReadBuild(const json& outcome, const char* key) {
    const auto it = outcome.find(key);
    if (it == outcome.end() || !it->is_object()) {
        return std::nullopt;
    }
    Build build{.tag = Text(*it, "tag")};
    if (!build.IsNightly() && build.Number() == 0) {
        return std::nullopt;
    }
    int year{}, hour{}, minute{}, second{};
    unsigned month{}, day{};
    const std::string date = Text(*it, "date");
    if (std::sscanf(date.c_str(), "%4d-%2u-%2uT%2d:%2d:%2dZ", &year, &month, &day, &hour, &minute,
                    &second) == 6) {
        build.date = UnixTime(year, month, day, hour, minute, second);
    }
    return build;
}

} // namespace

bool Build::IsNightly() const {
    constexpr std::string_view prefix = "nightly-";
    return tag.size() == prefix.size() + 10 && tag.starts_with(prefix) &&
           std::all_of(tag.begin() + prefix.size(), tag.end(),
                       [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

u64 Build::Number() const {
    constexpr std::string_view prefix = "build-";
    if (!tag.starts_with(prefix)) {
        return 0;
    }
    u64 number = 0;
    const char* const end = tag.data() + tag.size();
    const auto [stop, error] = std::from_chars(tag.data() + prefix.size(), end, number);
    return error == std::errc{} && stop == end ? number : 0;
}

Build RunningBuild() {
    return {.tag = PublishedBuildTag(), .date = NightlyDate(Common::g_build_label)};
}

s64 NightlyDate(std::string_view name) {
    constexpr std::array<std::string_view, 12> months{"Jan", "Feb", "Mar", "Apr", "May", "Jun",
                                                      "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"};
    int year{}, hour{}, minute{};
    unsigned day{};
    std::array<char, 4> month{};
    std::string ascii{name};
    std::erase_if(ascii, [](char c) { return static_cast<unsigned char>(c) >= 0x80; });
    if (std::sscanf(ascii.c_str(), "Nightly %2u %3s %4d %2d:%2d UTC", &day, month.data(), &year,
                    &hour, &minute) != 5) {
        return 0;
    }
    const auto found = std::ranges::find(months, std::string_view{month.data()});
    return UnixTime(year, static_cast<unsigned>(found - months.begin()) + 1, day, hour, minute, 0);
}

bool Outcome::IsFixedIn(const Build& build) const {
    if (status != Status::ShouldBeFixed) {
        return false;
    }
    if (build.IsNightly()) {
        return nightly && (nightly->tag == build.tag ||
                           (nightly->date != 0 && build.date != 0 && build.date >= nightly->date));
    }
    return stable && build.Number() >= stable->Number();
}

std::optional<Outcome> ReadOutcome(const json& outcome) {
    if (!outcome.is_object()) {
        return std::nullopt;
    }
    const std::string status = Text(outcome, "status");
    if (status.empty()) {
        return std::nullopt;
    }
    using Status = Outcome::Status;
    return Outcome{.status = status == "in_progress"       ? Status::InProgress
                             : status == "should_be_fixed" ? Status::ShouldBeFixed
                             : status == "not_fixed"       ? Status::NotFixed
                             : status == "closed"          ? Status::Closed
                                                           : Status::Received,
                   .answer = Clip(Text(outcome, "answer"), AnswerCharacters),
                   .nightly = ReadBuild(outcome, "nightly"),
                   .stable = ReadBuild(outcome, "stable"),
                   .reopened_in = ReadBuild(outcome, "reopened_in")};
}

News Tell(const Outcome& outcome, const Player& player) {
    using Kind = News::Kind;
    News news{.answer = outcome.answer};
    switch (outcome.status) {
    case Outcome::Status::Received:
        news.kind = Kind::Received;
        break;
    case Outcome::Status::InProgress:
        news.kind = Kind::InProgress;
        break;
    case Outcome::Status::ShouldBeFixed: {
        const bool has_fix = outcome.IsFixedIn(player.running);
        const bool nightly = has_fix ? player.running.IsNightly() : player.nightly;
        const auto& build = nightly ? outcome.nightly : outcome.stable;
        news.kind = has_fix ? Kind::FixInstalled : build ? Kind::FixOut : Kind::FixComing;
        news.build = build.value_or(Build{});
        break;
    }
    case Outcome::Status::NotFixed:
        news.kind = Kind::NotFixed;
        if (outcome.reopened_in && outcome.reopened_in->IsNightly() == player.nightly) {
            news.build = *outcome.reopened_in;
        }
        break;
    case Outcome::Status::Closed:
        news.kind = outcome.answer.empty() ? Kind::Closed : Kind::Answered;
        break;
    }
    return news;
}

} // namespace BugReports
