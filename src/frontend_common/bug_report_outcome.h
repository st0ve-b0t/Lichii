// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <optional>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "common/common_types.h"

/// What happened to a sent bug report, as the report server tells it
/// (tools/bug-reports-server/UPLOAD-API.md) and as the player reads it.
namespace BugReports {

/// A build that players can download.
struct Build {
    /// build-780, or nightly-<the commit's first 10 digits>. Empty for any other build.
    std::string tag;
    /// Unix seconds, or 0 when it isn't known
    s64 date{};

    bool operator==(const Build&) const = default;
    bool IsNightly() const;
    /// 780 for build-780, 0 for a nightly
    u64 Number() const;
};

Build RunningBuild();

/// The date in a nightly's name, "Nightly · 24 Dec 2026 · 01:00 UTC", or 0.
s64 NightlyDate(std::string_view name);

struct Outcome {
    enum class Status { Received, InProgress, ShouldBeFixed, NotFixed, Closed };
    Status status{};
    /// Plain text from the maintainers, usually empty
    std::string answer;
    /// The first nightly and the first stable build with the fix
    std::optional<Build> nightly;
    std::optional<Build> stable;
    std::optional<Build> reopened_in;

    bool operator==(const Outcome&) const = default;
    bool IsFixedIn(const Build& build) const;
};

/// Reads the `outcome` of the server's answer. Nothing for a server that doesn't give one.
std::optional<Outcome> ReadOutcome(const nlohmann::json& outcome);

/// What the player reads about a sent report.
struct News {
    enum class Kind {
        /// Nothing is known yet.
        Sent,
        Received,
        InProgress,
        /// Fixed, and in no build of the player's channel yet
        FixComing,
        /// Fixed in `build`, which is newer than the running one
        FixOut,
        /// Fixed in `build`, and the running one has it
        FixInstalled,
        /// The player said that it still happens in `build`.
        StillHappens,
        /// It came back in `build`, whose tag may be empty.
        NotFixed,
        Answered,
        Closed,
        /// The server deleted it after its 90 days.
        Expired,
        /// It is gone from the server before that.
        Deleted,
    };
    Kind kind{};
    Build build;
    std::string answer;

    bool operator==(const News&) const = default;
};

/// The player's update channel and build decide which words fit.
struct Player {
    bool nightly{};
    Build running;
};

News Tell(const Outcome& outcome, const Player& player);

} // namespace BugReports
