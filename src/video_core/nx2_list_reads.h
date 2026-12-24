// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <compare>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"

// The GPU-written command list entries the split's front read itself (Nx2ListIndirect did not take
// them), by what their words fed and how the front got them. Part of the "list indirect" log.
namespace Tegra::Nx2ListIndirect {

/// How the front got the words of a list.
enum class ListReadPath : u32 {
    AtOnce,  ///< From a finished copy or guest memory
    Waited,  ///< The channel was suspended until the host GPU finished the copy
    Flushed, ///< After a drain and a flush
    Count,
};

struct ListReadKey {
    const char* engine; ///< A string literal
    u32 method;         ///< The method whose data the entry continues, 0 at a new command
    u32 due;            ///< The words that method was still due
    u32 words;

    friend bool operator==(const ListReadKey& a, const ListReadKey& b) {
        return (a <=> b) == 0;
    }
    friend std::strong_ordering operator<=>(const ListReadKey& a, const ListReadKey& b) {
        if (const int order = std::string_view{a.engine}.compare(b.engine); order != 0) {
            return order <=> 0;
        }
        if (const auto order = a.method <=> b.method; order != 0) {
            return order;
        }
        if (const auto order = a.due <=> b.due; order != 0) {
            return order;
        }
        return a.words <=> b.words;
    }
};

class ListReads {
public:
    /// An entry read `ns` after the front first came to it. `first_word` is the entry's first.
    void Note(const ListReadKey& key, ListReadPath path, u64 ns, u32 first_word) {
        Entry& entry = entries[key];
        ++entry.reads[static_cast<size_t>(path)];
        entry.ns[static_cast<size_t>(path)] += ns;
        entry.zero += first_word == 0 ? 1 : 0;
        entry.largest = (std::max)(entry.largest, first_word);
    }

    /// The `limit` most frequent kinds, then the rest as one, and starts over.
    [[nodiscard]] std::string Take(size_t limit) {
        std::vector<std::pair<ListReadKey, Entry>> sorted(entries.begin(), entries.end());
        entries.clear();
        std::ranges::stable_sort(sorted, [](const auto& a, const auto& b) {
            return a.second.Total() > b.second.Total();
        });
        std::string text;
        Entry rest;
        for (size_t i = 0; i < sorted.size(); ++i) {
            const auto& [key, entry] = sorted[i];
            if (i >= limit) {
                rest += entry;
                continue;
            }
            const std::string what =
                key.due == 0 ? fmt::format("{} commands", key.engine)
                             : fmt::format("{} {:#x} ({} of {} words due)", key.engine, key.method,
                                           key.words, key.due);
            text += fmt::format("{}{}: {}", text.empty() ? "" : " | ", what, Times(entry));
            if (key.due != 0) {
                text += fmt::format(", first word 0 in {}, at most {:#x}", entry.zero,
                                    entry.largest);
            }
        }
        if (rest.Total() != 0) {
            text += fmt::format(" | {} other kinds: {}", sorted.size() - limit, Times(rest));
        }
        return text.empty() ? "none" : text;
    }

private:
    static constexpr size_t NumPaths = static_cast<size_t>(ListReadPath::Count);

    struct Entry {
        std::array<u64, NumPaths> reads{};
        std::array<u64, NumPaths> ns{};
        u64 zero{};
        u32 largest{};

        [[nodiscard]] u64 Total() const {
            return reads[0] + reads[1] + reads[2];
        }
        Entry& operator+=(const Entry& other) {
            for (size_t i = 0; i < NumPaths; ++i) {
                reads[i] += other.reads[i];
                ns[i] += other.ns[i];
            }
            return *this;
        }
    };

    static std::string Times(const Entry& entry) {
        const auto ms = [&](ListReadPath path) {
            return static_cast<double>(entry.ns[static_cast<size_t>(path)]) / 1e6;
        };
        return fmt::format("{} at once ({:.1f} ms), {} waited for the copy ({:.1f} ms), {} after a "
                           "flush ({:.1f} ms)",
                           entry.reads[0], ms(ListReadPath::AtOnce), entry.reads[1],
                           ms(ListReadPath::Waited), entry.reads[2], ms(ListReadPath::Flushed));
    }

    std::map<ListReadKey, Entry> entries;
};

/// Times one channel's read of an entry from the first try to the one that got the words.
class ListReadTimer {
public:
    void Start(u64 address, u64 now) {
        if (start == 0 || address != entry) {
            entry = address;
            start = now;
            waited = false;
        }
    }
    void Suspended() {
        waited = start != 0;
    }
    void Cancel() {
        start = 0;
    }
    /// The time since Start and whether the channel was suspended; nothing if none is timed.
    [[nodiscard]] std::optional<std::pair<u64, bool>> Finish(u64 address, u64 now) {
        const u64 from = std::exchange(start, 0);
        if (from == 0 || address != entry) {
            return std::nullopt;
        }
        return std::pair{now - from, waited};
    }

private:
    u64 entry{};
    u64 start{};
    bool waited{};
};

} // namespace Tegra::Nx2ListIndirect
