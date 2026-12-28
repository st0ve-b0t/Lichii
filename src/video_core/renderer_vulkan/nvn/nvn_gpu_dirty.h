// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <iterator>
#include <utility>
#include <vector>

#include "common/common_types.h"

namespace Vulkan::Nvn {

/// What submissions in flight wrote to a pool. Each submission has its own sorted ranges, and those
/// that overlap or touch are one, so a write and a lookup are binary searches: a frame can end in
/// thousands of counter reports, each a range of its own.
class GpuDirtyRanges {
public:
    using Range = std::pair<u64, u64>;

    void Note(u64 begin, u64 end, u64 seq) {
        if (begin >= end) {
            return;
        }
        auto submission = std::ranges::find(submissions, seq, &Submission::seq);
        if (submission == submissions.end()) {
            submissions.push_back({seq, {}});
            submission = std::prev(submissions.end());
        }
        std::vector<Range>& ranges = submission->ranges;
        // Disjoint and sorted, so the ends are sorted too.
        const auto first = std::ranges::lower_bound(ranges, begin, {}, &Range::second);
        auto last = first;
        while (last != ranges.end() && last->first <= end) {
            begin = (std::min)(begin, last->first);
            end = (std::max)(end, last->second);
            ++last;
        }
        if (first == last) {
            ranges.insert(first, {begin, end});
            return;
        }
        *first = {begin, end};
        ranges.erase(std::next(first), last);
    }

    void Forget(u64 seq) {
        std::erase_if(submissions, [seq](const Submission& s) { return s.seq == seq; });
    }

    [[nodiscard]] bool Overlaps(u64 begin, u64 end) const {
        return std::ranges::any_of(submissions, [begin, end](const Submission& s) {
            const auto it = std::ranges::upper_bound(s.ranges, begin, {}, &Range::second);
            return it != s.ranges.end() && it->first < end;
        });
    }

    /// Appends the ranges of every submission; they can overlap.
    void AppendTo(std::vector<Range>& out) const {
        for (const Submission& s : submissions) {
            out.insert(out.end(), s.ranges.begin(), s.ranges.end());
        }
    }

    template <typename Func>
    void ForEach(u64 seq, Func&& func) const {
        for (const Submission& s : submissions) {
            if (s.seq == seq) {
                for (const auto& [begin, end] : s.ranges) {
                    func(begin, end);
                }
            }
        }
    }

private:
    struct Submission {
        u64 seq;
        std::vector<Range> ranges;
    };

    std::vector<Submission> submissions;
};

} // namespace Vulkan::Nvn
