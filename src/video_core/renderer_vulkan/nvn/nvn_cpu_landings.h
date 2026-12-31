// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

#include "common/common_types.h"

namespace Vulkan::Nvn {

/// Guest memory that the CPU writes once a submission has completed. A later submission must not
/// have the GPU land in it before that, or the older bytes would end up on top. Ranges are offsets
/// in guest memory's backing, so addresses that share memory are the same here.
class CpuLandings {
public:
    using Range = std::pair<u64, u64>;

    struct Part {
        u64 begin;
        u64 end;
        bool by_gpu;
    };

    /// Replay thread, before the submission.
    void Note(u64 seq, std::vector<Range> ranges) {
        Merge(ranges, MergeGap);
        if (ranges.empty()) {
            return;
        }
        std::scoped_lock lock{mutex};
        submissions.push_back({seq, std::move(ranges)});
    }

    /// Completion thread, once the CPU has written them, or for a submission that never ran.
    void Forget(u64 seq) {
        std::scoped_lock lock{mutex};
        std::erase_if(submissions, [seq](const Submission& s) { return s.seq == seq; });
    }

    /// Cuts [begin, end) into what the GPU can land now and what has to stay in order with the CPU:
    /// the CPU's pending ranges and those in shared. Where it cuts, the GPU's parts have at least
    /// min_size bytes.
    void Split(u64 begin, u64 end, u64 min_size, std::span<const Range> shared,
               std::vector<Part>& parts) {
        parts.clear();
        std::vector<Range> pending;
        for (const Range& range : shared) {
            if (range.first < end && begin < range.second) {
                pending.emplace_back((std::max)(begin, range.first), (std::min)(end, range.second));
            }
        }
        {
            std::scoped_lock lock{mutex};
            for (const Submission& s : submissions) {
                // Disjoint and sorted, so the ends are sorted too.
                auto it = std::ranges::upper_bound(s.ranges, begin, {}, &Range::second);
                for (; it != s.ranges.end() && it->first < end; ++it) {
                    pending.emplace_back((std::max)(begin, it->first), (std::min)(end, it->second));
                }
            }
        }
        Merge(pending, 0);
        if (pending.empty()) {
            parts.push_back({begin, end, true});
            return;
        }
        const auto add = [&parts](u64 from, u64 to, bool by_gpu) {
            if (from >= to) {
                return;
            }
            if (!by_gpu && !parts.empty() && !parts.back().by_gpu) {
                parts.back().end = to;
                return;
            }
            parts.push_back({from, to, by_gpu});
        };
        u64 done = begin;
        for (const auto& [from, to] : pending) {
            add(done, from, from - done >= min_size);
            add(from, to, false);
            done = to;
        }
        add(done, end, end - done >= min_size);
    }

    struct Write {
        u64 begin;
        u64 end;
        u64 source;
    };

    /// Ranges that two sources write. Sorts the writes.
    static void FindShared(std::vector<Write>& writes, std::vector<Range>& shared) {
        shared.clear();
        std::ranges::sort(writes, {}, &Write::begin);
        // The two furthest ends until now, of different sources.
        Write widest{};
        Write second{};
        for (const Write& write : writes) {
            const u64 reach = write.source == widest.source ? second.end : widest.end;
            if (write.begin < reach) {
                shared.emplace_back(write.begin, (std::min)(write.end, reach));
            }
            if (write.source == widest.source) {
                widest.end = (std::max)(widest.end, write.end);
            } else if (write.end > widest.end) {
                second = widest;
                widest = write;
            } else if (write.source == second.source) {
                second.end = (std::max)(second.end, write.end);
            } else if (write.end > second.end) {
                second = write;
            }
        }
        Merge(shared, 0);
    }

private:
    /// Reports are a few bytes each, side by side: a page of them is one range.
    static constexpr u64 MergeGap = 4096;

    struct Submission {
        u64 seq;
        std::vector<Range> ranges;
    };

    static void Merge(std::vector<Range>& ranges, u64 gap) {
        std::erase_if(ranges, [](const Range& range) { return range.first >= range.second; });
        std::ranges::sort(ranges);
        size_t out = 0;
        for (const Range& range : ranges) {
            if (out != 0 && range.first <= ranges[out - 1].second + gap) {
                ranges[out - 1].second = (std::max)(ranges[out - 1].second, range.second);
            } else {
                ranges[out++] = range;
            }
        }
        ranges.resize(out);
    }

    std::mutex mutex;
    std::vector<Submission> submissions;
};

} // namespace Vulkan::Nvn
