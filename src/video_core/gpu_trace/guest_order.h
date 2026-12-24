// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <deque>
#include <iterator>
#include <mutex>
#include <span>
#include <utility>
#include <vector>

#include "common/common_types.h"
#include "video_core/gpu_trace/trace_file.h"

namespace VideoCommon::GpuTrace {

/// Puts a recording in guest order: every command where the guest queued it, behind what the guest
/// did before that, although the commands' own records (maps) may only come once the GPU thread
/// runs them. Commands are known by the GPU thread's queue fences, which go up by one.
class GuestOrder {
public:
    using Records = std::vector<Record>;

    void Clear() {
        std::scoped_lock lock{mutex};
        events.clear();
        slots.clear();
        submits.clear();
        submits_done = 0;
    }

    /// What a guest thread did since the last command was queued.
    void AddEvent(Record&& record) {
        std::scoped_lock lock{mutex};
        events.push_back(std::move(record));
    }

    /// The guest queued a command: the events so far come before its records.
    void Queue(u64 fence, Records&& records, bool submit) {
        std::scoped_lock lock{mutex};
        Slot slot{fence, std::move(events)};
        events.clear();
        std::ranges::move(records, std::back_inserter(slot.records));
        Insert(std::move(slot), submit);
    }

    /// The GPU thread takes a command. False if it was queued before the recording began: the
    /// caller then gives its records with Late.
    [[nodiscard]] bool Known(u64 fence) const {
        std::scoped_lock lock{mutex};
        const auto it = std::ranges::lower_bound(slots, fence, {}, &Slot::fence);
        return it != slots.end() && it->fence == fence;
    }

    void Late(u64 fence, Records&& records, bool submit) {
        std::scoped_lock lock{mutex};
        Insert(Slot{fence, std::move(records)}, submit);
    }

    /// The command that runs now made a record.
    void AddTo(u64 fence, Record&& record) {
        std::scoped_lock lock{mutex};
        const auto it = std::ranges::lower_bound(slots, fence, {}, &Slot::fence);
        if (it != slots.end()) {
            it->records.push_back(std::move(record));
        } else {
            events.push_back(std::move(record));
        }
    }

    /// The records of every command up to `fence`, which is done, in order.
    [[nodiscard]] Records Take(u64 fence) {
        std::scoped_lock lock{mutex};
        Records records;
        while (!slots.empty() && slots.front().fence <= fence) {
            std::ranges::move(slots.front().records, std::back_inserter(records));
            slots.pop_front();
        }
        return records;
    }

    /// How many of the submits seen so far have a fence up to `fence`.
    [[nodiscard]] u32 SubmitsDone(u64 fence) {
        std::scoped_lock lock{mutex};
        while (!submits.empty() && submits.front() <= fence) {
            submits.pop_front();
            ++submits_done;
        }
        return submits_done;
    }

private:
    struct Slot {
        u64 fence;
        Records records;
    };

    void Insert(Slot&& slot, bool submit) {
        if (submit) {
            submits.insert(std::ranges::upper_bound(submits, slot.fence), slot.fence);
        }
        slots.insert(std::ranges::upper_bound(slots, slot.fence, {}, &Slot::fence),
                     std::move(slot));
    }

    mutable std::mutex mutex;
    Records events;
    std::deque<Slot> slots; ///< By fence
    std::deque<u64> submits;
    u32 submits_done = 0;
};

/// A record of the parts, as Writer::Write would write it.
[[nodiscard]] inline Record MakeRecord(RecordType type,
                                       std::span<const std::span<const u8>> parts) {
    Record record{type, {}};
    size_t size = 0;
    for (const auto part : parts) {
        size += part.size();
    }
    record.payload.reserve(size);
    for (const auto part : parts) {
        record.payload.insert(record.payload.end(), part.begin(), part.end());
    }
    return record;
}

} // namespace VideoCommon::GpuTrace
