// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <condition_variable>
#include <deque>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>

#include "common/polyfill_thread.h"
#include "video_core/gpu_trace/trace_file.h"

namespace VideoCommon::GpuTrace {

/// Reads a trace on a thread of its own, up to `limit` bytes ahead, so that decompression is not in
/// the replay's times.
class ReadAhead {
public:
    ReadAhead(Reader& reader_, u64 limit_) : reader{reader_}, limit{limit_} {
        thread = std::jthread([this](std::stop_token token) { Run(token); });
    }

    /// The next record, nullopt after the last one or an error (see Reader::Error, which may be
    /// read from then on).
    [[nodiscard]] std::optional<Record> Next() {
        std::unique_lock lock{mutex};
        filled.wait(lock, [this] { return !records.empty() || ended; });
        if (records.empty()) {
            return std::nullopt;
        }
        Record record = std::move(records.front());
        records.pop_front();
        bytes -= record.payload.size();
        room.notify_one();
        return record;
    }

    /// Until it is as far ahead as it goes.
    void WaitUntilFull() {
        std::unique_lock lock{mutex};
        filled.wait(lock, [this] { return bytes >= limit || ended; });
    }

private:
    void Run(std::stop_token token) {
        for (;;) {
            auto record = reader.Next();
            std::unique_lock lock{mutex};
            if (!record) {
                ended = true;
                filled.notify_all();
                return;
            }
            bytes += record->payload.size();
            records.push_back(std::move(*record));
            filled.notify_all();
            if (!room.wait(lock, token, [this] { return bytes < limit; })) {
                return;
            }
        }
    }

    Reader& reader;
    const u64 limit;
    std::mutex mutex;
    std::condition_variable filled;
    std::condition_variable_any room;
    std::deque<Record> records;
    u64 bytes = 0;
    bool ended = false;
    std::jthread thread; ///< Last: ends before the rest goes
};

} // namespace VideoCommon::GpuTrace
