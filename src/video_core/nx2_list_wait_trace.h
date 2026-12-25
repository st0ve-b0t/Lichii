// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <chrono>
#include <map>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"

// EDEN_NX2_BACK_IDLE_TRACE=1: which work a command list waited for (DrainSite::ListWriters). Front
// only.
namespace VideoCommon {

/// What sent the writer a command list waits for. Before Placed: GpuSplit::NoteWriter, which every
/// list after the next sync waits for, as the front can't tell where it writes. From Placed on: a
/// range over the list's pages.
enum class ListWriter : u32 {
    Method,         ///< An engine method that may write memory, or one past the registers
    QmdUnmapped,    ///< An inline QMD at an unmapped address
    QmdUnvalued,    ///< A QMD signal the front's view did not value as it was sent
    ShaderCold,     ///< A dispatch whose shader the back has not published yet (Nx2ComputeWrites)
    ShaderGlobal,   ///< ...whose shader stores through global pointers
    ShaderImage,    ///< ...writes a texture buffer
    ShaderNulls,    ///< ...had too many null pointers when it was translated
    ShaderBuffers,  ///< ...writes too many storage buffers, or one the front can't decode
    NullPointer,    ///< ...with a pointer set or unreadable that was null when it was translated
    Descriptor,     ///< ...with a storage buffer descriptor the front can't read
    Evicted,        ///< A placed range dropped to make room for newer ones
    Placed,         ///< A storage buffer a dispatch writes
    PlacedUpload,   ///< An inline upload or inline QMD
    PlacedCopy,     ///< A copy engine launch or its semaphore
    Count,
};

inline constexpr std::array<const char*, static_cast<size_t>(ListWriter::Count)> list_writer_names{
    "method",          "unmapped QMD",  "unvalued QMD", "cold shader",
    "global-store shader", "texture buffer shader", "null pointer shader", "many-buffer shader",
    "null pointer",    "descriptor",    "evicted range",
    "placed buffer",   "placed upload", "placed copy",
};

struct ListWriterName {
    ListWriter why{};
    u64 code{}; ///< The guest GPU address of a dispatch's program, else 0

    auto operator<=>(const ListWriterName&) const = default;
};

class ListWaitTrace {
public:
    using Clock = std::chrono::steady_clock;

    void Add(ListWriterName name, Clock::duration waited) {
        Waits& waits = by_writer[name];
        ++waits.count;
        waits.time += waited;
        last = &waits;
    }

    /// Whether the list last asked about waited at all: Add follows if it did.
    void Begin() {
        last = nullptr;
    }

    /// The list that waited last turned out to be on pages the GPU wrote.
    void NoteWritten() {
        if (last != nullptr) {
            ++last->written;
            last = nullptr;
        }
    }

    /// Every 10 s what waited since the last time, longest first; else empty.
    [[nodiscard]] std::string Take(Clock::time_point now) {
        if (now < next) {
            return {};
        }
        const bool first = next == Clock::time_point{};
        next = now + std::chrono::seconds{10};
        if (first) {
            return {}; // Counts from here on.
        }
        std::vector<std::pair<ListWriterName, Waits>> top(by_writer.begin(), by_writer.end());
        by_writer.clear();
        last = nullptr;
        std::ranges::sort(
            top, [](const auto& a, const auto& b) { return a.second.time > b.second.time; });
        std::string text;
        for (size_t i = 0; i < std::min<size_t>(top.size(), 12); ++i) {
            const auto& [name, waits] = top[i];
            text += fmt::format(
                "{}{} {:#x} {}x {:.1f} ms ({} on pages the GPU then had written)",
                text.empty() ? "" : ", ", list_writer_names[static_cast<size_t>(name.why)],
                name.code, waits.count,
                std::chrono::duration<double, std::milli>(waits.time).count(), waits.written);
        }
        return text;
    }

private:
    struct Waits {
        u64 count{};
        u64 written{};
        Clock::duration time{};
    };
    std::map<ListWriterName, Waits> by_writer;
    Waits* last{};
    Clock::time_point next{};
};

} // namespace VideoCommon
