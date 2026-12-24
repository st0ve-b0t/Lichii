// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "common/common_types.h"

/// EDEN_NX2_GPU_PROFILE: what the guest reads back, by who wrote it and which guest thread waited.
namespace VideoCore::ReadBackSites {

/// The GPU work that last wrote a page before a read of it.
enum class Writer : u8 {
    Unknown, ///< The page's writes were not followed yet
    Draw,
    Dispatch,
    Copy,
    Other,
    Count,
};
inline constexpr std::array<const char*, static_cast<size_t>(Writer::Count)> writer_names{
    "unknown", "draw", "dispatch", "copy", "other"};

struct Write {
    u64 program{}; ///< Of a dispatch: its offset from the program base
    u64 begin{};   ///< Device address
    u32 size{};
    Writer writer{};

    bool operator==(const Write&) const = default;
};

/// Where a read's time went, in order.
struct Split {
    u64 record_ns{}; ///< Until GPURender recorded the copy
    u64 flush_ns{};  ///< Recorded, not sent to the submit thread yet
    u64 submit_ns{}; ///< Waiting for the submit thread and the driver call
    u64 gpu_ns{};    ///< The driver has it, the host GPU is not done
    u64 behind{};    ///< Submissions the host GPU had to finish then, the copy's among them
};

struct Read {
    u64 address{}; ///< Device address
    u64 size{};
    u64 ns{};
    u64 thread{}; ///< Guest thread id, 0 for a host thread
    Write write{};
    Split split{};
    bool foretold{}; ///< Its download was recorded behind the write, before the read
};

/// Set by the guest thread about to read (Core::Memory), and by what it calls, for this read.
inline thread_local u64 t_thread{};
inline thread_local Write t_write{};
inline thread_local Split t_split{};

/// Reads that alike a site: the same writer, program and guest thread. Bounded: past MaxSites the
/// rest counts as one.
class Sites {
public:
    static constexpr size_t MaxSites = 64;
    static constexpr size_t MaxPages = 64;
    static constexpr size_t Shown = 10;

    void Note(const Read& read) {
        std::scoped_lock lk{mutex};
        Site& site = Find(read);
        const u64 page = read.address >> 12;
        ++site.reads;
        site.foretold += read.foretold ? 1 : 0;
        site.ns += read.ns;
        site.longest_ns = (std::max)(site.longest_ns, read.ns);
        site.split.record_ns += read.split.record_ns;
        site.split.flush_ns += read.split.flush_ns;
        site.split.submit_ns += read.split.submit_ns;
        site.split.gpu_ns += read.split.gpu_ns;
        site.split.behind += read.split.behind;
        site.bytes += read.size;
        site.first = (std::min)(site.first, read.address);
        site.last = (std::max)(site.last, read.address + read.size);
        site.write_size = (std::max)(site.write_size, read.write.size);
        if (site.pages.size() < MaxPages &&
            std::ranges::find(site.pages, page) == site.pages.end()) {
            site.pages.push_back(page);
        }
    }

    /// The sites with the most time, a line each, and starts over.
    [[nodiscard]] std::vector<std::string> Take() {
        std::vector<Site> taken;
        {
            std::scoped_lock lk{mutex};
            taken = std::exchange(sites, {});
        }
        std::ranges::sort(taken, std::greater{}, &Site::ns);
        std::vector<std::string> lines;
        const auto ms = [](u64 ns) { return static_cast<double>(ns) / 1e6; };
        u64 rest_reads = 0;
        u64 rest_ns = 0;
        for (const Site& site : taken) {
            if (lines.size() == Shown) {
                rest_reads += site.reads;
                rest_ns += site.ns;
                continue;
            }
            const u64 other = site.split.record_ns + site.split.flush_ns + site.split.submit_ns +
                              site.split.gpu_ns;
            lines.push_back(fmt::format(
                "{} {:#x} read by {}: {} reads ({} foretold) of {} bytes, {:.1f} ms (longest "
                "{:.2f}): {:.1f} until recorded, {:.1f} until flushed, {:.1f} in the submit thread, "
                "{:.1f} on the GPU with {:.1f} submissions to finish, {:.1f} other | {}{} pages in "
                "[{:#x}, {:#x}), written up to {} bytes at once",
                site.overflow ? "more sites, first" : writer_names[static_cast<size_t>(site.writer)],
                site.program, site.thread == 0 ? "a host thread" : fmt::format("t{}", site.thread),
                site.reads, site.foretold, site.bytes, ms(site.ns), ms(site.longest_ns),
                ms(site.split.record_ns), ms(site.split.flush_ns), ms(site.split.submit_ns),
                ms(site.split.gpu_ns),
                static_cast<double>(site.split.behind) / static_cast<double>(site.reads),
                ms(site.ns > other ? site.ns - other : 0), site.pages.size(),
                site.pages.size() == MaxPages ? "+" : "", site.first, site.last, site.write_size));
        }
        if (rest_reads != 0) {
            lines.push_back(fmt::format("{} more sites: {} reads, {:.1f} ms",
                                        taken.size() - Shown, rest_reads, ms(rest_ns)));
        }
        return lines;
    }

private:
    struct Site {
        Writer writer{};
        u64 program{};
        u64 thread{};
        bool overflow{};
        u64 reads{};
        u64 foretold{};
        u64 bytes{};
        u64 ns{};
        u64 longest_ns{};
        Split split{};
        u64 first{~u64{0}};
        u64 last{};
        u32 write_size{};
        std::vector<u64> pages;
    };

    Site& Find(const Read& read) {
        for (Site& site : sites) {
            if (site.overflow || (site.writer == read.write.writer &&
                                  site.program == read.write.program && site.thread == read.thread)) {
                return site;
            }
        }
        return sites.emplace_back(Site{.writer = read.write.writer,
                                       .program = read.write.program,
                                       .thread = read.thread,
                                       .overflow = sites.size() + 1 == MaxSites});
    }

    std::mutex mutex;
    std::vector<Site> sites;
};

inline Sites g_sites;

} // namespace VideoCore::ReadBackSites
