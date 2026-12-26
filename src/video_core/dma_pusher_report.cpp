// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <chrono>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "common/logging.h"
#include "video_core/control/channel_state.h"
#include "video_core/dma_pusher.h"
#include "video_core/memory_manager.h"
#include "video_core/nx2.h"
#include "video_core/video_core.h"

namespace Tegra {

namespace {

using Clock = std::chrono::steady_clock;

/// The channel whose command list this thread parses.
thread_local DmaPusher* t_parsing{};

std::string Ago(Clock::time_point time, Clock::time_point now) {
    if (time == Clock::time_point{}) {
        return "never";
    }
    return fmt::format("{:.3f} ms ago",
                       std::chrono::duration<double, std::milli>(now - time).count());
}

std::string Words(std::span<const CommandHeader> words, size_t first, size_t count) {
    std::string text;
    for (size_t i = first; i < std::min(words.size(), first + count); ++i) {
        text += fmt::format(" {:08x}", words[i].argument);
    }
    return text;
}

/// How many words differ and the first that does.
std::string Difference(std::span<const CommandHeader> a, std::span<const CommandHeader> b) {
    size_t differing = 0;
    size_t first = 0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        if (a[i].argument != b[i].argument && differing++ == 0) {
            first = i;
        }
    }
    return differing == 0 ? std::string{"none differ"}
                          : fmt::format("{} differ, first word {:#x}", differing, first);
}

} // Anonymous namespace

DmaPusher::ParseScope::ParseScope(DmaPusher& pusher, std::span<const CommandHeader> words,
                                  size_t word_offset, const size_t& index, std::string_view source)
    : previous{std::exchange(t_parsing, &pusher)} {
    const DmaState& state = pusher.dma_state;
    pusher.recent_parses[pusher.parse_count++ % pusher.recent_parses.size()] = {
        .address = state.dma_get,
        .words = words,
        .word_offset = word_offset,
        .index = &index,
        .source = source,
        .method = state.method,
        .subchannel = state.subchannel,
        .method_count = state.method_count,
    };
}

DmaPusher::ParseScope::~ParseScope() {
    t_parsing = previous;
}

void DmaPusher::NoteAcquire(const Engines::Puller::PendingAcquire& acquire) {
    if (!VideoCore::g_reports_bad_commands.load(std::memory_order_relaxed)) {
        return;
    }
    recent_acquires[acquire_count++ % recent_acquires.size()] = {
        .address = acquire.address, .value = acquire.value, .reached = acquire.since};
}

void DmaPusher::NoteAcquireResumed() {
    if (acquire_count != 0 && VideoCore::g_reports_bad_commands.load(std::memory_order_relaxed)) {
        recent_acquires[(acquire_count - 1) % recent_acquires.size()].resumed = Clock::now();
    }
}

void DmaPusher::ResetBadCommandsReport() {
    bad_commands_report.clear();
}

void DmaPusher::ReportBadCommands(std::string_view what) {
    if (t_parsing == nullptr || !bad_commands_report.empty() ||
        !g_nx2_ampere.load(std::memory_order_relaxed)) {
        return;
    }
    bad_commands_report = t_parsing->DescribeBadCommands(what);
    for (const std::string& line : bad_commands_report) {
        LOG_WARNING(HW_GPU, "{}", line);
    }
}

std::vector<std::string> DmaPusher::DescribeBadCommands(std::string_view what) {
    const auto now = Clock::now();
    const RecentParse& parse = recent_parses[(parse_count - 1) % recent_parses.size()];
    const size_t index = std::min(*parse.index, parse.words.size() - 1);
    const size_t size = parse.word_offset + parse.words.size();
    std::vector<std::string> lines;
    lines.push_back(fmt::format(
        "Bad commands on channel {}: {}, method {:#x} subchannel {} with {} words left, at word "
        "{:#x} of list {:#x}+{:#x} ({}, parsed from word {:#x})",
        channel_state.bind_id, what, dma_state.method, dma_state.subchannel,
        dma_state.method_count, parse.word_offset + index, parse.address, size, parse.source,
        parse.word_offset));

    // The headers that led there, from the state the parser had when it started on these words.
    std::string headers;
    std::vector<size_t> positions;
    for (size_t i = parse.method_count; i <= index;) {
        const CommandHeader word = parse.words[i];
        positions.push_back(i++);
        if (word.mode == SubmissionMode::Increasing || word.mode == SubmissionMode::NonIncreasing ||
            word.mode == SubmissionMode::IncreaseOnce) {
            i += word.method_count;
        }
    }
    constexpr size_t MaxHeaders = 8;
    for (size_t i = positions.size() - std::min(positions.size(), MaxHeaders);
         i < positions.size(); ++i) {
        headers += fmt::format(" {:#x}:{:08x}", parse.word_offset + positions[i],
                               parse.words[positions[i]].argument);
    }
    lines.push_back(fmt::format("  Started with method {:#x} subchannel {}, {} words left; last "
                                "headers (word:value){}",
                                parse.method, parse.subchannel, parse.method_count, headers));

    if (parse.source != "prefetch" && !dma_pushbuffer.empty()) {
        const CommandList& list = dma_pushbuffer.front();
        const u32 entry = static_cast<u32>(dma_pushbuffer_subindex);
        std::string copied = entry < list.copied_from ? "before the channel's last wait"
                                                      : Ago(list.copied_at, now);
        if (std::ranges::binary_search(list.mapped_entries, entry) &&
            list.mapped_copied_at > list.copied_at) {
            copied = Ago(list.mapped_copied_at, now) + ", after its GPU map";
        }
        lines.push_back(fmt::format(
            "  List {} of {} in its submission: submitted {}, copied {}; {} waits and resumes "
            "since the channel started, {} at the copy; {} parked methods",
            entry + 1, list.command_lists.size(), Ago(list.submitted_at, now), copied,
            suspensions.load(), list.snapshot_suspensions, parked_methods.size()));

        std::vector<CommandHeader> memory(size);
        memory_manager.ReadBlockUnsafe(parse.address, memory.data(), size * sizeof(CommandHeader));
        const std::span<const CommandHeader> in_memory{memory};
        lines.push_back(fmt::format(
            "  Words that ran against memory now: {}; device address {:#x}, GPU-written page: {}",
            Difference(parse.words, in_memory.subspan(parse.word_offset)),
            memory_manager.GpuToCpuAddress(parse.address).value_or(0),
            IsGpuWrittenCommands(parse.address, size * sizeof(CommandHeader))));
        const size_t copy = entry < list.submitted_offsets.size() ? list.submitted_offsets[entry]
                                                                  : list.submitted_words.size();
        if (copy + size <= list.submitted_words.size()) {
            const std::span<const CommandHeader> copy_words{list.submitted_words.data() + copy,
                                                            size};
            lines.push_back(fmt::format("  Copy against memory now: {}; copy against what ran: {}",
                                        Difference(copy_words, in_memory),
                                        Difference(copy_words.subspan(parse.word_offset),
                                                   parse.words)));
        }
        constexpr size_t Before = 8;
        constexpr size_t Shown = 16;
        const size_t first = index - std::min(index, Before);
        lines.push_back(fmt::format("  Ran from word {:#x}:{}", parse.word_offset + first,
                                    Words(parse.words, first, Shown)));
        lines.push_back(fmt::format("  Memory now:{}",
                                    Words(in_memory, parse.word_offset + first, Shown)));
    }

    for (size_t i = 0; i < std::min(acquire_count, recent_acquires.size()); ++i) {
        const RecentAcquire& acquire =
            recent_acquires[(acquire_count - 1 - i) % recent_acquires.size()];
        lines.push_back(fmt::format("  Semaphore {:#x} for {:#x} (now {:#x}): reached {}, {}",
                                    acquire.address, acquire.value,
                                    memory_manager.Read<u32>(acquire.address),
                                    Ago(acquire.reached, now),
                                    acquire.resumed == Clock::time_point{}
                                        ? std::string{"no wait"}
                                        : "waited until " + Ago(acquire.resumed, now)));
    }
    for (size_t i = 1; i < std::min(parse_count, recent_parses.size()); ++i) {
        const RecentParse& earlier = recent_parses[(parse_count - 1 - i) % recent_parses.size()];
        lines.push_back(fmt::format(
            "  Before it: list {:#x}+{:#x} ({}, from word {:#x}, {} words of method {:#x} left)",
            earlier.address, earlier.word_offset + earlier.words.size(), earlier.source,
            earlier.word_offset, earlier.method_count, earlier.method));
    }
    return lines;
}

} // namespace Tegra
