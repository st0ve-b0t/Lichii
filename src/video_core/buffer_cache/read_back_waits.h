// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstddef>
#include <atomic>

#include "common/common_types.h"
#include "video_core/live_switch.h"

/// A guest CPU read of GPU-written memory holds its thread, and the guest core under it, until
/// the host GPU has run a copy of the page. Two ways to wait less, each off unless its variable
/// is set, and what both would find.
///
/// EDEN_NX2_AB_CYCLE flips them with the GPU threads parked while guest threads go on reading.
/// Both are only read under the buffer cache's mutex, once for each read or batch of downloads, and
/// nothing kept says which way an earlier one went: a page let through has its trap armed, as any
/// page with GPU writes to come, and a download carries its own order to be submitted. So either
/// answer is right at any time.
namespace VideoCommon::ReadBackWaits {

/// EDEN_NX2_READBACK_EXACT=1: the read goes on at once when guest memory already holds the bytes it
/// asked for, and only other bytes of their page are still to come. The page's read trap stays
/// armed.
[[nodiscard]] inline LiveSwitch& ExactSwitch() {
    static LiveSwitch value{"EDEN_NX2_READBACK_EXACT"};
    return value;
}
/// EDEN_NX2_READBACK_SUBMIT=1: an early download the next read is expected to wait for is submitted
/// at once, not with the next submission.
[[nodiscard]] inline LiveSwitch& SubmitSwitch() {
    static LiveSwitch value{"EDEN_NX2_READBACK_SUBMIT"};
    return value;
}
/// What the switches did so far, for EDEN_NX2_AB_CYCLE.
inline std::atomic<u64> g_exact_reads{};
inline std::atomic<u64> g_early_submits{};

/// Reads of one page that go on by `exact` between two GPU writes there. Each one takes the
/// buffer cache's lock and changes the page's trap twice, and a guest that copies the page reads it
/// in many small steps: past this many the read waits for the page as before, once.
inline constexpr u16 MaxExactReads = 16;
/// Reads in a row a foretold submission served before one goes without it, to see whether the
/// reads would still wait.
inline constexpr u8 MaxKeptForecasts = 16;
/// Submissions a frame `submit` may add.
inline constexpr u32 MaxEarlySubmits = 2;

/// Which of the GPU writes to a page the guest reads next: the one as far after the read before
/// it as last time.
struct ReadCycle {
    u16 writes_before_read{}; ///< GPU writes between the last two reads, 0 while unknown
    u16 exact_reads{};        ///< Since the last GPU write
    u8 kept{};                ///< Reads in a row that kept `waited` without waiting
    bool waited{};            ///< The next read is expected to find its download on its way

    /// A read of `writes` GPU writes since the read before it. Returns whether the count was the
    /// one expected. `submits`: foretold downloads are submitted at once, so that a read that came
    /// as expected and did not wait shows that this works, not that it would not wait without.
    bool Read(u16 writes, bool submits) {
        const bool expected = writes != 0 && writes == writes_before_read;
        writes_before_read = writes;
        if (waited && expected && submits && kept < MaxKeptForecasts) {
            ++kept;
        } else {
            waited = false;
            kept = 0;
        }
        return expected;
    }
    /// The read found its download still on its way.
    void Waited() {
        waited = true;
        kept = 0;
    }
    /// GPU write number `writes` since the last read. Returns whether the next read is expected
    /// to wait for it.
    bool Write(u16 writes) {
        exact_reads = 0;
        return waited && writes_before_read != 0 && writes == writes_before_read;
    }
};

/// What was known of a page when a read found GPU writes there.
enum class Known : u8 {
    New,       ///< Nothing: no read of it before, or none kept
    Forgotten, ///< It got early downloads, and lost them to too many writes without a read
    Learning,  ///< Read too few times in a row for early downloads
    Learned,   ///< Its writes get early downloads
    Count,
};

/// Under the buffer cache's mutex.
struct Counts {
    u64 reads{};          ///< Reads of learned or new pages that found GPU writes
    u64 expected{};       ///< Of those: after as many GPU writes as the read before
    u64 on_their_way{};   ///< Reads that waited for a download recorded before them
    u64 bytes_landed{};   ///< Reads about to wait whose own bytes guest memory held already
    u64 exact{};          ///< Of those: went on at once (EDEN_NX2_READBACK_EXACT)
    u64 over_limit{};     ///< ...waited, as MaxExactReads had gone on since the last GPU write
    u64 shared{};         ///< ...waited, as the page has several device addresses
    /// Reads that recorded their own download, by what was known of the page
    std::array<u64, static_cast<size_t>(Known::Count)> own_downloads{};
    u64 submits_wanted{}; ///< Early downloads the next read was expected to wait for
    u64 submits{};        ///< Of those: submitted at once (EDEN_NX2_READBACK_SUBMIT)
    u64 dropped{};        ///< Batches of early downloads left out at a limit (EarlyBytesPerFrame)
};

} // namespace VideoCommon::ReadBackWaits
