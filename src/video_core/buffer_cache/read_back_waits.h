// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstddef>
#include <cstdlib>

#include "common/common_types.h"

/// A guest CPU read of GPU-written memory holds its thread, and the guest core under it, until
/// the host GPU has run a copy of the page. Two ways to wait less, each off unless its variable
/// is set (read when the buffer cache is made), and what both would find.
namespace VideoCommon::ReadBackWaits {

[[nodiscard]] inline bool SwitchOn(const char* name) {
    const char* const value = std::getenv(name);
    return value != nullptr && value[0] == '1';
}

struct Switches {
    /// The read goes on at once when guest memory already holds the bytes it asked for, and only
    /// other bytes of their page are still to come. The page's read trap stays armed.
    bool exact{SwitchOn("EDEN_NX2_READBACK_EXACT")};
    /// An early download the next read is expected to wait for is submitted at once, not with the
    /// next submission.
    bool submit{SwitchOn("EDEN_NX2_READBACK_SUBMIT")};
};

/// Reads of one page that go on by `exact` between two GPU writes there. Each one takes the
/// buffer cache's lock, so past this many the read waits for the page as before.
inline constexpr u16 MaxExactReads = 256;
/// Submissions a frame `submit` may add.
inline constexpr u32 MaxEarlySubmits = 2;

/// Which of the GPU writes to a page the guest reads next: the one as far after the read before
/// it as last time.
struct ReadCycle {
    u16 writes_before_read{}; ///< GPU writes between the last two reads, 0 while unknown
    u16 exact_reads{};        ///< Since the last GPU write
    bool waited{};            ///< The last read found its download still on its way

    /// A read of `writes` GPU writes since the read before it. Returns whether the count was the
    /// one expected.
    bool Read(u16 writes) {
        const bool expected = writes != 0 && writes == writes_before_read;
        writes_before_read = writes;
        waited = false;
        return expected;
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
    /// Reads that recorded their own download, by what was known of the page
    std::array<u64, static_cast<size_t>(Known::Count)> own_downloads{};
    u64 submits_wanted{}; ///< Early downloads the next read was expected to wait for
    u64 submits{};        ///< Of those: submitted at once (EDEN_NX2_READBACK_SUBMIT)
};

} // namespace VideoCommon::ReadBackWaits
