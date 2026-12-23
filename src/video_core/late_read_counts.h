// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <vector>

#include "common/common_types.h"

namespace VideoCommon {

/// EDEN_NX2_GPU_PROFILE: how often the back writes guest memory that an unlent draw GPURender has
/// yet to play would read, if GPURender read the draws' buffers instead of the back. The back's.
class LateReadCounts {
public:
    static constexpr size_t NumPages = 1U << 14;
    static constexpr size_t NumLarge = 32;
    static constexpr u64 MaxPages = 8; ///< A range over more pages is kept whole

    /// The draw in `packet` reads [begin, begin + size).
    void Read(DAddr begin, u64 size, u64 packet) noexcept {
        if (size == 0) {
            return;
        }
        const DAddr end = begin + size;
        if (((end - 1) >> PageBits) - (begin >> PageBits) >= MaxPages) {
            ReadLarge(begin, end, packet);
            return;
        }
        for (DAddr at = begin; at < end;) {
            const DAddr next = (std::min)(end, ((at >> PageBits) + 1) << PageBits);
            Range& slot = SlotOf(at);
            if (slot.packet > played && (slot.begin >> PageBits) == (at >> PageBits)) {
                slot = {(std::min)(slot.begin, at), (std::max)(slot.end, next), packet};
            } else {
                slot = {at, next, packet};
            }
            at = next;
        }
        newest = packet;
    }

    /// The back writes [begin, begin + size); `now_played` gives the last packet played.
    template <typename Played>
    void Write(DAddr begin, u64 size, Played&& now_played) noexcept {
        ++writes;
        if (newest <= played || size == 0) {
            return;
        }
        const DAddr end = begin + size;
        const u64 packet = NewestReader(begin, end);
        if (packet > played) {
            played = now_played();
            hits += packet > played ? 1 : 0;
        }
    }

    u64 writes{};
    u64 hits{};
    u64 ranges_lost{}; ///< Large ranges an unplayed draw reads that made room for newer ones

private:
    static constexpr u64 PageBits = 12;
    struct Range {
        DAddr begin{};
        DAddr end{};
        u64 packet{};
    };

    [[nodiscard]] Range& SlotOf(DAddr address) noexcept {
        return pages[(address >> PageBits) & (NumPages - 1)];
    }

    void ReadLarge(DAddr begin, DAddr end, u64 packet) noexcept {
        Range* oldest = &large[0];
        for (Range& range : large) {
            if (range.begin == begin && range.end == end) {
                range.packet = packet;
                large_newest = newest = packet;
                return;
            }
            if (range.packet < oldest->packet) {
                oldest = &range;
            }
        }
        ranges_lost += oldest->packet > played ? 1 : 0;
        *oldest = {begin, end, packet};
        large_newest = newest = packet;
    }

    [[nodiscard]] u64 NewestReader(DAddr begin, DAddr end) noexcept {
        u64 packet = 0;
        const auto look = [&](const Range& range) {
            if (range.begin < end && begin < range.end) {
                packet = (std::max)(packet, range.packet);
            }
        };
        for (DAddr at = begin; at < end; at = ((at >> PageBits) + 1) << PageBits) {
            look(SlotOf(at));
        }
        if (large_newest > played) {
            for (const Range& range : large) {
                look(range);
            }
        }
        return packet;
    }

    std::vector<Range> pages = std::vector<Range>(NumPages);
    std::array<Range, NumLarge> large{};
    u64 newest{};
    u64 large_newest{};
    u64 played{}; ///< As last read
};

} // namespace VideoCommon
