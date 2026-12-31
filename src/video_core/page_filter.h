// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstring>
#include <memory>
#include <utility>

#include "common/common_types.h"

namespace VideoCommon {

/// The 4 KiB device pages a cache has ever registered objects on. Bits are never cleared, so a
/// clear bit proves the cache holds nothing there and an invalidation of those pages does nothing.
/// Ranges past the 36-bit space aren't tracked: Any reports them as possibly holding objects
/// (such as stand-in addresses of images without CPU backing).
class PageFilter {
public:
    PageFilter() : words{std::make_unique<std::atomic<u64>[]>(NumWords)} {}

    /// Records that the cache holds objects on [address, address + size).
    void Mark(u64 address, u64 size) {
        (void)MarkAdded(address, size);
    }

    /// Records [address, address + size) and returns true if any previously clear page bit was set.
    [[nodiscard]] bool MarkAdded(u64 address, u64 size) {
        if (size == 0) {
            return false;
        }
        const u64 first = address >> PageBits;
        const u64 last = (address + size - 1) >> PageBits;
        if (last >= NumWords * 64) {
            return true;
        }
        bool added = false;
        for (u64 page = first; page <= last;) {
            const u64 bit = page % 64;
            const u64 count = (std::min<u64>)(64 - bit, last - page + 1);
            const u64 mask = (count == 64 ? ~u64{0} : (u64{1} << count) - 1) << bit;
            auto& word = words[page / 64];
            if ((word.load(std::memory_order_relaxed) & mask) != mask) {
                if ((word.fetch_or(mask, std::memory_order_release) & mask) != mask) {
                    added = true;
                }
            }
            page += count;
        }
        if (added) {
            generation.fetch_add(1, std::memory_order_release);
        }
        return added;
    }

    /// Monotonically incremented whenever Mark sets at least one previously clear page bit.
    [[nodiscard]] u64 Generation() const {
        return generation.load(std::memory_order_acquire);
    }

    /// Whether the cache may hold objects on [address, address + size).
    [[nodiscard]] bool Any(u64 address, u64 size) const {
        if (size == 0) {
            return false;
        }
        const u64 first = address >> PageBits;
        const u64 last = (address + size - 1) >> PageBits;
        if (last >= NumWords * 64) {
            return true;
        }
        if (generation.load(std::memory_order_relaxed) == 0) {
            return false;
        }
        for (u64 page = first; page <= last;) {
            const u64 bit = page % 64;
            const u64 count = (std::min<u64>)(64 - bit, last - page + 1);
            const u64 mask = (count == 64 ? ~u64{0} : (u64{1} << count) - 1) << bit;
            if (words[page / 64].load(std::memory_order_relaxed) & mask) {
                return true;
            }
            page += count;
        }
        return false;
    }

private:
    static constexpr u64 PageBits = 12;
    static constexpr u64 NumWords = (u64{1} << (36 - PageBits)) / 64; // 2 MiB of bits
    std::unique_ptr<std::atomic<u64>[]> words;
    std::atomic<u64> generation{};
};

/// Single-threaded non-atomic 4 KiB device page bitmap (2 MiB) for GPUBack-only tracking.
class FastPageBitmap {
public:
    FastPageBitmap() : words{std::make_unique<u64[]>(NumWords)} {}

    [[nodiscard]] bool Any(u64 address, u64 size) const noexcept {
        if (size == 0) {
            return false;
        }
        const u64 first = address >> PageBits;
        const u64 last = (address + size - 1) >> PageBits;
        if (last >= NumPages) [[unlikely]] {
            return true;
        }
        if (first == last) [[likely]] {
            return ((words[first >> 6] >> (first & 63)) & 1ULL) != 0;
        }
        for (u64 page = first; page <= last;) {
            const u64 bit = page & 63;
            const u64 count = (std::min<u64>)(64 - bit, last - page + 1);
            const u64 mask = (count == 64 ? ~u64{0} : (u64{1} << count) - 1) << bit;
            if ((words[page >> 6] & mask) != 0) {
                return true;
            }
            page += count;
        }
        return false;
    }

#if defined(_MSC_VER)
    __forceinline
#elif defined(__GNUC__) || defined(__clang__)
    [[gnu::always_inline]]
#endif
    void Mark(u64 address, u64 size) noexcept {
        if (size == 0) [[unlikely]] {
            return;
        }
        const u64 first = address >> PageBits;
        const u64 last = (address + size - 1) >> PageBits;
        if (first == last) [[likely]] {
            if (first == last_marked_page) [[likely]] {
                return;
            }
            if (first < NumPages) [[likely]] {
                words[first >> 6] |= u64{1} << (first & 63);
                last_marked_page = first;
            }
            return;
        }
        MarkMultiPage(first, last);
    }

#if defined(_MSC_VER)
    __declspec(noinline)
#elif defined(__GNUC__) || defined(__clang__)
    [[gnu::noinline]]
#endif
    void MarkMultiPage(u64 first, u64 last) noexcept {
        if (last >= NumPages) [[unlikely]] {
            return;
        }
        for (const auto& [r_first, r_last] : recent_ranges) {
            if (first >= r_first && last <= r_last) [[likely]] {
                return;
            }
        }
        const u64 first_word = first >> 6;
        const u64 last_word = last >> 6;
        if (first_word == last_word) {
            const u64 bit = first & 63;
            const u64 count = last - first + 1;
            const u64 mask = (count == 64 ? ~u64{0} : (u64{1} << count) - 1) << bit;
            words[first_word] |= mask;
        } else {
            words[first_word] |= ~u64{0} << (first & 63);
            if (last_word > first_word + 1) {
                std::memset(&words[first_word + 1], 0xFF,
                            static_cast<size_t>(last_word - first_word - 1) * sizeof(u64));
            }
            const u64 tail_bits = (last & 63) + 1;
            words[last_word] |= tail_bits == 64 ? ~u64{0} : (u64{1} << tail_bits) - 1;
        }
        recent_ranges[recent_cursor++ & (RecentRangeCount - 1)] = {first, last};
    }

    [[nodiscard]] bool MarkAdded(u64 address, u64 size) noexcept {
        if (size == 0) {
            return false;
        }
        const u64 first = address >> PageBits;
        const u64 last = (address + size - 1) >> PageBits;
        if (first == last) [[likely]] {
            if (first == last_marked_page) [[likely]] {
                return false;
            }
            if (first >= NumPages) [[unlikely]] {
                return true;
            }
            const u64 bit = u64{1} << (first & 63);
            u64& w = words[first >> 6];
            last_marked_page = first;
            if ((w & bit) != 0) [[likely]] {
                return false;
            }
            w |= bit;
            return true;
        }
        if (last >= NumPages) [[unlikely]] {
            return true;
        }
        bool added = false;
        for (u64 page = first; page <= last;) {
            const u64 bit = page & 63;
            const u64 count = (std::min<u64>)(64 - bit, last - page + 1);
            const u64 mask = (count == 64 ? ~u64{0} : (u64{1} << count) - 1) << bit;
            u64& w = words[page >> 6];
            if ((w & mask) != mask) {
                w |= mask;
                added = true;
            }
            page += count;
        }
        return added;
    }

private:
    static constexpr u64 PageBits = 12;
    static constexpr u64 NumWords = (u64{1} << (36 - PageBits)) / 64; // 2 MiB of bits
    static constexpr u64 NumPages = NumWords * 64;
    static constexpr size_t RecentRangeCount = 8;
    std::unique_ptr<u64[]> words;
    u64 last_marked_page{~u64{0}};
    std::array<std::pair<u64, u64>, RecentRangeCount> recent_ranges{
        std::pair<u64, u64>{~u64{0}, 0}, {~u64{0}, 0}, {~u64{0}, 0}, {~u64{0}, 0},
        {~u64{0}, 0},                    {~u64{0}, 0}, {~u64{0}, 0}, {~u64{0}, 0}};
    u32 recent_cursor{};
};

} // namespace VideoCommon
