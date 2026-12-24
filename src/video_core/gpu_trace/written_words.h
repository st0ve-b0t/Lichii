// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <new>
#include <vector>

#include "common/common_types.h"
#include "video_core/gpu_trace/trace_file.h"

namespace VideoCommon::GpuTrace {

/// Which 32-bit words of guest memory the CPU wrote since the last Take. Exact, so that a recording
/// never holds the GPU's bytes next to them. Guest threads note stores (up to tens of millions a
/// second while recording), one thread takes them.
class WrittenWords {
public:
    static constexpr u64 WordsPerPage = PageSize / sizeof(u32);
    static constexpr u64 MasksPerPage = WordsPerPage / 64;

    explicit WrittenWords(u64 memory_size)
        : page_count{memory_size >> PageBits}, tracked{Zeroed<std::atomic<u8>>(page_count)},
          listed{Zeroed<std::atomic<u8>>(page_count)},
          masks{Zeroed<std::atomic<u64>>(page_count * MasksPerPage)} {}

    /// Only pages told here are noted: the others' content is not in the recording.
    void Track(u64 page) {
        if (page < page_count) {
            tracked[page].store(1, std::memory_order_release);
        }
    }

    /// The CPU stored [address, address + size). Call after the store.
    void Note(u64 address, u64 size) {
        const u64 limit = page_count << PageBits;
        if (size == 0 || address >= limit) {
            return;
        }
        const u64 end = size > limit - address ? limit : address + size;
        for (u64 page = address >> PageBits; (page << PageBits) < end; ++page) {
            if (tracked[page].load(std::memory_order_relaxed) == 0) {
                continue;
            }
            const u64 begin = page << PageBits;
            const u64 first = (address > begin ? address - begin : 0) / sizeof(u32);
            const u64 last = ((end < begin + PageSize ? end - begin : PageSize) - 1) / sizeof(u32);
            for (u64 mask = first / 64; mask <= last / 64; ++mask) {
                const u64 low = mask == first / 64 ? first % 64 : 0;
                const u64 high = mask == last / 64 ? last % 64 : 63;
                const u64 bits = (~u64{0} >> (63 - (high - low))) << low;
                // Always a locked operation: it keeps the store before it (see Take).
                masks[page * MasksPerPage + mask].fetch_or(bits, std::memory_order_seq_cst);
            }
            if (listed[page].exchange(1, std::memory_order_seq_cst) == 0) {
                std::scoped_lock lock{mutex};
                pages.push_back(page);
            }
        }
    }

    /// The words noted since the last call, by address. A store noted during the call is in this
    /// result or in the next. Read their content after the call.
    [[nodiscard]] std::vector<WrittenRange> Take() {
        std::vector<u64> taken;
        {
            std::scoped_lock lock{mutex};
            taken.swap(pages);
        }
        std::ranges::sort(taken);
        std::vector<WrittenRange> ranges;
        for (const u64 page : taken) {
            // Before the masks: a store noted behind them lists the page again.
            listed[page].store(0, std::memory_order_seq_cst);
            for (u64 mask = 0; mask < MasksPerPage; ++mask) {
                u64 bits = masks[page * MasksPerPage + mask].exchange(0, std::memory_order_seq_cst);
                u64 word = page * WordsPerPage + mask * 64;
                while (bits != 0) {
                    const int skip = std::countr_zero(bits);
                    bits >>= skip;
                    word += skip;
                    const int count = std::countr_one(bits);
                    if (!ranges.empty() && ranges.back().word + u64{ranges.back().words} == word) {
                        ranges.back().words += static_cast<u32>(count);
                    } else {
                        ranges.push_back({static_cast<u32>(word), static_cast<u32>(count)});
                    }
                    bits = count == 64 ? 0 : bits >> count;
                    word += count;
                }
            }
        }
        return ranges;
    }

    [[nodiscard]] bool Empty() const {
        std::scoped_lock lock{mutex};
        return pages.empty();
    }

private:
    struct Free {
        void operator()(void* pointer) const noexcept {
            std::free(pointer);
        }
    };
    template <typename T>
    using Array = std::unique_ptr<T[], Free>;

    /// calloc's pages are only backed once written: the masks of 12 GiB are 384 MiB.
    template <typename T>
    static Array<T> Zeroed(u64 count) {
        auto* const pointer = static_cast<T*>(std::calloc(count + 1, sizeof(T)));
        if (pointer == nullptr) {
            throw std::bad_alloc{};
        }
        return Array<T>{pointer};
    }

    u64 page_count;
    Array<std::atomic<u8>> tracked;
    Array<std::atomic<u8>> listed;
    Array<std::atomic<u64>> masks;
    mutable std::mutex mutex;
    std::vector<u64> pages; ///< With `listed` set
};

} // namespace VideoCommon::GpuTrace
