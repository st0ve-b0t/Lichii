// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <utility>

#include "common/common_types.h"
#include "video_core/live_switch.h"

namespace VideoCommon {

namespace BackDrawCosts {

/// EDEN_NX2_ZPASS_KEEPS=1: a posted Z-pass report that is no fence does not end what the back's
/// draws keep from the draw before (Nx2FastDraw::NoteSync). It reaches guest memory with a later
/// fence, which notes a sync, and guest writes made after reading it reach later work only through
/// a submission or an acquire, which note one too.
[[nodiscard]] inline LiveSwitch& ZpassKeepsSwitch() {
    static LiveSwitch value{"EDEN_NX2_ZPASS_KEEPS"};
    return value;
}
[[nodiscard]] inline bool ZpassKeeps() {
    return ZpassKeepsSwitch().On();
}

/// EDEN_NX2_BACK_UNIFORM_KEEP=1: an unlent draw does not copy a uniform buffer nothing wrote since
/// the last draw that copied it for the same slot; GPURender binds the bytes it kept.
[[nodiscard]] inline LiveSwitch& BackUniformKeepSwitch() {
    static LiveSwitch value{"EDEN_NX2_BACK_UNIFORM_KEEP"};
    return value;
}
[[nodiscard]] inline bool BackUniformKeep() {
    return BackUniformKeepSwitch().On();
}

/// EDEN_NX2_UPLOAD_RUNS=1: an upload of guest-written pages takes the written pages right after
/// them along, so that one mprotect watches them all.
[[nodiscard]] inline LiveSwitch& UploadRunsSwitch() {
    static LiveSwitch value{"EDEN_NX2_UPLOAD_RUNS"};
    return value;
}
[[nodiscard]] inline bool UploadRuns() {
    return UploadRunsSwitch().On();
}

/// EDEN_NX2_BACK_STREAM_UNIFORMS=1: an unlent draw's small uniform buffers go from guest memory to
/// the back's own stream buffer, with their descriptors, as its other ones do. Off, the back copies
/// them to a ring and GPURender compares and copies them again, and waits until those copies left
/// the CPU. More work for the back (write-combined memory), less for GPURender. A buffer nothing
/// wrote since the slot's last copy keeps that copy, as with EDEN_NX2_BACK_UNIFORM_KEEP, which it
/// comes before.
[[nodiscard]] inline LiveSwitch& BackStreamUniformsSwitch() {
    static LiveSwitch value{"EDEN_NX2_BACK_STREAM_UNIFORMS"};
    return value;
}

/// EDEN_NX2_BANK_GUARD=1: a native program's 64 KiB constant bank is hashed in the frames BankCheck
/// says, not in every one, while the memory tracker guards each of its pages. Off, every such bank
/// a frame binds is read whole once a frame (Ocarina of Time: about 5 KiB for each draw).
[[nodiscard]] inline LiveSwitch& BankGuardSwitch() {
    static LiveSwitch value{"EDEN_NX2_BANK_GUARD"};
    return value;
}

/// EDEN_NX2_HANDLE_PLANS=1: a pipeline's texture handle programs run as the few steps they come to
/// (handle_plan.h), instead of one operation of their stack code after another.
[[nodiscard]] inline LiveSwitch& HandlePlansSwitch() {
    static LiveSwitch value{"EDEN_NX2_HANDLE_PLANS"};
    return value;
}

/// EDEN_NX2_BACK_PREFETCH=1: the back asks for the memory an unlent draw is about to fill or copy
/// (packet, inline ring, uniform data) when it starts the draw. Only a hint to the CPU.
[[nodiscard]] inline LiveSwitch& BackPrefetchSwitch() {
    static LiveSwitch value{"EDEN_NX2_BACK_PREFETCH"};
    return value;
}

/// Asks for the lines of [data, data + size) to be written soon.
inline void PrefetchToWrite(const void* data, size_t size) noexcept {
    constexpr size_t Line = 64;
    const char* const begin = static_cast<const char*>(data);
    for (size_t at = 0; at < size; at += Line) {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        // __builtin_prefetch only gives this where the build targets a CPU known to have it. The
        // others take it as a no-op.
        __asm__ volatile("prefetchw %0" : : "m"(begin[at]));
#elif defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(begin + at, 1);
#else
        static_cast<void>(begin);
#endif
    }
}

/// Asks for the lines of [data, data + size) to be read soon.
inline void PrefetchToRead(const void* data, size_t size) noexcept {
    constexpr size_t Line = 64;
    const char* const begin = static_cast<const char*>(data);
    for (size_t at = 0; at < size; at += Line) {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(begin + at, 0);
#else
        static_cast<void>(begin);
#endif
    }
}

/// Written and read by the thread that owns the buffer cache (the back).
struct Counts {
    u64 draws{};
    u64 draws_before{};  ///< in the windows before this one
    u64 synced_draws{}; ///< draws with a sync noted since the draw before
    u64 zpass_reports{};
    u64 uniforms_copied{};
    u64 uniform_bytes_copied{};
    u64 uniforms_kept{}; ///< with the switch off: copied, but unchanged
    u64 uniform_bytes_kept{};
    u64 uniforms_streamed{}; ///< EDEN_NX2_BACK_STREAM_UNIFORMS
    u64 uniforms_rebound{};  ///< ...where the last copy was bound again
    u64 uploads{};         ///< that found guest-written pages
    u64 upload_runs{};     ///< with written pages right after them
    u64 upload_run_pages{}; ///< those pages (with the switch off: left for later uploads)
    u64 flush_checks{};             ///< the back answered (MustFlushRegion)
    u64 flush_checks_gpu_written{}; ///< on pages the GPU may have written
    u64 macro_reads{};              ///< by macros on the back; their checks are counted above too
    u64 macro_reads_gpu_written{};
    u64 banks_hashed{};     ///< EDEN_NX2_BANK_GUARD: bank parts read whole
    u64 banks_guarded{};    ///< ...and those the tracker answered for
    u64 banks_distrusted{}; ///< ...and those that changed from one guarded check to the next
    u64 handles_planned{};  ///< EDEN_NX2_HANDLE_PLANS
    u64 draws_prefetched{}; ///< EDEN_NX2_BACK_PREFETCH
    u64 window_start{};
};
inline Counts g_counts;

} // namespace BackDrawCosts

/// The uniform buffers GPURender holds the bytes of, by stage and slot: what the last unlent draw
/// that bound the slot copied for it, while nothing wrote its device memory since. The back's.
class DeferredUniformKeep {
public:
    static constexpr size_t NumStages = 5;
    static constexpr size_t NumSlots = 18;

    void Clear() noexcept {
        clean = {};
    }

    void Copied(size_t stage, u32 index, DAddr address, u32 size) noexcept {
        clean[stage] |= 1U << index;
        ranges[stage][index] = {address, size};
    }

    [[nodiscard]] bool Holds(size_t stage, u32 index, DAddr address, u32 size) const noexcept {
        const auto [kept_address, kept_size] = ranges[stage][index];
        return ((clean[stage] >> index) & 1) != 0 && kept_address == address && kept_size >= size;
    }

    void Written(DAddr begin, DAddr end) noexcept {
        DropIf(begin, end, [](DAddr, u32) { return true; });
    }

    /// Drops the ranges that overlap [begin, end) and that `drop` returns true for.
    template <typename Drop>
    void DropIf(DAddr begin, DAddr end, Drop&& drop) {
        for (size_t stage = 0; stage < NumStages; ++stage) {
            for (u32 mask = clean[stage]; mask != 0; mask &= mask - 1) {
                const u32 index = static_cast<u32>(std::countr_zero(mask));
                const auto [address, size] = ranges[stage][index];
                if (begin < address + size && address < end && drop(address, size)) {
                    clean[stage] &= ~(1U << index);
                }
            }
        }
    }

private:
    std::array<u32, NumStages> clean{};
    std::array<std::array<std::pair<DAddr, u32>, NumSlots>, NumStages> ranges{};
};

/// When to hash a native bank again (EDEN_NX2_BANK_GUARD). `guarded`: the memory tracker has every
/// page of it clean and protected for itself (MemoryTracker::IsRegionGuarded), so a write since the
/// host buffer got the pages would have marked one. Such a bank is still hashed every 5 to 12
/// frames, not all of them in the same one. Once one changes from a guarded check to the next, it
/// is hashed every frame for good: most likely a write the tracker did not see, or a bank written
/// too often to gain.
struct BankCheck {
    u64 next{};
    bool guarded{};
    bool distrusted{};

    [[nodiscard]] bool Skips(u64 frame, bool guarded_now) const noexcept {
        return guarded && guarded_now && !distrusted && frame < next;
    }

    /// Hashed in `frame`. Returns true if that ended the trust in the tracker.
    bool Hashed(DAddr address, u64 frame, bool changed, bool guarded_now) noexcept {
        const bool ends = changed && guarded && guarded_now && !distrusted;
        distrusted |= ends;
        guarded = guarded_now;
        next = frame + 5 + (((address >> 8) * 0x9E3779B97F4A7C15ULL) >> 61);
        return ends;
    }
};

/// The pages right after [address, address + size), up to `buffer_end`, that `takes` returns true
/// for without a gap: how many an upload of the range can take along.
template <typename Takes>
[[nodiscard]] u32 UploadRunPages(DAddr address, u32 size, DAddr buffer_end, Takes&& takes) {
    constexpr DAddr PageSize = 4096;
    constexpr u32 MaxPages = 16;
    const DAddr first = (address + size + PageSize - 1) & ~(PageSize - 1);
    u32 pages = 0;
    while (pages < MaxPages && first + (pages + 1) * PageSize <= buffer_end &&
           takes(first + pages * PageSize)) {
        ++pages;
    }
    return pages;
}

} // namespace VideoCommon
