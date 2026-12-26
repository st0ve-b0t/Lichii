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

/// EDEN_NX2_BACK_HANDLES=1: the back reads an unlent draw's texture handles, as it does where they
/// come through a storage buffer. Off, it copies the constant buffer words around them and
/// GPURender reads them from the copy. The back also knows them again for a next draw of the
/// pipeline that finds nothing written since.
[[nodiscard]] inline LiveSwitch& BackHandlesSwitch() {
    static LiveSwitch value{"EDEN_NX2_BACK_HANDLES"};
    return value;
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
    u64 handles_read_on_back{}; ///< draws, EDEN_NX2_BACK_HANDLES or what the back always reads
    u64 uniforms_streamed{}; ///< EDEN_NX2_BACK_STREAM_UNIFORMS
    u64 uniforms_rebound{};  ///< ...where the last copy was bound again
    u64 uploads{};         ///< that found guest-written pages
    u64 upload_runs{};     ///< with written pages right after them
    u64 upload_run_pages{}; ///< those pages (with the switch off: left for later uploads)
    u64 flush_checks{};             ///< the back answered (MustFlushRegion)
    u64 flush_checks_gpu_written{}; ///< on pages the GPU may have written
    u64 macro_reads{};              ///< by macros on the back; their checks are counted above too
    u64 macro_reads_gpu_written{};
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
