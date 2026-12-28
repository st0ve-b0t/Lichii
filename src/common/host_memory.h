// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <memory>
#include <optional>
#include <stop_token>
#include <utility>
#include "common/common_funcs.h"
#include "common/common_types.h"

namespace Common {

enum class MemoryPermission : u32 {
    Read = 1 << 0,
    Write = 1 << 1,
    ReadWrite = Read | Write,
    Execute = 1 << 2,
};
DECLARE_ENUM_FLAG_OPERATORS(MemoryPermission)

/**
 * A low level linear memory buffer, which supports multiple mappings
 * Its purpose is to rebuild a given sparse memory layout, including mirrors.
 */
class HostMemory {
public:
    explicit HostMemory(size_t backing_size_, size_t virtual_size_);
    ~HostMemory();

    /**
     * Copy constructors. They shall return a copy of the buffer without the mappings.
     * TODO: Implement them with COW if needed.
     */
    HostMemory(const HostMemory& other) = delete;
    HostMemory& operator=(const HostMemory& other) = delete;

    /**
     * Move constructors. They will move the buffer and the mappings to the new object.
     */
    HostMemory(HostMemory&& other) noexcept;
    HostMemory& operator=(HostMemory&& other) noexcept;

    void Map(size_t virtual_offset, size_t host_offset, size_t length, MemoryPermission perms,
             bool separate_heap);

    void Unmap(size_t virtual_offset, size_t length, bool separate_heap);

    void Protect(size_t virtual_offset, size_t length, MemoryPermission perms);

#ifdef HAS_NCE
    [[nodiscard]] bool EnableDirectMappedAddress();
    [[nodiscard]] bool IsDirectMapped() const noexcept {
        return direct_mapped;
    }
#endif
    void ResetVirtualMappings();

    /// Clears guest memory being handed out. Memory still zero since it was created (or since its
    /// last full clear) is skipped: clearing it only made the host give every page real memory.
    void ClearBackingRegion(size_t physical_offset, size_t length, u32 fill_value);

#ifdef LICHII_ENABLE_VTX_HLE
    [[nodiscard]] bool PinHostRange(const void* host, size_t length);
    void UnpinHostRange(const void* host, size_t length);

    /// Linux: the file behind the backing memory, at the same offsets. -1 when there is none.
    [[nodiscard]] int BackingFile() const noexcept;
#endif

    /// Memory written once and read again rarely: its pages leave the working set (backing and,
    /// when given, its view at virtual_offset), so the OS compresses or pages them out first when
    /// it needs RAM. The contents stay; using the pages brings them back.
    void HintCold(size_t physical_offset, size_t length,
                  std::optional<size_t> virtual_offset) const;
    /// Windows: resident pages of guest memory (backing and its views) that hold only zeros leave
    /// the working set, like HintCold. Returns {resident bytes looked at, bytes trimmed}.
    std::pair<size_t, size_t> TrimZeroPages(std::stop_token stop = {}) const;

    /// Bytes ClearBackingRegion has filled with zeros (memset) since start.
    static u64 ZeroFilledBytes() noexcept;

    /// Bytes Map, Unmap and Protect have covered since start.
    static u64 MappedBytes() noexcept;

    /// Pages the kernel hands out (cleared or not). On Windows the guest memory section only
    /// reserves its pages, and this commits them: false when Windows is out of commit.
    [[nodiscard]] bool MarkUsed(size_t physical_offset, size_t length);

    /// Windows: commits the section pages behind [physical_offset, physical_offset + length), 64
    /// KiB at a time and once each. A committed page can't be decommitted again. Elsewhere, and
    /// when the section was committed whole (no fault handler for it), it does nothing. False
    /// for a range that ends past the backing, and when Windows is out of commit.
    [[nodiscard]] bool CommitBacking(size_t physical_offset, size_t length);

    /// Bytes of the range that CommitBacking has yet to commit. 0 where it does nothing.
    [[nodiscard]] size_t UncommittedBytes(size_t physical_offset, size_t length) const noexcept;

    /// Whether Windows can commit this many bytes and leave some for the emulator itself. A commit
    /// can't be undone: one refused halfway would leave the process with nothing. True elsewhere.
    [[nodiscard]] bool HasCommitRoom(size_t bytes) const;

    /// Guest memory in this process that is reserved and not committed yet (Windows).
    [[nodiscard]] static u64 UncommittedGuestBytes() noexcept;

    /// GetProcessCommitRoom without what guest memory may still commit: the room for memory that
    /// can be given up, like cached textures.
    [[nodiscard]] static std::optional<u64> SpareCommitRoom();

    /// Times this process refused guest memory because Windows was out of commit.
    [[nodiscard]] static u64 RefusedCommits() noexcept;

    /// Guest memory in this process that the system doesn't count as private: what is committed on
    /// Windows and in use on Linux. 0 elsewhere. Safe in a crash handler.
    [[nodiscard]] static u64 SharedGuestBytes() noexcept;

    /// Bytes of this guest memory committed so far (Windows, reserved section only).
    [[nodiscard]] u64 CommittedBytes() const noexcept;

    /// Logs the host faults on reserved pages that the fault handler recorded since the last call.
    void ReportCommitFaults();

    /// Pages given back to the kernel: their contents are no longer known to be zero.
    void MarkDirty(size_t physical_offset, size_t length);

    /// A new kernel on this memory: everything a previous one used may hold data.
    void ForgetContents();

    [[nodiscard]] u8* BackingBasePointer() noexcept {
        return backing_base;
    }
    [[nodiscard]] const u8* BackingBasePointer() const noexcept {
        return backing_base;
    }

    [[nodiscard]] size_t BackingSize() const noexcept {
        return backing_size;
    }

    [[nodiscard]] u8* VirtualBasePointer() noexcept {
        return virtual_base;
    }
    [[nodiscard]] const u8* VirtualBasePointer() const noexcept {
        return virtual_base;
    }

    [[nodiscard]] size_t VirtualSize() const noexcept {
        return virtual_size;
    }

    bool IsInVirtualRange(void* address) const noexcept {
        return address >= virtual_base && address < virtual_base + virtual_size;
    }

private:
    void Swap(HostMemory& other) noexcept;

#ifdef HAS_NCE
    [[nodiscard]] bool NormalizeVirtualOffset(size_t& address, size_t length) const noexcept;
    bool direct_mapped{};
#endif

    friend class HostMemoryTestAccess;
    struct AllocationTestControl {
        size_t backing_size;
        size_t virtual_size;
        bool fail_fastmem;
        bool fail_fallback;
        size_t fastmem_attempts{};
        size_t fallback_attempts{};
        bool fail_fault_handler{}; ///< Windows: as if the fault handler's registration failed
        bool fail_posix_backing_resize{};
        size_t posix_backing_resize_attempts{};
    };
    static thread_local AllocationTestControl* allocation_test_control;
    /// Windows: the fault handler calls `pause` once it has accepted a fault, before it commits
    /// or retries (nullptr: none). Elsewhere it does nothing.
    static void SetFaultCommitPauseForTest(void (*pause)());
    /// Windows: a section's release calls `entered` once it has marked its registration as being
    /// removed, before it waits for the fault handlers holding it (nullptr: none). Elsewhere it
    /// does nothing.
    static void SetRemoveRangeEnteredForTest(void (*entered)());

    size_t backing_size{};
    size_t virtual_size{};

#if !(defined(__OPENORBIS__) || defined(__managarm__))
    // Low level handler for the platform dependent memory routines
    class Impl;
    std::unique_ptr<Impl> impl;
#endif
    u8* backing_base{};
    u8* virtual_base{};
    size_t virtual_base_offset{};

    static constexpr size_t GranuleShift = 16; ///< 64 KiB of backing per state byte
    static constexpr u8 GranuleUsed = 1 << 0;   ///< Handed out at least once
    static constexpr u8 GranuleDirty = 1 << 1;  ///< May hold non-zero data
    static constexpr u8 GranuleCommitted = 1 << 2; ///< Windows: section pages committed
#if defined(LICHII_ENABLE_VTX_HLE) && defined(__linux__)
    static constexpr u8 GranulePinned = 1 << 3;
    static constexpr u8 GranulePunching = 1 << 4;
#endif
    std::unique_ptr<std::atomic<u8>[]> granules;
    size_t num_granules{};
    // Windows requires it for kernels whom lack proper support for some functions!
    bool fallback_buffer{false};
    static constexpr size_t NoCommitLimit = ~size_t{0};
    size_t commits_left_for_test{NoCommitLimit}; ///< Tests: CommitBacking calls left to succeed
    bool refuse_one_commit_for_test{}; ///< Tests: the calls after the refused one succeed again
    size_t commit_room_for_test{NoCommitLimit}; ///< Tests: the most HasCommitRoom allows
};

} // namespace Common
