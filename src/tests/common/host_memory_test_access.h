// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include "common/host_memory.h"

namespace Common {

class HostMemoryTestAccess {
public:
    explicit HostMemoryTestAccess(bool fail_fallback = true)
        : previous{HostMemory::allocation_test_control},
          control{0x10000, 0x400000, true, fail_fallback} {
        HostMemory::allocation_test_control = &control;
    }

    ~HostMemoryTestAccess() {
        HostMemory::allocation_test_control = previous;
    }

    HostMemoryTestAccess(const HostMemoryTestAccess&) = delete;
    HostMemoryTestAccess& operator=(const HostMemoryTestAccess&) = delete;

    void AllowFallback() {
        control.fail_fallback = false;
    }

    void FailFallback() {
        control.fail_fallback = true;
    }

    void AllowFastmem() {
        control.fail_fastmem = false;
    }

    /// Windows: the fault handler's registration fails, as when AddVectoredExceptionHandler
    /// returns null.
    void FailFaultHandler() {
        control.fail_fault_handler = true;
    }

    size_t BackingSize() const {
        return control.backing_size;
    }

    size_t FastmemAttempts() const {
        return control.fastmem_attempts;
    }

    size_t FallbackAttempts() const {
        return control.fallback_attempts;
    }

    /// Windows: the fault handler calls `pause` once it has accepted a fault, before it commits or
    /// retries (nullptr: none).
    static void SetFaultCommitPause(void (*pause)()) {
        HostMemory::SetFaultCommitPauseForTest(pause);
    }

    /// Windows: a section's release calls `entered` once it has marked its registration as being
    /// removed, before it waits for the fault handlers holding it (nullptr: none).
    static void SetRemoveRangeEntered(void (*entered)()) {
        HostMemory::SetRemoveRangeEnteredForTest(entered);
    }

    /// Makes every CommitBacking of the memory fail, as when Windows is out of commit.
    static void FailCommits(HostMemory& memory, bool fail) {
        memory.commits_left_for_test = fail ? 0 : HostMemory::NoCommitLimit;
        memory.refuse_one_commit_for_test = false;
    }

    /// Lets the next `count` CommitBacking calls of the memory succeed and fails the ones after.
    /// Calls of no length, or past the backing, return before they are counted.
    static void FailCommitsAfter(HostMemory& memory, size_t count) {
        memory.commits_left_for_test = count;
        memory.refuse_one_commit_for_test = false;
    }

    /// Lets the next `count` CommitBacking calls of the memory succeed, fails the one after, and
    /// lets the ones after that succeed again. Counted as FailCommitsAfter counts them.
    static void FailOneCommitAfter(HostMemory& memory, size_t count) {
        memory.commits_left_for_test = count;
        memory.refuse_one_commit_for_test = true;
    }

    /// The CommitBacking calls left to succeed since the last FailCommitsAfter.
    static size_t CommitsLeft(const HostMemory& memory) {
        return memory.commits_left_for_test;
    }

    /// The most HasCommitRoom allows, as when Windows is nearly out of commit.
    static void SetCommitRoom(HostMemory& memory, size_t bytes) {
        memory.commit_room_for_test = bytes;
    }

    static constexpr size_t UnlimitedCommitRoom = HostMemory::NoCommitLimit;

private:
    HostMemory::AllocationTestControl* previous;
    HostMemory::AllocationTestControl control;
};

} // namespace Common
