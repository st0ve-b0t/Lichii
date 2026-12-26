// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#ifdef _WIN32
// clang-format off
#include <windows.h>
#include <psapi.h>
// clang-format on
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <sys/sysctl.h>
#elif defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

#include <atomic>

#include "common/host_memory.h"
#include "common/memory_numbers.h"

namespace Common::MemoryNumbers {
namespace {

constexpr u64 Missing = ~u64{0};

std::atomic<u64> graphics_used{Missing};
std::atomic<u64> graphics_available{Missing};
std::atomic<u64> refused_guest{Missing};

std::array<std::atomic<u64>, Names.size()> last_refusal{};
std::atomic<bool> has_refusal{};

std::optional<u64> Read(const std::atomic<u64>& number) {
    const u64 value = number.load(std::memory_order_relaxed);
    return value != Missing ? std::optional{value} : std::nullopt;
}

#ifdef __linux__

/// The sizes in a file of /proc that follow these names, in bytes.
template <size_t Count>
std::array<std::optional<u64>, Count> ReadProc(const char* path,
                                               const std::array<std::string_view, Count>& names) {
    std::array<std::optional<u64>, Count> sizes{};
    const int file = open(path, O_RDONLY | O_CLOEXEC);
    if (file < 0) {
        return sizes;
    }
    std::array<char, 512> block;
    // Longer lines hold no size.
    std::array<char, 64> line;
    size_t used = 0;
    for (ssize_t count; (count = read(file, block.data(), block.size())) > 0;) {
        for (const char c : std::string_view{block.data(), static_cast<size_t>(count)}) {
            if (c != '\n') {
                if (used < line.size()) {
                    line[used++] = c;
                }
                continue;
            }
            std::string_view text{line.data(), std::exchange(used, 0)};
            for (size_t i = 0; i < Count; ++i) {
                if (!text.starts_with(names[i])) {
                    continue;
                }
                text.remove_prefix(names[i].size());
                u64 kib = 0;
                bool found = false;
                for (const char digit : text) {
                    if (digit >= '0' && digit <= '9') {
                        kib = kib * 10 + static_cast<u64>(digit - '0');
                        found = true;
                    } else if (found) {
                        break;
                    }
                }
                if (found) {
                    sizes[i] = kib << 10;
                }
                break;
            }
        }
    }
    close(file);
    return sizes;
}

#endif

void ReadPc(Numbers& numbers) {
#ifdef _WIN32
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (GlobalMemoryStatusEx(&status)) {
        numbers.pc_limit = status.ullTotalPageFile;
        numbers.pc_left = status.ullAvailPageFile;
    }
    PROCESS_MEMORY_COUNTERS_EX counters{};
    counters.cb = sizeof(counters);
    if (GetProcessMemoryInfo(GetCurrentProcess(),
                             reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&counters),
                             sizeof(counters))) {
        // Windows leaves the game's memory out, since it is in a section.
        numbers.pc_lichii = counters.PrivateUsage + HostMemory::SharedGuestBytes();
    }
#elif defined(__APPLE__)
    u64 ram{};
    size_t size = sizeof(ram);
    if (sysctlbyname("hw.memsize", &ram, &size, nullptr, 0) == 0) {
        numbers.pc_limit = ram;
    }
    const mach_port_t host = mach_host_self();
    vm_statistics64_data_t pages{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    if (host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&pages), &count) ==
        KERN_SUCCESS) {
        // Pages of files can be dropped.
        numbers.pc_left = (u64{pages.free_count} + pages.external_page_count) * vm_kernel_page_size;
    }
    mach_port_deallocate(mach_task_self(), host);
    task_vm_info_data_t task{};
    count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&task), &count) ==
        KERN_SUCCESS) {
        numbers.pc_lichii = task.phys_footprint;
    }
#elif defined(__linux__)
    const auto [ram, available, swap, swap_free] = ReadProc<4>(
        "/proc/meminfo", {"MemTotal:", "MemAvailable:", "SwapTotal:", "SwapFree:"});
    if (ram && swap) {
        numbers.pc_limit = *ram + *swap;
    }
    if (available && swap_free) {
        numbers.pc_left = *available + *swap_free;
    }
    // VmRSS would count the game's memory once for each of its two mappings.
    const auto [own, swapped] = ReadProc<2>("/proc/self/status", {"RssAnon:", "VmSwap:"});
    if (own && swapped) {
        numbers.pc_lichii = *own + *swapped + HostMemory::SharedGuestBytes();
    }
#else
    static_cast<void>(numbers);
#endif
}

} // Anonymous namespace

Numbers Now(const Refused& refused) noexcept {
    Numbers numbers;
    ReadPc(numbers);
    numbers.graphics_used = Read(graphics_used);
    numbers.graphics_available = Read(graphics_available);
    numbers.refused_pc = Read(refused_guest);
    if (refused.bytes != 0 && refused.memory == Refused::Memory::Pc) {
        numbers.refused_pc = refused.bytes;
    } else if (refused.bytes != 0 && refused.memory == Refused::Memory::Graphics) {
        numbers.refused_graphics = refused.bytes;
    }
    return numbers;
}

void NoteGraphics(u64 used, u64 available) noexcept {
    graphics_used.store(used, std::memory_order_relaxed);
    graphics_available.store(available, std::memory_order_relaxed);
}

void ForgetGraphics() noexcept {
    NoteGraphics(Missing, Missing);
}

void NoteRefused(const Refused& refused) noexcept {
    const Numbers numbers = Now(refused);
    for (size_t i = 0; i < Names.size(); ++i) {
        last_refusal[i].store((numbers.*Names[i].second).value_or(Missing),
                              std::memory_order_relaxed);
    }
    has_refusal.store(true, std::memory_order_release);
}

void NoteRefusedGuest(u64 bytes) noexcept {
    refused_guest.store(bytes, std::memory_order_relaxed);
    NoteRefused({.memory = Refused::Memory::Pc, .bytes = bytes});
}

std::optional<Numbers> LastRefusal() noexcept {
    if (!has_refusal.load(std::memory_order_acquire)) {
        return std::nullopt;
    }
    Numbers numbers;
    for (size_t i = 0; i < Names.size(); ++i) {
        numbers.*Names[i].second = Read(last_refusal[i]);
    }
    return numbers;
}

void ForgetRefused() noexcept {
    has_refusal.store(false, std::memory_order_relaxed);
    refused_guest.store(Missing, std::memory_order_relaxed);
}

} // namespace Common::MemoryNumbers
