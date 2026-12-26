// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Fails in the way its second argument names, with its crash record in the folder of the first.

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#elif defined(__linux__)
#include <sys/resource.h>
#endif

#include "common/crash_record.h"
#include "common/thread.h"
#ifdef _WIN32
#include "common/windows/crash_handler.h"
#endif

namespace {

struct MemoryError : std::runtime_error {
    MemoryError() : std::runtime_error{"no memory"} {
        Common::CrashRecord::SetOutOfMemory(Common::MemoryNumbers::Refused{
            .memory = Common::MemoryNumbers::Refused::Memory::Graphics, .bytes = 0x4000000});
    }
    ~MemoryError() override {
        Common::CrashRecord::SetOutOfMemory(std::nullopt);
    }
};

void Fail(std::string_view how) {
    if (how == "segv") {
        volatile int* volatile nowhere = nullptr;
        *nowhere = 1;
    } else if (how == "abort") {
        std::abort();
    } else if (how == "throw") {
        throw std::runtime_error{"C:\\Users\\Name in an exception"};
    } else if (how == "memory") {
        throw MemoryError{};
    } else if (how == "guest_memory") {
        Common::MemoryNumbers::NoteRefusedGuest(0x30000);
        std::abort();
#ifdef __linux__
    } else if (how == "nothing_left") {
        // Nothing more can be allocated, also in the crash handler.
        const rlimit none{};
        setrlimit(RLIMIT_AS, &none);
        // Clang removes a malloc whose result goes nowhere.
        void* volatile block;
        do {
            block = std::malloc(16);
        } while (block != nullptr);
        std::abort();
#endif
    } else if (how == "recovered") {
        try {
            throw MemoryError{};
        } catch (const std::exception&) {
        }
        std::abort();
#if defined(__linux__) && defined(__x86_64__)
    } else if (how == "trap") {
        __asm__ __volatile__("int $3");
        std::_Exit(0);
#endif
    } else if (how == "device") {
        Common::CrashRecord::WriteHere(Common::CrashRecord::Kind::DeviceLost);
        std::_Exit(1);
    } else if (how == "queries") {
        Common::CrashRecord::WriteHere(Common::CrashRecord::Kind::DeviceLost,
                                       std::source_location::current(), "queries_missing");
        std::_Exit(1);
    }
}

} // Anonymous namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        return 2;
    }
#ifdef _WIN32
    SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
    _set_abort_behavior(0, _WRITE_ABORT_MSG);
    Common::Windows::InstallCrashHandler(argv[1]);
#endif
    const std::string how = argv[2];
    Common::CrashRecord::InstallHandlers();
#ifndef _WIN32
    if (how == "game") {
        // What a CPU backend does with a memory fault of the game.
        std::signal(SIGSEGV, [](int) { std::_Exit(0); });
    }
#endif
    Common::CrashRecord::SetContext("before");
    Common::CrashRecord::Enable(argv[1]);
    Common::CrashRecord::SetContext("a\ncontext");
    if (how == "off") {
        Common::CrashRecord::Disable();
        std::abort();
    }
    std::thread{[&] {
        Common::SetCurrentThreadName("GPU");
        Fail(how == "game" ? "segv" : how);
    }}.join();
    return 0;
}
