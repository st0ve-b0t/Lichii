// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Exercises the Linux sampler (src/common/nx2_sampler_linux.cpp) without the emulator: threads
// with a known split of their time, and threads that do what the emulator's do while sampled.
// Prints PASS or FAIL for each check and exits with the number of failures. From the source root:
//
//   clang++ -std=c++20 -O2 -Isrc tools/nx2/sampler_probe.cpp src/common/nx2_sampler_linux.cpp
//     src/common/nx2_unwind.cpp src/common/demangle.cpp -pthread -o sampler_probe
//   ./sampler_probe [seconds] [report file]

#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <dlfcn.h>
#include <pthread.h>
#include <semaphore.h>
#include <signal.h>
#include <sys/mman.h>
#include <ucontext.h>
#include <unistd.h>

#include "common/nx2_sampler.h"

using Clock = std::chrono::steady_clock;

std::atomic<bool> stop{false};
std::atomic<unsigned long> busy_rounds{0};
std::atomic<unsigned long> faults{0};
std::atomic<unsigned long> interrupted{0};
std::atomic<unsigned long> taken_signals{0};

#define NOINLINE __attribute__((noinline))

// Two leaves with a known split: 3 of 4 rounds of the same work.
NOINLINE unsigned long ProbeHot(unsigned long value) {
    for (int i = 0; i < 3000; ++i) {
        value = value * 6364136223846793005UL + 1;
        __asm__ volatile("" : "+r"(value));
    }
    return value;
}
NOINLINE unsigned long ProbeCold(unsigned long value) {
    for (int i = 0; i < 1000; ++i) {
        value = value * 6364136223846793005UL + 3;
        __asm__ volatile("" : "+r"(value));
    }
    return value;
}
NOINLINE unsigned long ProbeMiddle(unsigned long value) {
    char frame[3000]; // a frame the unwinder has to step over
    std::memset(frame, static_cast<int>(value), 16);
    __asm__ volatile("" : : "r"(frame) : "memory");
    value = ProbeHot(value);
    value = ProbeCold(value);
    return value + static_cast<unsigned char>(frame[3]);
}
NOINLINE void ProbeBusy() {
    unsigned long value = 1;
    while (!stop) {
        value = ProbeMiddle(value);
        busy_rounds.fetch_add(1, std::memory_order_relaxed);
    }
}

std::mutex sleep_mutex;
std::condition_variable sleep_condition;
NOINLINE void ProbeSleepInner() {
    std::unique_lock lock{sleep_mutex};
    sleep_condition.wait(lock, [] { return stop.load(); });
    __asm__ volatile("");
}
NOINLINE void ProbeSleep() {
    ProbeSleepInner();
    __asm__ volatile("");
}

// 6 ms of work and 4 ms of waiting, like the drawing thread.
NOINLINE void ProbeSpinFor(std::chrono::microseconds time) {
    const auto end = Clock::now() + time;
    while (Clock::now() < end) {
    }
}
NOINLINE void ProbeWaitFor(std::chrono::microseconds time) {
    std::unique_lock lock{sleep_mutex};
    sleep_condition.wait_for(lock, time, [] { return stop.load(); });
    __asm__ volatile("");
}
NOINLINE void ProbeMixed() {
    while (!stop) {
        ProbeSpinFor(std::chrono::microseconds{6000});
        ProbeWaitFor(std::chrono::microseconds{4000});
    }
}

// The locks a held thread would deadlock on: malloc's and the loader's, with exceptions.
NOINLINE void ProbeAllocate() {
    std::vector<void*> blocks(256);
    unsigned round = 0;
    while (!stop) {
        for (void*& block : blocks) {
            std::free(block);
            block = std::malloc(16 + (++round * 7919) % 200000);
        }
    }
    for (void* const block : blocks) {
        std::free(block);
    }
}
NOINLINE void ProbeLoad() {
    while (!stop) {
        if (void* const library = dlopen("libutil.so.1", RTLD_NOW)) {
            dlclose(library);
        }
        if (void* const library = dlopen("libz.so.1", RTLD_NOW)) {
            dlclose(library);
        }
        try {
            throw std::runtime_error{"probe"};
        } catch (const std::exception&) {
        }
    }
}

// Generated code without unwind data, with a guest value in rbp, that faults all the time into a
// SIGSEGV handler which resumes it elsewhere: dynarmic's fastmem.
unsigned char* generated = nullptr;
void OnFault(int, siginfo_t*, void* raw_context) {
    auto& registers = static_cast<ucontext_t*>(raw_context)->uc_mcontext.gregs;
    const auto ip = static_cast<unsigned long>(registers[REG_RIP]);
    const auto base = reinterpret_cast<unsigned long>(generated);
    if (ip < base || ip >= base + 4096) {
        signal(SIGSEGV, SIG_DFL);
        return;
    }
    registers[REG_RIP] += 2; // over the load
    faults.fetch_add(1, std::memory_order_relaxed);
}
NOINLINE void ProbeRunGenerated() {
    const unsigned char code[] = {
        0x55,                                                       // push rbp
        0x48, 0xBD, 0x78, 0x56, 0x34, 0x12, 0x78, 0x56, 0x34, 0x12, // mov rbp, guest value
        0xB9, 0x00, 0x40, 0x00, 0x00,                               // mov ecx, 0x4000
        0xFF, 0xC9,                                                 // dec ecx
        0x75, 0xFC,                                                 // jnz to the dec
        0x31, 0xC0,                                                 // xor eax, eax
        0x8B, 0x00,                                                 // mov eax, [rax]: faults
        0x80, 0x3F, 0x00,                                           // cmp byte ptr [rdi], 0
        0x74, 0xEE,                                                 // je to the mov ecx
        0x5D,                                                       // pop rbp
        0xC3,                                                       // ret
    };
    std::memcpy(generated, code, sizeof(code));
    reinterpret_cast<void (*)(const void*)>(generated)(&stop);
    __asm__ volatile("");
}

// A guest thread's fiber: a stack from the heap that the thread switched to.
ucontext_t fiber_main;
ucontext_t fiber;
NOINLINE void ProbeFiberWork() {
    unsigned long value = 1;
    while (!stop) {
        value = ProbeHot(value);
    }
    __asm__ volatile("");
}
void ProbeFiberEntry() {
    ProbeFiberWork();
    swapcontext(&fiber, &fiber_main);
}
NOINLINE void ProbeFiber() {
    std::vector<unsigned char> stack(256 * 1024);
    getcontext(&fiber);
    fiber.uc_stack = {stack.data(), 0, stack.size()};
    fiber.uc_link = nullptr;
    makecontext(&fiber, ProbeFiberEntry, 0);
    swapcontext(&fiber_main, &fiber);
}

// Changes the address space, and sleeps in calls that return EINTR after a signal handler.
NOINLINE void ProbeMap() {
    sem_t semaphore;
    sem_init(&semaphore, 0, 0);
    while (!stop) {
        void* const memory = mmap(nullptr, 1 << 20, PROT_READ | PROT_WRITE,
                                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        std::memset(memory, 1, 1 << 16);
        mprotect(memory, 1 << 19, PROT_READ);
        munmap(memory, 1 << 20);
        timespec until{};
        clock_gettime(CLOCK_REALTIME, &until);
        until.tv_nsec += 500'000;
        if (until.tv_nsec >= 1'000'000'000) {
            until.tv_nsec -= 1'000'000'000;
            ++until.tv_sec;
        }
        if (sem_timedwait(&semaphore, &until) != 0 && errno == EINTR) {
            interrupted.fetch_add(1, std::memory_order_relaxed);
        }
    }
    sem_destroy(&semaphore);
}

void Named(const char* name, void (*function)()) {
    // As Common::SetCurrentThreadName does for a name over 15 characters.
    pthread_setname_np(pthread_self(), std::string{name}.substr(0, 15).c_str());
    function();
}

int failures = 0;
void Check(bool passed, const std::string& what) {
    std::printf("%s  %s\n", passed ? "PASS" : "FAIL", what.c_str());
    failures += passed ? 0 : 1;
}

struct Folded {
    std::map<std::string, unsigned long> stacks;

    /// Samples whose stack starts with `root` and holds every one of `parts` in that order.
    unsigned long Count(const std::string& root, const std::vector<std::string>& parts = {}) const {
        unsigned long total = 0;
        for (const auto& [stack, count] : stacks) {
            if (stack.compare(0, root.size() + 1, root + ";") != 0 && stack != root) {
                continue;
            }
            size_t at = root.size();
            for (const auto& part : parts) {
                at = at == std::string::npos ? at : stack.find(part, at);
            }
            total += at != std::string::npos ? count : 0;
        }
        return total;
    }
};

Folded ReadFolded(const std::string& path) {
    Folded folded;
    std::ifstream file{path};
    for (std::string line; std::getline(file, line);) {
        const size_t space = line.rfind(' ');
        folded.stacks[line.substr(0, space)] += std::stoul(line.substr(space + 1));
    }
    return folded;
}

double CpuSeconds(clockid_t clock) {
    timespec time{};
    clock_gettime(clock, &time);
    return static_cast<double>(time.tv_sec) + static_cast<double>(time.tv_nsec) * 1e-9;
}

/// The busy thread's rounds for each second of its own CPU time, which other programs on the
/// machine change less than its rounds for each second of the clock.
double RoundsPerCpuSecond(std::thread& thread, double seconds) {
    clockid_t clock{};
    pthread_getcpuclockid(thread.native_handle(), &clock);
    const double start = CpuSeconds(clock);
    const unsigned long before = busy_rounds;
    std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
    return static_cast<double>(busy_rounds - before) / (CpuSeconds(clock) - start);
}

int main(int argc, char** argv) {
    const double seconds = argc > 1 ? std::strtod(argv[1], nullptr) : 5.0;
    const std::string out = argc > 2 ? argv[2] : "sampler_probe.txt";

    generated = static_cast<unsigned char*>(mmap(nullptr, 4096, PROT_READ | PROT_WRITE | PROT_EXEC,
                                                 MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    struct sigaction action{};
    action.sa_sigaction = OnFault;
    action.sa_flags = SA_SIGINFO | SA_ONSTACK | SA_RESTART;
    sigaction(SIGSEGV, &action, nullptr);

    // The cost to a busy thread, alone with the sampler: on and off in turns.
    {
        std::thread busy{Named, "ProbeCost", ProbeBusy};
        std::this_thread::sleep_for(std::chrono::milliseconds{200});
        double off = 0;
        double on = 0;
        for (int round = 0; round < 8; ++round) {
            off += RoundsPerCpuSecond(busy, 1.0);
            std::thread sampler{[&] { Nx2Sampler::Sample("ProbeCost", 1.2, out); }};
            std::this_thread::sleep_for(std::chrono::milliseconds{100});
            on += RoundsPerCpuSecond(busy, 1.0);
            sampler.join();
        }
        stop = true;
        busy.join();
        stop = false;
        std::printf("cost to a sampled busy thread: %.2f%%\n", 100.0 * (1.0 - on / off));
    }

    // Few enough threads for a small machine: a thread that is ready but has no core counts as on
    // CPU.
    const std::string timed_out = out + ".timed.txt";
    {
        std::thread mixed{Named, "ProbeMixed", ProbeMixed};
        std::this_thread::sleep_for(std::chrono::milliseconds{50});
        Nx2Sampler::Sample("ProbeMixed", seconds, timed_out);
        stop = true;
        mixed.join();
        stop = false;
    }

    std::vector<std::thread> threads;
    threads.emplace_back(Named, "ProbeBusyLongName", ProbeBusy);
    threads.emplace_back(Named, "ProbeSleeper", ProbeSleep);
    threads.emplace_back(Named, "ProbeAllocator", ProbeAllocate);
    threads.emplace_back(Named, "ProbeLoader", ProbeLoad);
    threads.emplace_back(Named, "ProbeJit", ProbeRunGenerated);
    threads.emplace_back(Named, "ProbeFiber", ProbeFiber);
    threads.emplace_back(Named, "ProbeMapper", ProbeMap);
    std::thread brief{[] {
        pthread_setname_np(pthread_self(), "ProbeBrief");
        std::this_thread::sleep_for(std::chrono::milliseconds{700});
    }};
    std::this_thread::sleep_for(std::chrono::milliseconds{200});

    const auto start = Clock::now();
    const std::string report =
        Nx2Sampler::Sample("ProbeBusyLongName,ProbeSleeper,ProbeM*,ProbeAllocator,ProbeLoader,"
                           "ProbeJit,ProbeFiber,ProbeBrief",
                           seconds, out);
    const double took = std::chrono::duration<double>(Clock::now() - start).count();
    stop = true;
    sleep_condition.notify_all();
    brief.join();
    for (auto& thread : threads) {
        thread.join();
    }

    std::fputs(report.substr(0, report.find("\n\n") + 1).c_str(), stdout);
    std::printf("sampling and reporting took %.2f s; %lu faults handled; %lu waits ended by EINTR\n",
                took, faults.load(), interrupted.load());

    const Folded folded = ReadFolded(out + ".folded");
    const Folded timed = ReadFolded(timed_out + ".folded");
    const auto percent = [](unsigned long part, unsigned long whole) {
        return whole != 0 ? 100.0 * static_cast<double>(part) / static_cast<double>(whole) : 0.0;
    };
    const auto text = [](const char* format, double value) {
        char buffer[160];
        std::snprintf(buffer, sizeof(buffer), format, value);
        return std::string{buffer};
    };

    const std::string busy = "ProbeBusyLongNa";
    const std::vector<std::string> busy_stack{"ProbeBusy()", "ProbeMiddle("};
    const double hot = percent(folded.Count(busy, {"ProbeBusy()", "ProbeMiddle(", "ProbeHot("}),
                               folded.Count(busy, busy_stack));
    Check(folded.Count(busy) > 0, "a name over 15 characters finds its thread");
    Check(percent(folded.Count(busy, busy_stack), folded.Count(busy)) > 99,
          text("busy stacks are whole: %.1f%%", percent(folded.Count(busy, busy_stack),
                                                        folded.Count(busy))));
    Check(hot > 70 && hot < 80, text("the 75%% leaf has %.1f%%", hot));
    Check(folded.Count(busy + " (waiting)") < folded.Count(busy) / 50,
          "a busy thread isn't counted as waiting");

    const unsigned long asleep = folded.Count("ProbeSleeper (waiting)");
    const double whole = percent(
        folded.Count("ProbeSleeper (waiting)", {"ProbeSleep()", "ProbeSleepInner()"}), asleep);
    Check(asleep > 0 && folded.Count("ProbeSleeper") < 3, "a sleeping thread is only waiting");
    Check(whole > 99, text("sleeping stacks are whole: %.1f%%", whole));

    const unsigned long mixed_on = timed.Count("ProbeMixed");
    const unsigned long mixed_off = timed.Count("ProbeMixed (waiting)");
    const double waiting = percent(mixed_off, mixed_on + mixed_off);
    Check(waiting > 30 && waiting < 50, text("6 ms work, 4 ms wait: %.1f%% waiting", waiting));
    const double mixed_named =
        percent(timed.Count("ProbeMixed", {"ProbeMixed()", "ProbeSpinFor("}), mixed_on);
    Check(mixed_named > 95, text("its work is under ProbeSpinFor: %.1f%%", mixed_named));
    const double wait_named =
        percent(timed.Count("ProbeMixed (waiting)", {"ProbeMixed()", "ProbeWaitFor("}), mixed_off);
    Check(wait_named > 95, text("its waits are under ProbeWaitFor: %.1f%%", wait_named));

    const double jit = percent(folded.Count("ProbeJit", {"(jit)"}), folded.Count("ProbeJit"));
    Check(jit > 99, text("generated code ends its stacks: %.1f%%", jit));
    Check(faults > 100, "SIGSEGV handling went on");
    const double on_fiber =
        percent(folded.Count("ProbeFiber", {"ProbeFiberWork()"}), folded.Count("ProbeFiber"));
    Check(on_fiber > 99, text("fiber stacks: %.1f%%", on_fiber));
    const double allocating =
        percent(folded.Count("ProbeAllocator", {"ProbeAllocate()"}), folded.Count("ProbeAllocator"));
    Check(allocating > 95, text("stacks through malloc: %.1f%%", allocating));
    const double loading =
        percent(folded.Count("ProbeLoader", {"ProbeLoad()"}), folded.Count("ProbeLoader"));
    Check(loading > 90, text("stacks through dlopen and throw: %.1f%%", loading));
    Check(report.find("ProbeBrief") != std::string::npos, "a thread that ends is reported");

    // Something else takes the signal: the sampler moves to another and leaves it alone.
    struct sigaction taken{};
    taken.sa_handler = [](int) { taken_signals.fetch_add(1); };
    sigaction(SIGPROF, &taken, nullptr);
    stop = false;
    std::thread again{Named, "ProbeAgain", ProbeBusy};
    std::this_thread::sleep_for(std::chrono::milliseconds{50});
    const std::string moved_out = out + ".moved.txt";
    Nx2Sampler::Sample("ProbeAgain", 1.0, moved_out);
    stop = true;
    again.join();
    struct sigaction now{};
    sigaction(SIGPROF, nullptr, &now);
    Check(now.sa_handler == taken.sa_handler && taken_signals == 0,
          "a SIGPROF handler of another library stays and isn't called");
    Check(ReadFolded(moved_out + ".folded").Count("ProbeAgain", {"ProbeBusy()"}) > 0,
          "sampling works on another signal");
    std::printf("%d failed\n", failures);
    return failures;
}
