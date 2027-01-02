// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "common/nx2_sampler.h"

#if defined(__linux__) && defined(__x86_64__) && !defined(__ANDROID__)

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <set>
#include <thread>
#include <tuple>
#include <unordered_map>

#include <dirent.h>
#include <elf.h>
#include <fcntl.h>
#include <link.h>
#include <pthread.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <ucontext.h>
#include <unistd.h>

#include "common/code_module.h"
#include "common/demangle.h"
#include "common/nx2_unwind.h"

// No thread is ever held: a sampled thread runs a short signal handler that copies its registers
// and the top of its stack, and goes on. Unwinding, which allocates and takes the loader's lock,
// happens on the sampler thread from the copy. A sleeping thread gets no signal: /proc gives its
// stack pointer, and the sampler reads its stack from outside.
namespace Nx2Sampler {
namespace {

constexpr size_t MaxDepth = 64;
constexpr size_t StackBytes = 64 * 1024;
constexpr size_t PageBytes = 4096;
/// The bytes below the stack pointer that are still the function's (the ABI's red zone, which a
/// signal frame skips). Copies start there: at the end of a function, GCC's unwind data finds
/// registers in the slots just popped.
constexpr size_t RedZone = 128;
constexpr size_t MaxNameLength = 15; ///< the kernel cuts thread names to this
constexpr long PeriodNs = 1'000'000;
/// Signals to sleeping threads for each thread and report, see Target::sites.
constexpr unsigned MaxSiteSignals = 64;

enum class SlotState : uint32_t {
    Idle,
    Armed, ///< the thread has a signal pending; the slot is the handler's
    Done,
};

struct Slot {
    std::atomic<SlotState> state{SlotState::Idle};
    /// From here to the thread pointer is the thread's own stack, see Sampler::LearnStack. 0: unknown.
    uint64_t own_stack = 0;
    uint64_t thread_pointer = 0;
    std::array<uint64_t, Unwind::RegCount> registers;
    size_t stack_size;
    /// From RedZone below the stack pointer.
    std::array<unsigned char, StackBytes> stack;
};

pid_t process_id = 0;

/// Copies this process's memory at `address` without a fault if some of it isn't mapped: the copy
/// ends there. Async-signal-safe: one system call.
size_t CopyMemory(uint64_t address, unsigned char* out, size_t size) {
    // The kernel stops at the first range it can't read, so each page is its own.
    std::array<iovec, StackBytes / PageBytes + 1> pages;
    size_t count = 0;
    for (size_t done = 0; done < size && count < pages.size(); ++count) {
        const size_t length = (std::min)(size - done, PageBytes - (address + done) % PageBytes);
        pages[count] = {reinterpret_cast<void*>(address + done), length};
        done += length;
    }
    const iovec local{out, size};
    const ssize_t copied = process_vm_readv(process_id, &local, 1, pages.data(), count, 0);
    return copied > 0 ? static_cast<size_t>(copied) : 0;
}

// Async-signal-safe: no locks and no allocation. CopyMemory waits while another thread changes the
// address space, which the emulator does all the time, so it only serves stacks that aren't known
// to be the thread's own (a guest thread's fiber, the main thread).
void OnSignal(int, siginfo_t* info, void* raw_context) {
    if (info->si_code != SI_QUEUE || info->si_pid != process_id) {
        return;
    }
    const int saved_errno = errno;
    auto& slot = *static_cast<Slot*>(info->si_value.sival_ptr);
    const greg_t* const from = static_cast<const ucontext_t*>(raw_context)->uc_mcontext.gregs;
    // In DWARF order.
    constexpr std::array<int, Unwind::RegCount> order{
        REG_RAX, REG_RDX, REG_RCX, REG_RBX, REG_RSI, REG_RDI, REG_RBP, REG_RSP, REG_R8,
        REG_R9,  REG_R10, REG_R11, REG_R12, REG_R13, REG_R14, REG_R15, REG_RIP};
    for (size_t i = 0; i < order.size(); ++i) {
        slot.registers[i] = static_cast<uint64_t>(from[order[i]]);
    }
    const uint64_t sp = slot.registers[Unwind::RegSp];
    slot.thread_pointer = reinterpret_cast<uint64_t>(__builtin_thread_pointer());
    if (slot.own_stack != 0 && sp >= slot.own_stack && sp < slot.thread_pointer) {
        slot.stack_size = (std::min)(slot.thread_pointer - sp + RedZone, slot.stack.size());
        std::memcpy(slot.stack.data(), reinterpret_cast<const void*>(sp - RedZone),
                    slot.stack_size);
    } else {
        slot.stack_size = CopyMemory(sp - RedZone, slot.stack.data(), slot.stack.size());
    }
    slot.state.store(SlotState::Done, std::memory_order_release);
    errno = saved_errno;
}

bool SendSignal(pid_t tid, int signal, Slot& slot) {
    siginfo_t info{};
    info.si_code = SI_QUEUE;
    info.si_pid = process_id;
    info.si_uid = getuid();
    info.si_value.sival_ptr = &slot;
    slot.state.store(SlotState::Armed, std::memory_order_release);
    if (syscall(SYS_rt_tgsigqueueinfo, process_id, tid, signal, &info) == 0) {
        return true;
    }
    slot.state.store(SlotState::Idle, std::memory_order_relaxed);
    return false;
}

/// Installs the handler on a signal nothing else in the process uses and returns it, 0 if there is
/// none. SIGPROF is free in this program: dynarmic takes SIGSEGV (and NCE SIGSEGV, SIGBUS, SIGILL
/// and SIGUSR2), Qt's front end SIGINT and SIGTERM. The handler stays installed: a signal that
/// lands late would otherwise end the process.
int TakeSignal() {
    static int current = 0;
    const auto handler_of = [](int signal) {
        struct sigaction action{};
        return sigaction(signal, nullptr, &action) == 0 ? action
                                                        : (action.sa_handler = SIG_IGN, action);
    };
    if (current != 0 && handler_of(current).sa_sigaction == OnSignal) {
        return current;
    }
    current = 0;
    for (int signal = SIGPROF; signal != 0;
         signal = signal == SIGPROF ? SIGRTMAX : (signal > SIGRTMIN ? signal - 1 : 0)) {
        if (handler_of(signal).sa_handler != SIG_DFL) {
            continue;
        }
        struct sigaction action{};
        action.sa_sigaction = OnSignal;
        // SA_ONSTACK: a thread with an alternate stack may be on a small one.
        action.sa_flags = SA_SIGINFO | SA_RESTART | SA_ONSTACK;
        sigemptyset(&action.sa_mask);
        if (sigaction(signal, &action, nullptr) == 0) {
            current = signal;
            break;
        }
    }
    if (current != 0) {
        // Run it here first, both ways it copies: a first call to a library function goes through
        // the loader, which must not happen inside a handler. Leaked if this thread blocks the
        // signal, as it may land later.
        auto* const slot = new Slot;
        for (int run = 0; run < 2; ++run) {
            SendSignal(gettid(), current, *slot);
            if (slot->state.load(std::memory_order_acquire) != SlotState::Done) {
                break; // no handler ran, so there are no registers
            }
            slot->own_stack = slot->registers[Unwind::RegSp] - StackBytes / 2;
        }
        if (slot->state.load() != SlotState::Armed) {
            delete slot;
        }
    }
    return current;
}

struct Counts {
    unsigned running = 0;
    unsigned waiting = 0;
};

/// A place the thread sleeps at, for walks that need its frame pointer.
struct Site {
    uint64_t sp;
    uint64_t bp;
    std::array<uint64_t, 2> words; ///< what bp points at: the caller's frame pointer and address
};

struct SchedulerTimes {
    unsigned long long running = 0;
    unsigned long long ready = 0; ///< waiting for a core
};

struct Target {
    pid_t tid;
    std::string name;
    bool alive = true;
    bool blocks_signal = false;
    int syscall_file = -1;
    int stat_file = -1;
    std::unique_ptr<Slot> slot = std::make_unique<Slot>();
    /// The slot was armed for a sleeping thread at this stack pointer; 0 for a running one.
    uint64_t armed_sp = 0;
    Counts armed;               ///< samples the armed slot's stack stands for
    unsigned site_signals = 0;
    std::vector<Site> sites;
    unsigned foreign_stacks = 0; ///< failed LearnStack calls
    SchedulerTimes before;
    SchedulerTimes after;

    std::map<std::vector<uint64_t>, Counts> stacks;
    Counts cut;        ///< walks that didn't reach the thread's first frame or the JIT
    Counts unanswered; ///< samples whose signal never ran
};

std::string ReadFile(int file) {
    std::array<char, 512> text;
    const ssize_t length = pread(file, text.data(), text.size(), 0);
    return {text.data(), static_cast<size_t>((std::max<ssize_t>)(length, 0))};
}

std::string ReadFile(const std::string& path) {
    std::string text;
    if (std::FILE* const file = std::fopen(path.c_str(), "re")) {
        std::array<char, 4096> part;
        while (const size_t length = std::fread(part.data(), 1, part.size(), file)) {
            text.append(part.data(), length);
        }
        std::fclose(file);
    }
    return text;
}

std::string TaskPath(pid_t tid, const char* name) {
    return "/proc/self/task/" + std::to_string(tid) + "/" + name;
}

SchedulerTimes ReadTimes(pid_t tid) {
    SchedulerTimes times;
    std::sscanf(ReadFile(TaskPath(tid, "schedstat")).c_str(), "%llu %llu", &times.running,
                &times.ready);
    return times;
}

double EnvSeconds(const char* name, double fallback) {
    const char* text = std::getenv(name);
    return text != nullptr ? std::strtod(text, nullptr) : fallback;
}

std::vector<std::string> SplitNames(const char* text) {
    std::vector<std::string> names;
    std::string current;
    for (const char* c = text; *c != '\0'; ++c) {
        if (*c == ',') {
            names.push_back(current);
            current.clear();
        } else {
            current += *c;
        }
    }
    if (!current.empty()) {
        names.push_back(current);
    }
    return names;
}

/// `thread_name` is what the kernel kept, so a pattern is cut the same way.
bool Matches(const std::string& thread_name, const std::vector<std::string>& patterns) {
    return std::any_of(patterns.begin(), patterns.end(), [&](const std::string& pattern) {
        if (!pattern.empty() && pattern.back() == '*') {
            const size_t length = (std::min)(pattern.size() - 1, MaxNameLength);
            return thread_name.compare(0, length, pattern, 0, length) == 0;
        }
        return !pattern.empty() && thread_name == pattern.substr(0, MaxNameLength);
    });
}

std::vector<Target> FindThreads(const std::vector<std::string>& patterns, int signal) {
    std::vector<Target> targets;
    DIR* const directory = opendir("/proc/self/task");
    if (directory == nullptr) {
        return targets;
    }
    const pid_t self = gettid();
    while (const dirent* const entry = readdir(directory)) {
        const pid_t tid = std::atoi(entry->d_name);
        if (tid <= 0 || tid == self) {
            continue;
        }
        std::string name = ReadFile(TaskPath(tid, "comm"));
        if (!name.empty() && name.back() == '\n') {
            name.pop_back();
        }
        if (!Matches(name, patterns)) {
            continue;
        }
        Target& target = targets.emplace_back();
        target.tid = tid;
        target.name = name;
        target.syscall_file = open(TaskPath(tid, "syscall").c_str(), O_RDONLY | O_CLOEXEC);
        target.stat_file = open(TaskPath(tid, "stat").c_str(), O_RDONLY | O_CLOEXEC);
        const std::string status = ReadFile(TaskPath(tid, "status"));
        if (const size_t at = status.find("SigBlk:"); at != std::string::npos) {
            const uint64_t blocked = std::strtoull(status.c_str() + at + 7, nullptr, 16);
            target.blocks_signal = (blocked >> (signal - 1) & 1) != 0;
        }
    }
    closedir(directory);
    std::sort(targets.begin(), targets.end(), [](const Target& a, const Target& b) {
        return std::tie(a.name, a.tid) < std::tie(b.name, b.tid);
    });
    return targets;
}

class Sampler {
public:
    Sampler(std::vector<Target>& targets_, int signal_) : targets{targets_}, signal{signal_} {}

    void Run(double seconds) {
        std::minstd_rand random{static_cast<unsigned>(process_id)};
        // Around the period rather than on it, so that work with a period of its own isn't always
        // sampled at the same point.
        std::uniform_int_distribution<long> step{PeriodNs * 3 / 4, PeriodNs * 5 / 4};
        timespec next{};
        clock_gettime(CLOCK_MONOTONIC, &next);
        const double start = Seconds(next);
        for (Target& target : targets) {
            target.before = ReadTimes(target.tid);
        }
        for (unsigned tick = 0;; ++tick) {
            if (tick % 1024 == 1023) {
                modules.Refresh();
            }
            for (Target& target : targets) {
                if (target.alive) {
                    Tick(target);
                }
            }
            next.tv_nsec += step(random);
            if (next.tv_nsec >= 1'000'000'000) {
                next.tv_nsec -= 1'000'000'000;
                ++next.tv_sec;
            }
            timespec now{};
            clock_gettime(CLOCK_MONOTONIC, &now);
            if (Seconds(now) - start >= seconds) {
                break;
            }
            if (Seconds(now) >= Seconds(next)) {
                // Behind: drop the missed samples rather than catching up in a burst.
                next = now;
                sched_yield();
                continue;
            }
            clock_nanosleep(CLOCK_MONOTONIC, TIMER_ABSTIME, &next, nullptr);
        }
        for (Target& target : targets) {
            if (target.alive) {
                target.after = ReadTimes(target.tid);
            }
        }
        // The last signals: a thread inside a long system call answers when that returns.
        for (int wait = 0; wait < 100; ++wait) {
            bool armed = false;
            for (Target& target : targets) {
                Harvest(target);
                armed |= target.slot->state.load() == SlotState::Armed && target.alive;
            }
            if (!armed) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds{1});
        }
        for (Target& target : targets) {
            // Looked at once: a handler that finishes after this counts as unanswered.
            if (target.slot->state.load() != SlotState::Armed) {
                Harvest(target);
            } else {
                target.unanswered.running += target.armed.running;
                target.unanswered.waiting += target.armed.waiting;
                // The handler may still write to it.
                static_cast<void>(target.slot.release());
            }
        }
    }

    Unwind::Modules modules;

private:
    static double Seconds(const timespec& time) {
        return static_cast<double>(time.tv_sec) + static_cast<double>(time.tv_nsec) * 1e-9;
    }

    struct State {
        bool alive = false;
        bool running = false;
        uint64_t sp = 0; ///< 0 when a sleeping thread's isn't known
        uint64_t ip = 0;
        std::string text;
    };

    /// /proc/self/task/<tid>/syscall: "running", or the system call, its arguments, and the
    /// user-mode stack pointer and instruction pointer of a thread that sleeps.
    static State ReadState(const Target& target) {
        State state;
        state.text = ReadFile(target.syscall_file);
        if (!state.text.empty()) {
            state.alive = true;
            state.running = state.text.starts_with("running");
            if (!state.running) {
                const size_t ip = state.text.rfind(' ');
                const size_t sp = ip != std::string::npos && ip != 0
                                      ? state.text.rfind(' ', ip - 1)
                                      : std::string::npos;
                if (sp != std::string::npos) {
                    state.sp = std::strtoull(state.text.c_str() + sp, nullptr, 16);
                    state.ip = std::strtoull(state.text.c_str() + ip, nullptr, 16);
                }
            }
            return state;
        }
        // A kernel without that file: the state letter alone, after "<tid> (<name>) ".
        const std::string stat = ReadFile(target.stat_file);
        const size_t name_end = stat.rfind(')');
        if (name_end != std::string::npos && name_end + 2 < stat.size()) {
            const char letter = stat[name_end + 2];
            state.alive = letter != 'X' && letter != 'Z';
            state.running = letter == 'R';
        }
        return state;
    }

    /// Finds out whether everything from the stack pointer to the thread pointer is one stack. The
    /// C library puts a thread's control block, which the thread pointer points at, at the top of
    /// its stack, and a guard page that can't be read at the bottom. So if every page between the
    /// two can be read, they are the same stack, which stays mapped while the thread runs.
    static void LearnStack(Target& target) {
        Slot& slot = *target.slot;
        const uint64_t sp = slot.registers[Unwind::RegSp];
        const uint64_t top = slot.own_stack != 0 ? slot.own_stack : slot.thread_pointer;
        constexpr uint64_t MaxStack = 64 * 1024 * 1024;
        constexpr unsigned MaxTries = 16; // a fiber fails each time
        if (target.tid == getpid()) {
            return; // the main thread's stack has no guard page below its control block
        }
        if (sp >= top || top - sp > MaxStack || target.foreign_stacks >= MaxTries) {
            return;
        }
        // The handler copies from RedZone below the stack pointer.
        for (uint64_t at = sp - RedZone; at < top; at = (at / PageBytes + 1) * PageBytes) {
            unsigned char byte;
            if (CopyMemory(at, &byte, 1) != 1) {
                ++target.foreign_stacks;
                return;
            }
        }
        slot.own_stack = sp;
    }

    static constexpr const char* CopyCall = "310 "; ///< process_vm_readv in ReadState's text

    void Tick(Target& target) {
        Harvest(target);
        const State state = ReadState(target);
        if (!state.alive) {
            target.alive = false;
            return;
        }
        if (state.text.starts_with(CopyCall)) {
            return; // the handler waits in CopyMemory: neither the thread's work nor its wait
        }
        if (target.slot->state.load(std::memory_order_relaxed) == SlotState::Armed) {
            // Still inside a system call since the last sample: its stack stands for this one too.
            ++(state.running ? target.armed.running : target.armed.waiting);
            return;
        }
        Harvest(target); // the handler may have finished since the first look
        if (state.running) {
            Arm(target, 0);
            return;
        }
        if (state.sp == 0) {
            Add(target, {}, {0, 1}, Unwind::Stop::NoStack);
            return;
        }
        const size_t size = CopyMemory(state.sp - RedZone, copy.data(), copy.size());
        if (ReadState(target).text != state.text) {
            // It ran while its stack was read, so only where it slept is certain.
            Add(target, {state.ip}, {0, 1}, Unwind::Stop::NoStack);
            return;
        }
        const Unwind::Stack stack{state.sp - RedZone, size, copy.data()};
        Unwind::Registers registers;
        registers.Set(Unwind::RegSp, state.sp);
        registers.Set(Unwind::RegIp, state.ip);
        Unwind::Stop stop = Unwind::Walk(modules, registers, stack, MaxDepth, frames);
        if (stop == Unwind::Stop::NoRegister) {
            // Libraries built with frame pointers (glibc and Mesa on most distributions) need the
            // frame pointer, which /proc doesn't give. The thread is asked for it once for each
            // place it sleeps at; what it points at tells whether it still holds.
            for (const Site& site : target.sites) {
                std::array<uint64_t, 2> words;
                if (site.sp == state.sp && stack.Read(site.bp, words[0]) &&
                    stack.Read(site.bp + 8, words[1]) && words == site.words) {
                    registers.Set(Unwind::RegBp, site.bp);
                    stop = Unwind::Walk(modules, registers, stack, MaxDepth, frames);
                    break;
                }
            }
            if (stop == Unwind::Stop::NoRegister && !registers.Has(Unwind::RegBp) &&
                target.site_signals < MaxSiteSignals && !target.blocks_signal) {
                ++target.site_signals;
                Arm(target, state.sp);
                return;
            }
        }
        Add(target, frames, {0, 1}, stop);
    }

    void Arm(Target& target, uint64_t sleeping_sp) {
        target.armed = sleeping_sp != 0 ? Counts{0, 1} : Counts{1, 0};
        target.armed_sp = sleeping_sp;
        if (target.blocks_signal) {
            target.unanswered.running += target.armed.running;
            return;
        }
        if (!SendSignal(target.tid, signal, *target.slot)) {
            target.alive = errno != ESRCH;
            target.unanswered.running += target.armed.running;
            target.unanswered.waiting += target.armed.waiting;
        }
    }

    /// Takes the stack a signal handler left.
    void Harvest(Target& target) {
        Slot& slot = *target.slot;
        if (slot.state.load(std::memory_order_acquire) != SlotState::Done) {
            return;
        }
        Unwind::Registers registers;
        registers.value = slot.registers;
        registers.valid = (1U << Unwind::RegCount) - 1;
        const uint64_t sp = registers.value[Unwind::RegSp];
        const Unwind::Stack stack{sp - RedZone, slot.stack_size, slot.stack.data()};
        const Unwind::Stop stop = Unwind::Walk(modules, registers, stack, MaxDepth, frames);
        if (target.armed_sp != 0) {
            if (target.armed_sp != sp) {
                // It woke before the signal: what it does now isn't the wait.
                target.armed = {target.armed.running + target.armed.waiting, 0};
            } else {
                Site site{sp, registers.value[Unwind::RegBp], {}};
                if (stack.Read(site.bp, site.words[0]) && stack.Read(site.bp + 8, site.words[1])) {
                    target.sites.push_back(site);
                }
            }
        }
        Add(target, frames, target.armed, stop);
        LearnStack(target);
        slot.state.store(SlotState::Idle, std::memory_order_relaxed);
    }

    static void Add(Target& target, const std::vector<uint64_t>& stack, Counts counts,
                    Unwind::Stop stop) {
        Counts& total = target.stacks[stack];
        total.running += counts.running;
        total.waiting += counts.waiting;
        if (stop != Unwind::Stop::End && stop != Unwind::Stop::Generated) {
            target.cut.running += counts.running;
            target.cut.waiting += counts.waiting;
        }
    }

    std::vector<Target>& targets;
    int signal;
    std::vector<unsigned char> copy = std::vector<unsigned char>(StackBytes);
    std::vector<uint64_t> frames;
};

/// The function symbols of one ELF file: .symtab, or .dynsym (exported functions) once stripped.
class SymbolTable {
public:
    explicit SymbolTable(const Unwind::Module& module) {
        if (module.path.empty()) {
            // The vdso is a complete ELF file in memory.
            Parse(reinterpret_cast<const unsigned char*>(module.begin), module.end - module.begin);
            return;
        }
        const int file = open(module.path.c_str(), O_RDONLY | O_CLOEXEC);
        struct stat status{};
        if (file >= 0 && fstat(file, &status) == 0 && status.st_size > 0) {
            const auto size = static_cast<size_t>(status.st_size);
            void* const data = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, file, 0);
            if (data != MAP_FAILED) {
                Parse(static_cast<const unsigned char*>(data), size);
                munmap(data, size);
            }
        }
        if (file >= 0) {
            close(file);
        }
    }

    const std::string* Find(uint64_t address) const {
        auto next = std::upper_bound(
            symbols.begin(), symbols.end(), address,
            [](uint64_t value, const Symbol& symbol) { return value < symbol.start; });
        if (next == symbols.begin() || address >= std::prev(next)->end) {
            return nullptr;
        }
        return &std::prev(next)->name;
    }

private:
    struct Symbol {
        uint64_t start;
        uint64_t end;
        std::string name;
    };

    void Parse(const unsigned char* data, size_t size) {
        const auto fits = [size](uint64_t offset, uint64_t bytes) {
            return offset <= size && bytes <= size - offset;
        };
        ElfW(Ehdr) header;
        if (size < sizeof(header)) {
            return;
        }
        std::memcpy(&header, data, sizeof(header));
        if (std::memcmp(header.e_ident, ELFMAG, SELFMAG) != 0 ||
            header.e_shentsize != sizeof(ElfW(Shdr)) ||
            !fits(header.e_shoff, uint64_t{header.e_shnum} * sizeof(ElfW(Shdr)))) {
            return;
        }
        std::vector<ElfW(Shdr)> sections(header.e_shnum);
        std::memcpy(sections.data(), data + header.e_shoff,
                    sections.size() * sizeof(ElfW(Shdr)));
        for (const auto wanted : {SHT_SYMTAB, SHT_DYNSYM}) {
            for (const auto& section : sections) {
                if (section.sh_type != static_cast<uint32_t>(wanted) ||
                    section.sh_link >= sections.size() ||
                    !fits(section.sh_offset, section.sh_size) ||
                    !fits(sections[section.sh_link].sh_offset, sections[section.sh_link].sh_size)) {
                    continue;
                }
                const auto& strings = sections[section.sh_link];
                for (uint64_t at = 0; at + sizeof(ElfW(Sym)) <= section.sh_size;
                     at += sizeof(ElfW(Sym))) {
                    ElfW(Sym) symbol;
                    std::memcpy(&symbol, data + section.sh_offset + at, sizeof(symbol));
                    const auto type = ELF64_ST_TYPE(symbol.st_info);
                    if ((type != STT_FUNC && type != STT_GNU_IFUNC) || symbol.st_value == 0 ||
                        symbol.st_size == 0 || symbol.st_name >= strings.sh_size) {
                        continue;
                    }
                    const auto* const name = reinterpret_cast<const char*>(
                        data + strings.sh_offset + symbol.st_name);
                    symbols.push_back({symbol.st_value, symbol.st_value + symbol.st_size,
                                       {name, strnlen(name, strings.sh_size - symbol.st_name)}});
                }
            }
            if (!symbols.empty()) {
                break;
            }
        }
        std::sort(symbols.begin(), symbols.end(), [](const Symbol& a, const Symbol& b) {
            return std::tie(a.start, a.end, a.name) < std::tie(b.start, b.end, b.name);
        });
    }

    std::vector<Symbol> symbols;
};

std::string Format(const char* format, auto... values) {
    std::array<char, 512> text;
    const int length = std::snprintf(text.data(), text.size(), format, values...);
    return {text.data(), (std::min)(static_cast<size_t>((std::max)(length, 0)), text.size() - 1)};
}

class Symbolizer {
public:
    explicit Symbolizer(const Unwind::Modules& modules_) : modules{modules_} {}

    /// The function holding `address`: its name, or "<module>+<its start>" without a symbol, which
    /// tools/nx2/symbolize.py --samples replaces with the name.
    const std::string& Name(uint64_t address) {
        const auto [it, is_new] = names.try_emplace(address);
        std::string& name = it->second;
        if (!is_new) {
            return name;
        }
        const Unwind::Module* const module = modules.Find(address);
        if (module == nullptr) {
            name = "(jit)";
            return name;
        }
        const auto [table, unread] = tables.try_emplace(module->begin, nullptr);
        if (unread) {
            table->second = std::make_unique<SymbolTable>(*module);
        }
        if (const std::string* const symbol = table->second->Find(address - module->bias)) {
            name = Common::DemangleSymbol(*symbol).substr(0, 160);
            return name;
        }
        const uint64_t start = Unwind::FunctionStart(*module, address);
        name = Describe(*module, start != 0 ? start : address);
        return name;
    }

    std::string Offset(uint64_t address) {
        const Unwind::Module* const module = modules.Find(address);
        return module != nullptr
                   ? Describe(*module, address)
                   : Format("(jit) %#llx", static_cast<unsigned long long>(address));
    }

    /// The build ids of the modules the report names offsets in, as ModuleTable lists them.
    std::string ModuleList() const {
        std::string text = "\nmodules, with their build ID, PDB GUID or UUID:\n";
        for (const auto& [name, id] : build_ids) {
            text += "  " + name + " " + (id.empty() ? "(none)" : id) + "\n";
        }
        return text;
    }

private:
    // Not ModuleTable's: glibc names the program after argv[0], which is the AppImage's file name.
    std::string Describe(const Unwind::Module& module, uint64_t address) {
        if (const auto [it, is_new] = build_ids.try_emplace(module.name); is_new) {
            if (const auto loaded = Common::CodeModuleAt(address)) {
                it->second = loaded->build_id;
            }
        }
        return module.name +
               Format("+%#llx", static_cast<unsigned long long>(address - module.bias));
    }

    const Unwind::Modules& modules;
    std::unordered_map<uint64_t, std::string> names;
    std::map<uint64_t, std::unique_ptr<SymbolTable>> tables;
    std::map<std::string, std::string> build_ids;
};

void ReportThread(const Target& target, unsigned Counts::*kind, Symbolizer& symbolizer,
                  std::string& text) {
    std::map<std::string, unsigned> self;
    std::map<std::string, unsigned> inclusive;
    std::map<std::string, unsigned> self_caller;
    std::map<uint64_t, unsigned> addresses;
    unsigned total = 0;
    unsigned empty = target.unanswered.*kind;
    for (const auto& [stack, counts] : target.stacks) {
        const unsigned count = counts.*kind;
        if (count == 0) {
            continue;
        }
        if (stack.empty()) {
            empty += count;
            continue;
        }
        total += count;
        const std::string& top = symbolizer.Name(stack[0]);
        self[top] += count;
        addresses[stack[0]] += count;
        if (stack.size() > 1) {
            self_caller[top + "  <-  " + symbolizer.Name(stack[1])] += count;
        }
        std::set<std::string> seen;
        for (size_t i = 0; i < stack.size(); ++i) {
            const std::string& name = symbolizer.Name(stack[i]);
            if (seen.insert(name).second) {
                inclusive[name] += count;
            }
        }
    }
    const auto print = [&](const char* title, const std::map<std::string, unsigned>& counts,
                           size_t limit) {
        std::vector<std::pair<unsigned, std::string>> sorted;
        for (const auto& [name, count] : counts) {
            sorted.emplace_back(count, name);
        }
        std::sort(sorted.rbegin(), sorted.rend());
        text += std::string{"-- "} + title + "\n";
        for (size_t i = 0; i < (std::min)(limit, sorted.size()); ++i) {
            text += Format("%6u %5.1f%% ", sorted[i].first,
                           100.0 * sorted[i].first / (std::max)(total, 1U)) +
                    sorted[i].second + "\n";
        }
    };
    text += "=== thread \"" + target.name + "\"" + (kind == &Counts::waiting ? " (waiting)" : "") +
            Format(": %u samples (%u without a stack, %u walks cut short)\n", total + empty, empty,
                   target.cut.*kind);
    print("self (where the thread is)", self, 60);
    std::vector<std::pair<unsigned, uint64_t>> hot;
    for (const auto& [address, count] : addresses) {
        hot.emplace_back(count, address);
    }
    std::sort(hot.rbegin(), hot.rend());
    text += "-- self by instruction (module+offset)\n";
    for (size_t i = 0; i < (std::min<size_t>)(hot.size(), 60); ++i) {
        text += Format("%6u ", hot[i].first) + symbolizer.Offset(hot[i].second) + " " +
                symbolizer.Name(hot[i].second) + "\n";
    }
    print("self <- caller", self_caller, 50);
    print("inclusive (on the stack)", inclusive, 90);
    text += "\n";
}

/// Says so if it fails.
bool WriteFile(const std::string& path, const std::string& text) {
    std::FILE* const file = std::fopen(path.c_str(), "we");
    bool written = file != nullptr && std::fwrite(text.data(), 1, text.size(), file) == text.size();
    int error = errno;
    if (file != nullptr && std::fclose(file) != 0) {
        error = written ? errno : error;
        written = false;
    }
    if (!written) {
        std::fprintf(stderr, "nx2 sampler: can't write %s: %s\n", path.c_str(),
                     std::strerror(error));
    }
    return written;
}

std::string Report(const std::vector<Target>& targets, const Unwind::Modules& modules,
                   const std::string& path) {
    Symbolizer symbolizer{modules};
    std::string text = "=== threads (on CPU and waiting by samples; running and ready by the "
                       "scheduler's clock)\n";
    for (const Target& target : targets) {
        Counts total = target.unanswered;
        for (const auto& [stack, counts] : target.stacks) {
            total.running += counts.running;
            total.waiting += counts.waiting;
        }
        const double all = (std::max)(total.running + total.waiting, 1U);
        text += Format("%-15s (thread %d) %5.1f%% on CPU, %5.1f%% waiting", target.name.c_str(),
                       target.tid, 100.0 * total.running / all, 100.0 * total.waiting / all);
        if (target.alive && target.after.running != 0) {
            text += Format("; %.0f ms running, %.0f ms ready but not running",
                           static_cast<double>(target.after.running - target.before.running) * 1e-6,
                           static_cast<double>(target.after.ready - target.before.ready) * 1e-6);
        }
        text += target.blocks_signal ? "; blocks the sampler's signal: no running stacks" : "";
        text += target.alive ? "\n" : "; ended\n";
    }
    text += "\n";
    for (const Target& target : targets) {
        ReportThread(target, &Counts::running, symbolizer, text);
        ReportThread(target, &Counts::waiting, symbolizer, text);
    }

    // <out>.folded: every distinct stack with its count, root first ("thread;a;b;c count").
    std::map<std::string, unsigned> folded;
    for (const Target& target : targets) {
        for (const auto& [stack, counts] : target.stacks) {
            std::string line;
            for (size_t i = stack.size(); i-- > 0;) {
                line += ";" + symbolizer.Name(stack[i]);
            }
            if (counts.running != 0) {
                folded[target.name + line] += counts.running;
            }
            if (counts.waiting != 0) {
                folded[target.name + " (waiting)" + line] += counts.waiting;
            }
        }
    }
    text += symbolizer.ModuleList();
    std::string stacks;
    for (const auto& [line, count] : folded) {
        stacks += line + " " + std::to_string(count) + "\n";
    }
    const bool report_written = WriteFile(path, text);
    if (WriteFile(path + ".folded", stacks) && report_written) {
        std::fprintf(stderr, "nx2 sampler: report written to %s\n", path.c_str());
    }
    return text;
}

std::string SampleThreads(const std::vector<std::string>& patterns, double seconds,
                          const std::string& out) {
    // One report at a time: a thread can hold one pending signal, and the debug server's `sample`
    // and EDEN_NX2_SAMPLE can overlap.
    static std::mutex mutex;
    std::scoped_lock lock{mutex};
    process_id = getpid();
    const int signal = TakeSignal();
    if (signal == 0) {
        std::fprintf(stderr, "nx2 sampler: no free signal\n");
        return "no free signal";
    }
    std::vector<Target> targets = FindThreads(patterns, signal);
    std::fprintf(stderr, "nx2 sampler: %zu threads match, sampling %.0f s\n", targets.size(),
                 seconds);
    if (targets.empty()) {
        return "no thread matches";
    }
    Sampler sampler{targets, signal};
    sampler.Run(seconds);
    std::string text = Report(targets, sampler.modules, out);
    for (const Target& target : targets) {
        for (const int file : {target.syscall_file, target.stat_file}) {
            if (file >= 0) {
                close(file);
            }
        }
    }
    return text;
}

} // Anonymous namespace

std::string Sample(const char* names, double seconds, const std::string& out) {
    return SampleThreads(SplitNames(names), seconds, out);
}

void StartFromEnvironment() {
    const char* names = std::getenv("EDEN_NX2_SAMPLE");
    if (names == nullptr || *names == '\0') {
        return;
    }
    const char* out = std::getenv("EDEN_NX2_SAMPLE_OUT");
    std::thread{[patterns = SplitNames(names), start = EnvSeconds("EDEN_NX2_SAMPLE_START", 60.0),
                 seconds = EnvSeconds("EDEN_NX2_SAMPLE_SECONDS", 30.0),
                 out = std::string{out != nullptr ? out : "nx2_samples.txt"}] {
        pthread_setname_np(pthread_self(), "Nx2Sampler");
        std::this_thread::sleep_for(std::chrono::duration<double>(start));
        SampleThreads(patterns, seconds, out);
    }}.detach();
}

} // namespace Nx2Sampler

#endif
