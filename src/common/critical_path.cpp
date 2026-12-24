// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <fmt/format.h>

#ifdef ARCHITECTURE_x86_64
#ifdef _MSC_VER
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#endif
#ifdef __linux__
#include <pthread.h>
#endif

#include "common/critical_path.h"
#include "common/critical_path_analysis.h"
#include "common/critical_path_ring.h"
#include "common/fs/file.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/thread.h"
#include "common/thread_cpu_clock.h"

// Guest threads are fibers that move between host threads: a function that keeps the address of a
// thread_local across a switch would write into another thread's ring.
#if defined(_MSC_VER) && !defined(__clang__)
#define CRITICAL_PATH_NOINLINE __declspec(noinline)
#else
#define CRITICAL_PATH_NOINLINE __attribute__((noinline))
#endif

namespace Common::CriticalPath {

namespace {

using Clock = std::chrono::steady_clock;

constexpr auto RecordTime = std::chrono::seconds{4};
constexpr auto Period = std::chrono::seconds{15};
constexpr auto FirstDelay = std::chrono::seconds{20};
constexpr auto CpuSampleTime = std::chrono::milliseconds{1};
/// Threads still in the middle of an event when a recording ends.
constexpr auto SettleTime = std::chrono::milliseconds{20};
constexpr size_t MaxRings = 96;
/// Without a timed test it goes on as long as the game runs.
constexpr size_t MaxResults = 40;
constexpr size_t MaxTraceBytes = 19'000'000;

u64 Ticks() noexcept {
#ifdef ARCHITECTURE_x86_64
    return __rdtsc();
#else
    return static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now().time_since_epoch())
            .count());
#endif
}

struct Ring : EventRing {
    std::string name;
    std::atomic<Role> role{Role::Other};
    std::optional<ThreadCpuClock> cpu;
    std::atomic<bool> alive{true};
    /// The wait the thread is in, for one that is not over when the recording ends.
    std::atomic<u64> open_since{};
    std::atomic<Site> open_site{Site::None};
    // Its thread's own
    u64 pending_since{};
    u16 svc{};
};

struct Shared {
    std::mutex mutex;
    std::vector<std::unique_ptr<Ring>> rings;
    u32 refused{};
    std::map<u32, GuestThread> guests;
    std::array<std::span<const char* const>, static_cast<size_t>(Site::Count)> details{};
};

/// Never destroyed: threads that outlive main's statics still hold rings.
Shared& Get() {
    static Shared* const shared = new Shared;
    return *shared;
}

/// By thread id modulo its size: a set bit was named.
std::array<std::atomic<u32>, 4096> g_guest_known{};

struct CodeSiteSlot {
    std::atomic<const char*> file{};
    std::atomic<u32> line{};
};
std::array<CodeSiteSlot, 512> g_code_sites{};

struct RingHolder {
    Ring* ring{};
    bool refused{};
    ~RingHolder() {
        if (ring != nullptr) {
            ring->alive.store(false, std::memory_order_release);
        }
    }
};
thread_local RingHolder t_ring;

CRITICAL_PATH_NOINLINE Ring* MakeRing() noexcept {
    try {
        auto ring = std::make_unique<Ring>();
        ring->name = "thread";
#ifdef __linux__
        std::array<char, 32> name{};
        if (pthread_getname_np(pthread_self(), name.data(), name.size()) == 0) {
            ring->name = name.data();
        }
#endif
        ring->cpu.emplace();
        Shared& shared = Get();
        std::scoped_lock lock{shared.mutex};
        if (shared.rings.size() >= MaxRings) {
            ++shared.refused;
            t_ring.refused = true;
            return nullptr;
        }
        t_ring.ring = shared.rings.emplace_back(std::move(ring)).get();
        return t_ring.ring;
    } catch (...) {
        t_ring.refused = true;
        return nullptr;
    }
}

CRITICAL_PATH_NOINLINE Ring* CurrentRing() noexcept {
    if (t_ring.ring != nullptr) [[likely]] {
        return t_ring.ring;
    }
    return t_ring.refused ? nullptr : MakeRing();
}

/// Records, analyses and logs, on a thread of its own at a low priority.
class Session {
public:
    Session() : thread{[this] { Loop(); }} {}
    ~Session() {
        stopping.store(true, std::memory_order_relaxed);
        {
            std::scoped_lock lock{mutex};
        }
        changed.notify_all();
        thread.join();
        Detail::g_state.store(0, std::memory_order_relaxed);
    }

    void SetMeasuring(bool on) {
        {
            std::scoped_lock lock{mutex};
            timed = true;
            measuring = on;
            settled.store(!busy, std::memory_order_release);
        }
        changed.notify_all();
    }
    [[nodiscard]] bool Settled() const {
        return settled.load(std::memory_order_acquire);
    }

private:
    /// Whether it may go on recording.
    [[nodiscard]] bool May() const {
        return !stopping.load(std::memory_order_relaxed) && (!timed || measuring);
    }

    void Loop() {
        SetCurrentThreadName("CriticalPath");
        SetCurrentThreadPriority(ThreadPriority::Low);
        std::unique_lock lock{mutex};
        auto next = Clock::now() + FirstDelay;
        while (!stopping.load(std::memory_order_relaxed)) {
            if (timed && !measuring) {
                changed.wait(lock, [this] {
                    return measuring || stopping.load(std::memory_order_relaxed);
                });
                next = Clock::now();
                continue;
            }
            if (changed.wait_until(lock, next, [this] {
                    return (timed && !measuring) || stopping.load(std::memory_order_relaxed);
                })) {
                continue;
            }
            next = Clock::now() + Period;
            busy = true;
            settled.store(false, std::memory_order_release);
            lock.unlock();
            try {
                Once();
            } catch (const std::exception& error) {
                Detail::g_state.store(1, std::memory_order_relaxed);
                LOG_WARNING(Common, "Critical path | recording failed: {}", error.what());
            }
            lock.lock();
            busy = false;
            settled.store(true, std::memory_order_release);
        }
        lock.unlock();
        LogTable("END");
    }

    void Once() {
        Capture recording;
        std::map<const Ring*, std::vector<CpuSample>> cpu;
        std::vector<Ring*> rings;
        const auto list_rings = [&] {
            Shared& shared = Get();
            std::scoped_lock lock{shared.mutex};
            for (size_t i = rings.size(); i < shared.rings.size(); ++i) {
                rings.push_back(shared.rings[i].get());
            }
        };
        list_rings();
        for (Ring* const ring : rings) {
            ring->Mark();
        }
        const auto wall_begin = Clock::now();
        recording.begin = Ticks();
        Detail::g_state.store(2, std::memory_order_relaxed);
        bool whole = true;
        // The CPU times tell work from a thread the OS did not run.
        for (auto until = wall_begin; until < wall_begin + RecordTime; until += CpuSampleTime) {
            std::this_thread::sleep_until(until);
            {
                std::scoped_lock lock{mutex};
                if (!May()) {
                    whole = false;
                    break;
                }
            }
            for (Ring* const ring : rings) {
                if (ring->cpu && ring->alive.load(std::memory_order_acquire)) {
                    if (const auto ns = ring->cpu->Read()) {
                        cpu[ring].push_back({Ticks(), *ns});
                    }
                }
            }
        }
        list_rings();
        std::vector<std::pair<u64, Site>> open;
        for (const Ring* const ring : rings) {
            open.emplace_back(ring->open_since.load(std::memory_order_acquire),
                              ring->open_site.load(std::memory_order_relaxed));
        }
        recording.end = Ticks();
        const auto wall_end = Clock::now();
        Detail::g_state.store(1, std::memory_order_relaxed);
        if (!whole) {
            return;
        }
        std::this_thread::sleep_for(SettleTime);
        recording.ns_per_tick =
            static_cast<double>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(wall_end - wall_begin)
                    .count()) /
            static_cast<double>(recording.end - recording.begin);
        u32 refused = 0;
        {
            Shared& shared = Get();
            std::scoped_lock lock{shared.mutex};
            recording.guests = shared.guests;
            refused = shared.refused;
            for (size_t i = 0; i < rings.size(); ++i) {
                ThreadLog& log = recording.threads.emplace_back();
                log.name = rings[i]->name;
                log.role = rings[i]->role.load(std::memory_order_relaxed);
                log.cpu = std::move(cpu[rings[i]]);
                if (rings[i]->alive.load(std::memory_order_acquire)) {
                    log.open_since = open[i].first;
                    log.open_site = open[i].second;
                }
            }
        }
        size_t events = 0;
        for (size_t i = 0; i < rings.size(); ++i) {
            ThreadLog& log = recording.threads[i];
            rings[i]->Read(recording.begin, recording.end, log);
            events += log.events.size();
        }
        // The newest thread of a role is the one of this game.
        std::erase_if(recording.threads, [](const ThreadLog& log) {
            return log.events.empty() && log.open_since == 0;
        });
        recording.detail = DetailName;
        Result result = Analyse(recording, &stopping);
        if (stopping.load(std::memory_order_relaxed)) {
            return;
        }
        if (result.frames == 0) {
            LOG_INFO(Common, "Critical path | no frames in the last recording");
            return;
        }
        if (refused != 0) {
            LOG_WARNING(Common, "Critical path | {} threads had no room for a log", refused);
        }
        if (results.size() >= MaxResults) {
            results.erase(results.begin());
        }
        results.push_back(std::move(result));
        LogTable(fmt::format("RESULTS after {} recordings, the last with {} events",
                             results.size(), events));
        WriteTrace(recording);
    }

    static std::string DetailName(Site site, u16 detail) {
        if (site == Site::BackJoin || site == Site::BackLend) {
            const CodeSiteSlot& slot = g_code_sites[detail % g_code_sites.size()];
            const char* const file = slot.file.load(std::memory_order_acquire);
            if (file == nullptr) {
                return {};
            }
            std::string_view name{file};
            name.remove_prefix(name.find_last_of("/\\") + 1);
            return fmt::format("{}:{}", name, slot.line.load(std::memory_order_relaxed));
        }
        Shared& shared = Get();
        std::scoped_lock lock{shared.mutex};
        const auto names = shared.details[static_cast<size_t>(site)];
        return detail - 1U < names.size() ? names[detail - 1U] : std::string{};
    }

    void LogTable(std::string_view title) const {
        const auto same = SameScene(results);
        LOG_INFO(Common, "Critical path | {}; of the same scene: {}", title, same.size());
        for (const std::string& line : Table(same)) {
            LOG_INFO(Common, "Critical path | {}", line);
        }
        LOG_INFO(Common, "Critical path | END of table");
    }

    /// Next to the log, over the recording before. Closing the game waits for this thread: it gives
    /// up then, and the recording before stays.
    void WriteTrace(const Capture& recording) const {
        const auto path = FS::GetEdenPath(FS::EdenPath::LogDir) / "critical_path_trace.json";
        const auto partial = FS::GetEdenPath(FS::EdenPath::LogDir) / "critical_path_trace.part";
        const std::string text = ChromeTrace(recording, MaxTraceBytes, &stopping);
        const std::span<const char> bytes{text};
        constexpr size_t Block = 1'000'000;
        bool whole = !text.empty();
        {
            const FS::IOFile file{partial, FS::FileAccessMode::Write, FS::FileType::BinaryFile};
            whole = whole && file.IsOpen();
            for (size_t at = 0; whole && at < bytes.size(); at += Block) {
                const auto block = bytes.subspan(at, std::min(Block, bytes.size() - at));
                whole = !stopping.load(std::memory_order_relaxed) &&
                        file.WriteString(block) == block.size();
            }
        }
        std::error_code error;
        if (whole) {
            std::filesystem::rename(partial, path, error);
        }
        if (!whole || error) {
            std::filesystem::remove(partial, error);
            if (!stopping.load(std::memory_order_relaxed)) {
                LOG_WARNING(Common, "Critical path | could not write {}",
                            FS::PathToUTF8String(path));
            }
            return;
        }
        LOG_INFO(Common, "Critical path | trace of the last recording written to {} ({} MB)",
                 FS::PathToUTF8String(path), text.size() / 1'000'000);
    }

    std::mutex mutex;
    std::condition_variable changed;
    std::atomic<bool> stopping{};
    std::atomic<bool> settled{true};
    bool timed{};
    bool measuring{};
    bool busy{};
    std::vector<Result> results;
    std::thread thread; ///< Last: it uses every member above
};

std::mutex g_session_mutex;
std::unique_ptr<Session> g_session;

} // Anonymous namespace

namespace Detail {

CRITICAL_PATH_NOINLINE u64 BeginWait(Site site) noexcept {
    Ring* const ring = CurrentRing();
    if (ring == nullptr) {
        return 0;
    }
    const u64 now = Ticks();
    ring->open_site.store(site, std::memory_order_relaxed);
    ring->open_since.store(now, std::memory_order_release);
    return now;
}

CRITICAL_PATH_NOINLINE void EndWait(Site site, u64 start, u64 value, u16 detail) noexcept {
    Ring* const ring = CurrentRing();
    if (ring == nullptr) {
        return;
    }
    ring->open_since.store(0, std::memory_order_relaxed);
    if (Recording()) {
        const u64 now = Ticks();
        ring->Push({now, value, static_cast<u32>(std::min<u64>(now - start, ~u32{0})),
                    Event::Kind::Wait, static_cast<u8>(site), detail});
    }
}

CRITICAL_PATH_NOINLINE u64 BeginWork() noexcept {
    return Ticks();
}

CRITICAL_PATH_NOINLINE void EndWork(Site site, u64 start, u64 value) noexcept {
    Ring* const ring = Recording() ? CurrentRing() : nullptr;
    if (ring != nullptr) {
        const u64 now = Ticks();
        ring->Push({now, value, static_cast<u32>(std::min<u64>(now - start, ~u32{0})),
                    Event::Kind::Work, static_cast<u8>(site), 0});
    }
}

CRITICAL_PATH_NOINLINE void Push(Event::Kind kind, u8 id, u64 value, u16 detail) noexcept {
    if (Ring* const ring = CurrentRing()) {
        ring->Push({Ticks(), value, 0, kind, id, detail});
    }
}

CRITICAL_PATH_NOINLINE void PushSignal(Channel channel, u64 value, u64 time) noexcept {
    if (Ring* const ring = CurrentRing()) {
        ring->Push({time, value, 0, Event::Kind::Signal, static_cast<u8>(channel), 0});
    }
}

u64 Now() noexcept {
    return Ticks();
}

CRITICAL_PATH_NOINLINE void SetPending() noexcept {
    Ring* const ring = CurrentRing();
    if (ring != nullptr && ring->pending_since == 0) {
        ring->pending_since = Ticks();
        ring->open_site.store(Site::FrontPendingWord, std::memory_order_relaxed);
        ring->open_since.store(ring->pending_since, std::memory_order_release);
    }
}

CRITICAL_PATH_NOINLINE void EndPending(Site site, u64 value) noexcept {
    Ring* const ring = CurrentRing();
    if (ring != nullptr && ring->pending_since != 0) {
        const u64 start = std::exchange(ring->pending_since, 0);
        EndWait(site, start, value, 0);
    }
}

CRITICAL_PATH_NOINLINE void SetSvc(u32 svc) noexcept {
    if (Ring* const ring = CurrentRing()) {
        ring->svc = static_cast<u16>(svc);
    }
}

CRITICAL_PATH_NOINLINE void GuestWaits(u32 thread) noexcept {
    if (Ring* const ring = CurrentRing()) {
        ring->Push({Ticks(), thread, 0, Event::Kind::GuestWait, 0, ring->svc});
    }
}

} // namespace Detail

void StartSession() {
    const char* const value = std::getenv("EDEN_NX2_CRITICAL_PATH");
    std::scoped_lock lock{g_session_mutex};
    if (g_session != nullptr || value == nullptr || std::strcmp(value, "1") != 0) {
        return;
    }
    {
        // The threads of the last session are gone: so are their rings.
        Shared& shared = Get();
        std::scoped_lock shared_lock{shared.mutex};
        std::erase_if(shared.rings, [](const std::unique_ptr<Ring>& ring) {
            return !ring->alive.load(std::memory_order_acquire);
        });
        shared.guests.clear();
        shared.refused = 0;
        for (auto& known : g_guest_known) {
            known.store(0, std::memory_order_relaxed);
        }
    }
    LOG_INFO(Common, "Critical path | on: records {} s at a time", RecordTime.count());
    Detail::g_state.store(1, std::memory_order_relaxed);
    g_session = std::make_unique<Session>();
}

void StopSession() {
    std::scoped_lock lock{g_session_mutex};
    g_session.reset();
}

void SetMeasuring(bool on) {
    std::scoped_lock lock{g_session_mutex};
    if (g_session != nullptr) {
        g_session->SetMeasuring(on);
    }
}

bool Settled() {
    std::scoped_lock lock{g_session_mutex};
    return g_session == nullptr || g_session->Settled();
}

void StartRecordingForTest(bool on) {
    Detail::g_state.store(on ? 2 : 0, std::memory_order_seq_cst);
}

std::vector<Event> TakeEventsForTest() {
    ThreadLog log;
    if (const Ring* const ring = CurrentRing()) {
        ring->Read(1, ~u64{0}, log);
    }
    return std::move(log.events);
}

void NameThread(Role role) {
    if (Enabled()) {
        if (Ring* const ring = CurrentRing()) {
            ring->role.store(role, std::memory_order_relaxed);
        }
    }
}

void NameGuestThread(u32 thread, std::string name, bool application) {
    Shared& shared = Get();
    std::scoped_lock lock{shared.mutex};
    shared.guests[thread] = {std::move(name), application};
    g_guest_known[thread % g_guest_known.size()].store(thread, std::memory_order_relaxed);
}

bool GuestThreadKnown(u32 thread) noexcept {
    return g_guest_known[thread % g_guest_known.size()].load(std::memory_order_relaxed) == thread;
}

void NameDetails(Site site, std::span<const char* const> names) {
    Shared& shared = Get();
    std::scoped_lock lock{shared.mutex};
    shared.details[static_cast<size_t>(site)] = names;
}

u16 CodeSite(const std::source_location& site) noexcept {
    const u32 line = site.line();
    const auto file = reinterpret_cast<std::uintptr_t>(site.file_name());
    size_t at = (static_cast<size_t>(file >> 3) * 31 + line) % g_code_sites.size();
    for (size_t probe = 0; probe < 32; ++probe, at = (at + 1) % g_code_sites.size()) {
        CodeSiteSlot& slot = g_code_sites[at];
        const char* const known = slot.file.load(std::memory_order_acquire);
        // Only the back makes these. 0 means no detail.
        if (at != 0 && known == site.file_name() &&
            slot.line.load(std::memory_order_relaxed) == line) {
            return static_cast<u16>(at);
        }
        if (at != 0 && known == nullptr) {
            slot.line.store(line, std::memory_order_relaxed);
            slot.file.store(site.file_name(), std::memory_order_release);
            return static_cast<u16>(at);
        }
    }
    return 0;
}

} // namespace Common::CriticalPath
