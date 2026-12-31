// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <deque>
#include <memory>
#include <random>
#include <vector>

#include "common/alignment.h"
#include "common/scope_exit.h"
#include "video_core/renderer_vulkan/nvn/nvn_cpu_landings.h"
#include "video_core/renderer_vulkan/nvn/nvn_owed_landing.h"
#include "video_core/renderer_vulkan/nvn/nvn_readback_order.h"

using Vulkan::Nvn::BackingPages;
using Vulkan::Nvn::CpuLandings;
using Vulkan::Nvn::GroupWrites;
using Vulkan::Nvn::KeepLastWrites;
using Vulkan::Nvn::OwedIndex;
using Vulkan::Nvn::OwedLanding;
using Vulkan::Nvn::ReadbackWrite;

namespace {

constexpr u64 Page = OwedLanding::PageSize;
constexpr u64 Unit = 512;
constexpr u64 MinSize = 2 * Page;

/// Every way that a pool's bytes get to guest memory, as Recorder::CollectGuestLandings combines
/// them, one value per Unit. Submissions are recorded, run on the GPU and completed on their own.
struct Machine {
    struct Pool {
        u64 base;
        u64 size;
        std::vector<u32> mirror{};
        std::vector<bool> trapped{};
        std::shared_ptr<OwedLanding> owed{};
        bool shares{false};
        bool released{false};
    };
    struct Landing {
        ReadbackWrite write;
        bool by_gpu;
        std::vector<u32> download{};
    };
    struct Submission {
        u64 seq;
        std::vector<std::pair<ReadbackWrite, u32>> writes;
        std::vector<Landing> landings{};
        std::vector<ReadbackWrite> gpu_copies{};
        bool ran{false};
    };

    std::vector<u32> guest;
    /// What the last writer of each unit left, and how many submissions on their way write it.
    std::vector<u32> expected;
    /// The newest value of each unit that has to be there by now. Values only grow.
    std::vector<u32> done;
    std::vector<u32> in_flight;
    std::vector<Pool> pools;
    BackingPages backing_pages;
    CpuLandings cpu_landings;
    OwedIndex index;
    std::deque<Submission> queue;
    u64 next_seq{1};
    u32 next_value{1};
    u64 units_owed{};
    /// The GPU gets ahead of the next copy, between its read and its write.
    bool overtake{false};

    explicit Machine(u64 pages)
        : guest(pages * Page / Unit), expected(guest.size()), done(guest.size()),
          in_flight(guest.size()) {
        pools.reserve(16);
    }

    u64 AddPool(u64 first_page, u64 page_count) {
        const u64 serial = pools.size();
        Pool& pool = pools.emplace_back(Pool{first_page * Page, page_count * Page});
        pool.mirror.resize(pool.size / Unit);
        pool.trapped.resize(page_count);
        const auto trap = [&pool](bool on) {
            return [&pool, on](u64 begin, u64 end) {
                for (u64 page = begin / Page; page * Page < end; ++page) {
                    pool.trapped[page] = on;
                }
            };
        };
        pool.owed = std::make_shared<OwedLanding>(
            pool.size, OwedLanding::Hooks{
                           .copy =
                               [this, &pool](u64 begin, u64 end) {
                                   const std::vector<u32> read(&pool.mirror[begin / Unit],
                                                               &pool.mirror[begin / Unit] +
                                                                   (end - begin) / Unit);
                                   if (overtake) {
                                       overtake = false;
                                       RunNext();
                                   }
                                   std::ranges::copy(read, &guest[(pool.base + begin) / Unit]);
                               },
                           .arm = trap(true),
                           .disarm = trap(false),
                       });
        index.Add(pool.base, pool.base + pool.size, pool.owed,
                  {{pool.base, pool.base + pool.size}});
        if (backing_pages.Add({{pool.base, pool.base + pool.size}})) {
            for (Pool& other : pools) {
                if (&other != &pool && !other.released && other.base < pool.base + pool.size &&
                    pool.base < other.base + other.size) {
                    pool.shares = other.shares = true;
                    other.owed->Refuse();
                }
            }
        }
        return serial;
    }

    void Release(u64 serial) {
        Pool& pool = pools[serial];
        pool.released = true;
        backing_pages.Remove({{pool.base, pool.base + pool.size}});
        pool.owed->Refuse();
        index.Remove(pool.owed);
        pool.trapped.assign(pool.trapped.size(), false);
    }

    template <typename Func>
    static void ForEachUnit(const ReadbackWrite& write, Func&& func) {
        if (write.row_count == 0) {
            for (u64 at = write.begin; at < write.end; at += Unit) {
                func(at);
            }
            return;
        }
        for (u32 row = 0; row < write.row_count; ++row) {
            for (u64 at = 0; at < write.row_bytes; at += Unit) {
                func(write.begin + row * write.row_stride + at);
            }
        }
    }

    void GuestAccess(u64 unit) {
        const u64 at = unit * Unit;
        for (Pool& pool : pools) {
            if (at < pool.base || at >= pool.base + pool.size) {
                continue;
            }
            const u64 page = (at - pool.base) / Page;
            if (pool.trapped[page]) {
                pool.owed->Touch(page * Page, (page + 1) * Page, true);
                pool.trapped[page] = false;
            }
        }
    }
    u32 Read(u64 unit) {
        GuestAccess(unit);
        return guest[unit];
    }
    void Write(u64 unit) {
        GuestAccess(unit);
        guest[unit] = expected[unit] = done[unit] = next_value++;
    }

    void Record(const std::vector<ReadbackWrite>& writes, bool fails = false) {
        Submission& submission = queue.emplace_back();
        submission.seq = next_seq++;
        for (const ReadbackWrite& write : writes) {
            const u32 value = next_value++;
            submission.writes.emplace_back(write, value);
            if (fails) {
                continue;
            }
            ForEachUnit(write, [&](u64 at) {
                const u64 unit = (pools[write.pool].base + at) / Unit;
                expected[unit] = value;
                ++in_flight[unit];
            });
        }
        std::vector<ReadbackWrite> readbacks = writes;
        GroupWrites(readbacks, [this](u64 pool) {
            return !pools[pool].shares && !pools[pool].owed->Refused();
        });
        KeepLastWrites(readbacks);
        Plan(submission, readbacks);
        if (fails) {
            for (Pool& pool : pools) {
                pool.owed->Abandon(submission.seq);
            }
            cpu_landings.Forget(submission.seq);
            queue.pop_back();
        }
    }

    void Plan(Submission& submission, const std::vector<ReadbackWrite>& readbacks) {
        std::vector<CpuLandings::Write> writes;
        for (const ReadbackWrite& readback : readbacks) {
            const u64 base = pools[readback.pool].base;
            writes.push_back({base + readback.begin, base + readback.end, readback.pool + 1});
        }
        std::vector<CpuLandings::Range> shared;
        CpuLandings::FindShared(writes, shared);
        for (const ReadbackWrite& readback : readbacks) {
            Pool& pool = pools[readback.pool];
            const u64 inner = readback.row_count != 0
                                  ? readback.end
                                  : (std::min)(Common::AlignUp(readback.begin, Page), readback.end);
            const u64 inner_end = (std::max)(Common::AlignDown(readback.end, Page), inner);
            std::vector<u64> waiting;
            if (readback.begin != inner) {
                pool.owed->Settle(readback.begin, inner, waiting);
            }
            if (inner_end != readback.end) {
                pool.owed->Settle(inner_end, readback.end, waiting);
            }
            pool.owed->Follow(inner, inner_end, submission.seq);
            for (const u64 page : waiting) {
                shared.emplace_back(pool.base + page * Page, pool.base + (page + 1) * Page);
            }
        }
        index.AppendTrailing(shared);
        std::vector<CpuLandings::Range> by_cpu;
        std::vector<CpuLandings::Part> parts;
        for (const ReadbackWrite& readback : readbacks) {
            Pool& pool = pools[readback.pool];
            if (readback.row_count != 0 || readback.end - readback.begin < MinSize) {
                by_cpu.emplace_back(pool.base + readback.begin, pool.base + readback.end);
                submission.landings.push_back({readback, false});
                continue;
            }
            cpu_landings.Split(pool.base + readback.begin, pool.base + readback.end, MinSize,
                               shared, parts);
            for (const CpuLandings::Part& part : parts) {
                const u64 begin = part.begin - pool.base;
                const u64 end = part.end - pool.base;
                if (!part.by_gpu) {
                    by_cpu.emplace_back(part.begin, part.end);
                    submission.landings.push_back({{readback.pool, begin, end}, false});
                    continue;
                }
                const u64 inner = (std::min)(Common::AlignUp(begin, Page), end);
                const u64 inner_end = (std::max)(Common::AlignDown(end, Page), inner);
                std::vector<OwedLanding::Range> land;
                if (inner < inner_end) {
                    pool.owed->Land(
                        inner, inner_end, submission.seq,
                        [&](u64 page) { return !backing_pages.Shared(pool.base + page * Page); },
                        land);
                    units_owed += (inner_end - inner) / Unit;
                }
                land.emplace_back(begin, inner);
                land.emplace_back(inner_end, end);
                for (const auto& [from, to] : land) {
                    submission.gpu_copies.push_back({readback.pool, from, to});
                }
            }
        }
        cpu_landings.Note(submission.seq, std::move(by_cpu));
    }

    void Run(Submission& submission) {
        for (const auto& [write, value] : submission.writes) {
            ForEachUnit(write, [&](u64 at) { pools[write.pool].mirror[at / Unit] = value; });
        }
        for (Landing& landing : submission.landings) {
            ForEachUnit(landing.write, [&](u64 at) {
                landing.download.push_back(pools[landing.write.pool].mirror[at / Unit]);
            });
        }
        // The GPU may do these in any order.
        for (auto copy = submission.gpu_copies.rbegin(); copy != submission.gpu_copies.rend();
             ++copy) {
            const Pool& pool = pools[copy->pool];
            ForEachUnit(*copy,
                        [&](u64 at) { guest[(pool.base + at) / Unit] = pool.mirror[at / Unit]; });
        }
        submission.ran = true;
    }
    bool RunNext() {
        const auto next = std::ranges::find(queue, false, &Submission::ran);
        if (next == queue.end()) {
            return false;
        }
        Run(*next);
        return true;
    }
    bool CompleteNext(bool with_overtake = false) {
        if (queue.empty() || !queue.front().ran) {
            return false;
        }
        overtake = with_overtake;
        SCOPE_EXIT {
            overtake = false;
        };
        Submission& submission = queue.front();
        for (Pool& pool : pools) {
            pool.owed->Complete(submission.seq);
        }
        for (const Landing& landing : submission.landings) {
            const u64 base = pools[landing.write.pool].base;
            size_t next = 0;
            ForEachUnit(landing.write, [&](u64 at) {
                index.HostAccess(base + at, Unit);
                guest[(base + at) / Unit] = landing.download[next++];
            });
        }
        cpu_landings.Forget(submission.seq);
        for (const auto& [write, value] : submission.writes) {
            ForEachUnit(write, [&](u64 at) {
                const u64 unit = (pools[write.pool].base + at) / Unit;
                --in_flight[unit];
                done[unit] = value;
            });
        }
        queue.pop_front();
        return true;
    }
    void Settle() {
        while (RunNext() || CompleteNext()) {
        }
    }
    /// The first unit that the guest sees wrong, or how many there are.
    u64 FirstWrong() {
        for (u64 unit = 0; unit < guest.size(); ++unit) {
            if (in_flight[unit] == 0 && Read(unit) != expected[unit]) {
                return unit;
            }
        }
        return guest.size();
    }
    [[nodiscard]] bool Right() {
        return FirstWrong() == guest.size();
    }
};

} // namespace

TEST_CASE("NVN landing order: A, B and A again over two pools", "[nvn][landing_order]") {
    for (const bool done : {false, true}) {
        Machine machine{16};
        const u64 a = machine.AddPool(0, 12);
        // Pages 0 to 11 are owed until the second pool shows up.
        machine.Record({{a, 0, 12 * Page}});
        if (done) {
            machine.Settle();
        }
        REQUIRE(machine.pools[a].owed->OwedPages() == 12);
        const u64 b = machine.AddPool(4, 12);
        REQUIRE(machine.pools[a].owed->Refused());
        machine.Record({{a, 0, 12 * Page},
                        {b, 0, 6 * Page},
                        {a, 5 * Page + Unit, 8 * Page},
                        {b, 2 * Page, 3 * Page}});
        REQUIRE(machine.Right());
        machine.Settle();
        REQUIRE(machine.Right());
    }
}

TEST_CASE("NVN landing order: rows on top of owed pages", "[nvn][landing_order]") {
    Machine machine{8};
    const u64 pool = machine.AddPool(0, 8);
    const ReadbackWrite rows{pool, Page, 3 * Page, 2 * Unit, Page, 2};
    machine.Record({{pool, 0, 8 * Page}});
    SECTION("in a later submission") {
        SECTION("while the first is on its way") {}
        SECTION("after it") {
            machine.Settle();
        }
        machine.Record({rows});
        // The guest writes next to the rows, once that is its own to write.
        if (machine.in_flight[(Page + 4 * Unit) / Unit] == 0) {
            machine.Write((Page + 4 * Unit) / Unit);
        }
    }
    SECTION("in the same submission") {
        machine.Record({rows, {pool, 0, 4 * Page}, rows});
    }
    machine.Settle();
    REQUIRE(machine.Right());
}

TEST_CASE("NVN landing order: a write to part of a page doesn't bring the whole page again",
          "[nvn][landing_order]") {
    Machine machine{8};
    const u64 pool = machine.AddPool(0, 8);
    machine.Record({{pool, 0, 8 * Page}});
    machine.Read(1);
    SECTION("a small range") {
        machine.Record({{pool, 2 * Unit, 3 * Unit}});
    }
    SECTION("rows") {
        machine.Record({{pool, 2 * Unit, 5 * Unit, Unit, 2 * Unit, 2}});
    }
    machine.RunNext();
    machine.CompleteNext();
    machine.Write(1);
    machine.Settle();
    REQUIRE(machine.Right());
}

TEST_CASE("NVN landing order: a new pool in memory that still gets a released pool's pages",
          "[nvn][landing_order]") {
    Machine machine{8};
    const u64 released = machine.AddPool(0, 8);
    machine.Record({{released, 0, 8 * Page}});
    machine.Release(released);
    const u64 pool = machine.AddPool(0, 8);
    machine.Record({{pool, 0, 8 * Page}});
    machine.RunNext();
    machine.CompleteNext(true);
    machine.Settle();
    REQUIRE(machine.Right());
}

TEST_CASE("NVN landing order: other pools don't split up the ranges of a pool on its own",
          "[nvn][landing_order]") {
    std::vector<ReadbackWrite> writes{
        {1, 0, 8 * Page}, {2, 0, 16}, {1, Page + 8, Page + 16}, {3, 0, 16}, {2, 8, 32}};
    GroupWrites(writes, [](u64 pool) { return pool == 1; });
    KeepLastWrites(writes);
    REQUIRE(writes ==
            std::vector<ReadbackWrite>{{1, 0, 8 * Page}, {2, 0, 8}, {3, 0, 16}, {2, 8, 32}});
}

TEST_CASE("NVN landing order: random submissions end like the last writer",
          "[nvn][landing_order]") {
    u64 owed = 0;
    for (u32 seed = 0; seed < 400; ++seed) {
        std::mt19937 random{seed};
        const auto pick = [&random](u64 count) { return random() % count; };
        Machine machine{40};
        machine.AddPool(0, 12);
        machine.AddPool(20, 12);
        if (seed % 4 != 0) {
            machine.AddPool(8, 10);
        }
        for (u32 step = 0; step < 200; ++step) {
            switch (pick(8)) {
            case 0:
            case 1: {
                if (machine.queue.size() >= 3) {
                    break;
                }
                std::vector<ReadbackWrite> writes(1 + pick(5));
                for (ReadbackWrite& write : writes) {
                    do {
                        write.pool = pick(machine.pools.size());
                    } while (machine.pools[write.pool].released);
                    const u64 units = machine.pools[write.pool].size / Unit;
                    if (pick(4) == 0) {
                        const u64 stride = 4 + pick(8);
                        const u64 row = 1 + pick(stride - 1);
                        const u64 count = 1 + pick(5);
                        const u64 span = (count - 1) * stride + row;
                        write.begin = pick(units - span) * Unit;
                        write.end = write.begin + span * Unit;
                        write.row_bytes = row * Unit;
                        write.row_stride = stride * Unit;
                        write.row_count = static_cast<u32>(count);
                    } else if (pick(2) == 0) {
                        write.begin = 0;
                        write.end = units * Unit;
                    } else {
                        const u64 begin = pick(units);
                        write.begin = begin * Unit;
                        write.end = (begin + 1 + pick(units - begin)) * Unit;
                    }
                }
                machine.Record(writes, pick(8) == 0);
                break;
            }
            case 2:
            case 3:
                machine.RunNext();
                break;
            case 4:
            case 5:
                machine.CompleteNext(pick(2) == 0);
                break;
            case 6: {
                const u64 unit = pick(machine.guest.size());
                if (machine.in_flight[unit] == 0) {
                    machine.Write(unit);
                }
                break;
            }
            case 7: {
                const u64 unit = pick(machine.guest.size());
                const u32 seen = machine.Read(unit);
                if (seen < machine.done[unit] ||
                    (machine.in_flight[unit] == 0 && seen != machine.expected[unit])) {
                    FAIL("seed " << seed << ", step " << step << ", unit " << unit);
                }
                break;
            }
            }
            if (step % 50 == 49 && seed % 4 == 0) {
                // Released, and its memory goes to another pool while submissions are on their way.
                machine.Release(step / 50);
                machine.AddPool(step % 100 == 49 ? 0 : 18, 12);
            }
            if (step == 120 && seed % 4 == 1) {
                machine.AddPool(24, 14);
            }
            if (step == 150 && seed % 4 == 2) {
                machine.pools[1].owed->Refuse();
            }
        }
        machine.Settle();
        INFO("seed " << seed);
        REQUIRE(machine.Right());
        owed += machine.units_owed;
    }
    REQUIRE(owed != 0);
}
