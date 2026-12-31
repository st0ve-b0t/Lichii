// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include <atomic>
#include <cstring>
#include <memory>
#include <thread>
#include <vector>

#include "video_core/renderer_vulkan/nvn/nvn_owed_landing.h"

#ifdef __linux__
#include <csignal>
#include <sys/mman.h>
#include <unistd.h>
#endif

using Vulkan::Nvn::BackingPages;
using Vulkan::Nvn::OwedIndex;
using Vulkan::Nvn::OwedLanding;

namespace {

constexpr u64 Page = OwedLanding::PageSize;

/// A pool with one value per page.
struct Rig {
    static constexpr u64 Pages = 64;
    std::vector<int> mirror = std::vector<int>(Pages);
    std::vector<int> guest = std::vector<int>(Pages);
    std::vector<bool> trapped = std::vector<bool>(Pages);
    std::shared_ptr<OwedLanding> owed = std::make_shared<OwedLanding>(
        Pages * Page, OwedLanding::Hooks{
                          .copy =
                              [this](u64 begin, u64 end) {
                                  for (u64 i = begin / Page; i * Page < end; ++i) {
                                      guest[i] = mirror[i];
                                  }
                              },
                          .arm = [this](u64 begin, u64 end) { Trap(begin, end, true); },
                          .disarm = [this](u64 begin, u64 end) { Trap(begin, end, false); },
                      });

    void Trap(u64 begin, u64 end, bool on) {
        for (u64 i = begin / Page; i * Page < end; ++i) {
            trapped[i] = on;
        }
    }
    std::vector<OwedLanding::Range> Land(u64 first, u64 last, u64 seq, bool may_owe = true) {
        std::vector<OwedLanding::Range> land;
        owed->Land(first * Page, last * Page, seq, [&](u64) { return may_owe; }, land);
        return land;
    }
    int Read(u64 page) {
        if (trapped[page]) {
            owed->Touch(page * Page, (page + 1) * Page, true);
            trapped[page] = false;
        }
        return guest[page];
    }
};

using Ranges = std::vector<OwedLanding::Range>;

} // namespace

TEST_CASE("NVN owed landing: only touched pages land", "[nvn][owed_landing]") {
    Rig rig;
    REQUIRE(rig.Land(0, 8, 1).empty());
    rig.mirror[3] = 7;
    rig.owed->Complete(1);
    REQUIRE(rig.guest[3] == 0);
    REQUIRE(rig.Read(3) == 7);
    REQUIRE(rig.Land(0, 8, 2) == Ranges{{3 * Page, 4 * Page}});
    REQUIRE(rig.owed->OwedPages() == 7);
    REQUIRE(rig.Land(8, 10, 2, false) == Ranges{{8 * Page, 10 * Page}});
}

TEST_CASE("NVN owed landing: a page touched in flight gets each submission's data",
          "[nvn][owed_landing]") {
    Rig rig;
    rig.Land(0, 1, 1);
    rig.Land(0, 1, 2);
    REQUIRE(rig.Read(0) == 0);
    // Submission 1 is done, and the guest may look. Submission 2 comes later.
    rig.mirror[0] = 1;
    rig.owed->Complete(1);
    REQUIRE(rig.guest[0] == 1);
    // The GPU lands submission 3, but a copy that was under way could have undone that.
    REQUIRE(rig.Land(0, 1, 3).size() == 1);
    rig.mirror[0] = 2;
    rig.owed->Complete(2);
    REQUIRE(rig.guest[0] == 2);
    rig.mirror[0] = 3;
    rig.owed->Complete(3);
    REQUIRE(rig.guest[0] == 3);
    rig.guest[0] = 9;
    rig.owed->Complete(4);
    REQUIRE(rig.guest[0] == 9);
}

TEST_CASE("NVN owed landing: the guest keeps its own bytes until the GPU is done",
          "[nvn][owed_landing]") {
    Rig rig;
    // The GPU overwrites whole pages, so nobody uploads the guest's bytes to the mirror before.
    rig.guest[0] = rig.guest[1] = 4;
    rig.Land(0, 2, 2);
    REQUIRE(rig.Read(0) == 4);
    rig.owed->Complete(1);
    REQUIRE(rig.guest[0] == 4);
    SECTION("it finishes") {
        rig.mirror[0] = rig.mirror[1] = 6;
        rig.owed->Complete(2);
        REQUIRE(rig.guest[0] == 6);
        REQUIRE(rig.Read(1) == 6);
    }
    SECTION("it fails") {
        rig.owed->Abandon(2);
        rig.owed->Complete(3);
        REQUIRE(rig.guest[0] == 4);
        REQUIRE(rig.Read(1) == 4);
    }
}

TEST_CASE("NVN owed landing: what the guest writes stays", "[nvn][owed_landing]") {
    Rig rig;
    rig.mirror[2] = 5;
    rig.Land(2, 3, 1);
    rig.owed->Complete(1);
    REQUIRE(rig.Read(2) == 5);
    rig.guest[2] = 9;
    rig.owed->Touch(2 * Page, 3 * Page, false);
    rig.owed->Complete(2);
    rig.owed->Refuse();
    REQUIRE(rig.guest[2] == 9);
}

TEST_CASE("NVN owed landing: parts of pages don't bring the whole page later",
          "[nvn][owed_landing]") {
    Rig rig;
    rig.mirror[0] = 1;
    rig.Land(0, 2, 1);
    std::vector<u64> waiting;
    SECTION("after the submission that wrote the page") {
        rig.owed->Complete(1);
        rig.owed->Settle(0, Page / 2, waiting);
        REQUIRE(waiting.empty());
    }
    SECTION("before it") {
        rig.owed->Settle(0, Page / 2, waiting);
        REQUIRE(waiting == std::vector<u64>{0});
        rig.owed->Complete(1);
    }
    REQUIRE(rig.guest[0] == 1);
    REQUIRE(rig.owed->OwedPages() == 1);
    // Written by the guest next to what submission 2 writes.
    rig.guest[0] = 4;
    rig.Read(0);
    rig.owed->Complete(2);
    REQUIRE(rig.guest[0] == 4);
}

TEST_CASE("NVN owed landing: a released or remapped pool hands over its pages",
          "[nvn][owed_landing]") {
    Rig rig;
    rig.mirror[0] = 1;
    rig.Land(0, 1, 1);
    rig.owed->Complete(1);
    rig.Land(1, 2, 2);
    rig.owed->Refuse();
    REQUIRE(rig.owed->Refused());
    REQUIRE(rig.guest[0] == 1);
    REQUIRE(rig.owed->Trailing());
    REQUIRE(rig.Land(0, 1, 3).size() == 1);
    rig.mirror[1] = 2;
    rig.owed->Complete(2);
    REQUIRE(rig.guest[1] == 2);
    REQUIRE_FALSE(rig.owed->Trailing());
}

TEST_CASE("NVN owed landing: a big pool refused in flight gets all of it later",
          "[nvn][owed_landing]") {
    constexpr u64 Size = u64{64} << 20;
    u64 copied = 0;
    OwedLanding owed{Size, OwedLanding::Hooks{
                               .copy = [&](u64 begin, u64 end) { copied += end - begin; },
                               .arm = [](u64, u64) {},
                               .disarm = [](u64, u64) {},
                           }};
    Ranges land;
    owed.Land(0, Size, 1, [](u64) { return true; }, land);
    REQUIRE(land.empty());
    owed.Refuse();
    REQUIRE(copied == 0);
    // The next submission writes the pages again, so they stay late until it is done.
    owed.Follow(0, Size, 2);
    copied = 0;
    owed.Complete(1);
    REQUIRE(copied == Size);
    REQUIRE(owed.Trailing());
    owed.Complete(2);
    REQUIRE(copied == 2 * Size);
    REQUIRE_FALSE(owed.Trailing());
    owed.Complete(3);
    REQUIRE(copied == 2 * Size);
}

TEST_CASE("NVN owed landing: nothing is copied once the memory is gone", "[nvn][owed_landing]") {
    Rig rig;
    OwedIndex index;
    index.Add(0x10000, 0x10000 + Rig::Pages * Page, rig.owed);
    rig.Land(0, 4, 1);
    rig.Read(0);
    index.DropAll();
    rig.mirror.assign(Rig::Pages, 8);
    rig.owed->Complete(1);
    rig.Read(1);
    rig.owed->Refuse();
    REQUIRE(rig.guest[0] == 0);
    REQUIRE(rig.guest[1] == 0);
}

TEST_CASE("NVN owed landing: a released pool's late pages end with the memory",
          "[nvn][owed_landing]") {
    Rig rig;
    OwedIndex index;
    index.Add(0x10000, 0x10000 + Rig::Pages * Page, rig.owed);
    rig.Land(0, 1, 1);
    rig.owed->Refuse();
    index.Remove(rig.owed);
    REQUIRE(index.Empty());
    REQUIRE(rig.owed->Trailing());
    index.DropAll();
    rig.mirror[0] = 8;
    rig.owed->Complete(1);
    REQUIRE(rig.guest[0] == 0);
}

TEST_CASE("NVN owed landing: the emulator's own accesses find the pool", "[nvn][owed_landing]") {
    Rig rig;
    OwedIndex index;
    index.HostAccess(0x10000, 1);
    index.Add(0x10000, 0x10000 + Rig::Pages * Page, rig.owed);
    rig.mirror.assign(Rig::Pages, 3);
    rig.Land(0, 8, 1);
    rig.owed->Complete(1);
    index.HostAccess(0x10000 + 2 * Page - 1, 2);
    REQUIRE(rig.guest[0] == 0);
    REQUIRE(rig.guest[1] == 3);
    REQUIRE(rig.guest[2] == 3);
    REQUIRE(rig.guest[3] == 0);
    // They don't make the page land every time.
    REQUIRE(rig.Land(1, 2, 2).empty());
    index.Remove(rig.owed);
    REQUIRE(index.Empty());
}

TEST_CASE("NVN owed landing: the index finds refused pools with pages to come",
          "[nvn][owed_landing]") {
    Rig refused;
    Rig owing;
    Rig plain;
    OwedIndex index;
    const auto trailing = [&index] {
        Ranges ranges;
        index.AppendTrailing(ranges);
        return ranges;
    };
    index.Add(0x100000, 0x100000 + Rig::Pages * Page, refused.owed,
              {{0, Page}, {8 * Page, 9 * Page}});
    index.Add(0x200000, 0x200000 + Rig::Pages * Page, owing.owed, {{16 * Page, 17 * Page}});
    index.Add(0x300000, 0x300000 + Rig::Pages * Page, plain.owed, {{32 * Page, 33 * Page}});
    REQUIRE(refused.Land(0, 4, 5).empty());
    REQUIRE(owing.Land(0, 4, 5).empty());
    REQUIRE(trailing().empty());

    refused.owed->Refuse();
    plain.owed->Refuse();
    REQUIRE(trailing() == Ranges{{0, Page}, {8 * Page, 9 * Page}});
    refused.owed->Complete(4);
    REQUIRE(trailing().size() == 2);
    refused.owed->Complete(5);
    REQUIRE(trailing().empty());

    // A pool that is released with pages to come is found until they are there.
    owing.owed->Refuse();
    index.Remove(owing.owed);
    REQUIRE(trailing() == Ranges{{16 * Page, 17 * Page}});
    owing.owed->Complete(5);
    REQUIRE(trailing().empty());
}

TEST_CASE("NVN owed landing: pages of two pools are known", "[nvn][owed_landing]") {
    BackingPages pages;
    const std::vector<BackingPages::Range> a{{0, 2 * Page}, {8 * Page, 9 * Page}};
    const std::vector<BackingPages::Range> b{{8 * Page + 16, 12 * Page}};
    REQUIRE_FALSE(pages.Add(a));
    REQUIRE(pages.Add(b));
    REQUIRE(BackingPages::Overlap(a, b));
    REQUIRE(pages.Shared(8 * Page));
    REQUIRE_FALSE(pages.Shared(9 * Page));
    pages.Remove(a);
    REQUIRE_FALSE(pages.Shared(8 * Page));
}

#ifdef __linux__
namespace {

/// Guest memory with two views, as in the emulator: traps are in the guest's, and copies go to the
/// other one.
struct Mapping {
    static constexpr u64 Pages = 16;
    static constexpr u64 Size = Pages * Page;
    static inline Mapping* current{};
    u8* view{};
    u8* backing{};
    std::vector<u8> mirror = std::vector<u8>(Size);
    std::unique_ptr<OwedLanding> owed;
    struct sigaction before {};

    Mapping() {
        const int file = memfd_create("owed", 0);
        REQUIRE(ftruncate(file, Size) == 0);
        const auto map = [file] {
            return static_cast<u8*>(
                mmap(nullptr, Size, PROT_READ | PROT_WRITE, MAP_SHARED, file, 0));
        };
        view = map();
        backing = map();
        close(file);
        owed = std::make_unique<OwedLanding>(
            Size, OwedLanding::Hooks{
                      .copy =
                          [this](u64 begin, u64 end) {
                              std::memcpy(backing + begin, &mirror[begin], end - begin);
                          },
                      .arm = [this](u64 begin,
                                    u64 end) { mprotect(view + begin, end - begin, PROT_NONE); },
                      .disarm =
                          [this](u64 begin, u64 end) {
                              mprotect(view + begin, end - begin, PROT_READ | PROT_WRITE);
                          },
                  });
        current = this;
        struct sigaction action {};
        action.sa_flags = SA_SIGINFO | SA_NODEFER;
        action.sa_sigaction = [](int, siginfo_t* info, void*) {
            const u64 at = static_cast<u64>(static_cast<u8*>(info->si_addr) - current->view);
            if (at >= Size) {
                std::abort();
            }
            const u64 page = at / Page * Page;
            current->owed->Touch(page, page + Page, true);
            mprotect(current->view + page, Page, PROT_READ | PROT_WRITE);
        };
        sigaction(SIGSEGV, &action, &before);
    }
    ~Mapping() {
        sigaction(SIGSEGV, &before, nullptr);
        munmap(view, Size);
        munmap(backing, Size);
    }
    void Submit(u64 seq, u8 value) {
        std::vector<OwedLanding::Range> land;
        owed->Land(0, Size, seq, [](u64) { return true; }, land);
        std::memset(mirror.data(), value, Size);
        owed->Complete(seq);
        for (const auto& [begin, end] : land) {
            std::memcpy(backing + begin, &mirror[begin], end - begin);
        }
    }
};

u8 Load(const u8* at) {
    return *static_cast<const volatile u8*>(at);
}

} // namespace

TEST_CASE("NVN owed landing: a write to a trapped page keeps the rest of the GPU's data",
          "[nvn][owed_landing]") {
    if (sysconf(_SC_PAGESIZE) != static_cast<long>(Page)) {
        SKIP("Needs host pages of 4 KiB");
    }
    Mapping map;
    map.Submit(1, 5);
    REQUIRE(map.backing[3 * Page] == 0);
    *static_cast<volatile u8*>(map.view + 3 * Page + 7) = 9;
    REQUIRE(Load(map.view + 3 * Page + 6) == 5);
    REQUIRE(Load(map.view + 3 * Page + 7) == 9);
    map.owed->Refuse();
    REQUIRE(Load(map.view + 3 * Page + 7) == 9);
    REQUIRE(Load(map.view + 5 * Page) == 5);
}

TEST_CASE("NVN owed landing: two threads fault on the same pages", "[nvn][owed_landing]") {
    if (sysconf(_SC_PAGESIZE) != static_cast<long>(Page)) {
        SKIP("Needs host pages of 4 KiB");
    }
    std::atomic<u32> wrong{};
    for (u32 round = 0; round < 200; ++round) {
        Mapping map;
        map.Submit(1, static_cast<u8>(round + 1));
        std::atomic<u32> ready{};
        const auto guest = [&](u64 byte) {
            ready.fetch_add(1);
            while (ready.load() != 2) {
            }
            for (u64 page = 0; page < Mapping::Pages; ++page) {
                u8* const at = map.view + page * Page + byte;
                if (Load(at) != static_cast<u8>(round + 1)) {
                    wrong.fetch_add(1);
                }
                *static_cast<volatile u8*>(at) = static_cast<u8>(byte);
                if (Load(at) != static_cast<u8>(byte)) {
                    wrong.fetch_add(1);
                }
            }
        };
        std::thread first{guest, 1};
        std::thread second{guest, 2};
        first.join();
        second.join();
        for (u64 page = 0; page < Mapping::Pages; ++page) {
            wrong.fetch_add(map.backing[page * Page + 1] != 1 || map.backing[page * Page + 2] != 2);
        }
    }
    REQUIRE(wrong.load() == 0);
}
#endif

TEST_CASE("NVN owed landing: the guest, the GPU and completion at the same time",
          "[nvn][owed_landing]") {
    constexpr u64 Pages = 48;
    constexpr u64 Last = 3 * OwedLanding::RelearnLandings;
    std::vector<std::atomic<u64>> mirror(Pages);
    std::vector<std::atomic<u64>> guest(Pages);
    // Each trap has its own number, as in the page tracker: an old fault doesn't drop a new one.
    std::vector<std::atomic<u64>> traps(Pages);
    u64 armed = 0;
    OwedLanding owed{Pages * Page, OwedLanding::Hooks{
                                       .copy =
                                           [&](u64 begin, u64 end) {
                                               for (u64 i = begin / Page; i * Page < end; ++i) {
                                                   guest[i].store(mirror[i].load());
                                               }
                                           },
                                       .arm =
                                           [&](u64 begin, u64 end) {
                                               ++armed;
                                               for (u64 i = begin / Page; i * Page < end; ++i) {
                                                   traps[i].store(armed);
                                               }
                                           },
                                       .disarm =
                                           [&](u64 begin, u64 end) {
                                               for (u64 i = begin / Page; i * Page < end; ++i) {
                                                   traps[i].store(0);
                                               }
                                           },
                                   }};
    std::atomic<u64> ran{};
    std::atomic<u64> completed{};
    std::atomic<u64> wrong{};
    const auto read = [&](u64 page) {
        if (u64 trap = traps[page].load(); trap != 0) {
            owed.Touch(page * Page, (page + 1) * Page, true);
            traps[page].compare_exchange_strong(trap, 0);
        }
        return guest[page].load();
    };
    std::thread replay{[&] {
        for (u64 seq = 1; seq <= Last; ++seq) {
            while (seq > completed.load() + 3) {
                std::this_thread::yield();
            }
            Ranges land;
            owed.Land(0, Pages * Page, seq, [&](u64 page) { return page % 7 != 6; }, land);
            for (std::atomic<u64>& page : mirror) {
                page.store(seq);
            }
            for (const auto& [begin, end] : land) {
                for (u64 i = begin / Page; i * Page < end; ++i) {
                    guest[i].store(mirror[i].load());
                }
            }
            ran.store(seq);
        }
    }};
    std::thread completion{[&] {
        for (u64 seq = 1; seq <= Last; ++seq) {
            while (ran.load() < seq) {
                std::this_thread::yield();
            }
            owed.Complete(seq);
            completed.store(seq);
        }
    }};
    const auto look = [&](u64 step) {
        for (u64 page = 0; completed.load() != Last; page = (page + step) % Pages) {
            const u64 least = completed.load();
            wrong.fetch_add(read(page) < least ? 1 : 0);
        }
    };
    std::thread first{look, 5};
    std::thread second{look, 1};
    replay.join();
    completion.join();
    first.join();
    second.join();
    for (u64 page = 0; page < Pages; ++page) {
        wrong.fetch_add(read(page) != Last ? 1 : 0);
    }
    REQUIRE(wrong.load() == 0);
}

TEST_CASE("NVN owed landing: a submission that fails leaves nothing behind",
          "[nvn][owed_landing]") {
    Rig rig;
    REQUIRE(rig.Land(0, 4, 1).empty());
    rig.mirror[0] = rig.mirror[1] = 1;

    // 2 fails after the guest has already touched page 1.
    REQUIRE(rig.Land(0, 2, 2).empty());
    REQUIRE(rig.Read(1) == 0);
    rig.owed->Abandon(2);
    rig.owed->Complete(1);
    REQUIRE(rig.Read(1) == 1);
    rig.guest[1] = 5;

    // What 1 wrote is still owed, and nothing later puts the mirror over the guest's own write.
    REQUIRE(rig.Read(0) == 1);
    REQUIRE(rig.Land(8, 9, 3).empty());
    rig.owed->Complete(3);
    REQUIRE(rig.guest[1] == 5);
    REQUIRE(rig.owed->OwedPages() == 3);

    // The first one can fail as well.
    Rig first;
    REQUIRE(first.Land(0, 4, 1).empty());
    first.owed->Abandon(1);
    REQUIRE(first.owed->OwedPages() == 0);
    REQUIRE_FALSE(first.owed->Any());
}
