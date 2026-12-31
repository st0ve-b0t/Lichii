// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <set>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "tests/nvn/ampere_exec.h"
#include "tests/nvn/vulkan_fixture.h"
#include "video_core/nvn/guest_memory.h"
#include "video_core/nvn/record.h"
#include "video_core/renderer_vulkan/nvn/nvn_context.h"
#include "video_core/renderer_vulkan/nvn/nvn_counters.h"
#include "video_core/renderer_vulkan/nvn/nvn_impl.h"

namespace {

using namespace std::chrono_literals;
namespace VC = VideoCommon::Nvn;

constexpr u64 DATA = u64{1} << 32;
constexpr u64 RESULT = u64{2} << 32;
constexpr u64 POOL_SIZE = 64 * 1024;
constexpr u64 PAGE = 4096;

/// Like the page tracker, it notices a write only while the page is protected.
class ProtectedMemory final : public VC::GuestMemory {
public:
    ProtectedMemory() : raw(2 * POOL_SIZE + PAGE) {
        const auto address = reinterpret_cast<uintptr_t>(raw.data());
        host = raw.data() + (PAGE - address % PAGE) % PAGE;
    }

    u8* Pointer(u64 va) override {
        return GetSpan(va, 1);
    }
    u8* GetSpan(u64 va, size_t size) override {
        if (va >= DATA && va + size <= DATA + POOL_SIZE) {
            return host + (va - DATA);
        }
        return va >= RESULT && va + size <= RESULT + POOL_SIZE ? host + POOL_SIZE + (va - RESULT)
                                                               : nullptr;
    }
    bool Read(u64 va, void* dst, size_t size) override {
        const u8* const from = GetSpan(va, size);
        if (from != nullptr) {
            std::memcpy(dst, from, size);
        }
        return from != nullptr;
    }
    bool Write(u64 va, const void* src, size_t size) override {
        u8* const to = GetSpan(va, size);
        if (to != nullptr) {
            std::memcpy(to, src, size);
        }
        return to != nullptr;
    }

    u64 Track(u64, u64) override {
        return ++tracks;
    }
    void Arm(u64, u64 va, u64 size) override {
        if (va < RESULT && before_protect) {
            before_protect();
        }
        std::scoped_lock lock{mutex};
        for (u64 page = va / PAGE; page * PAGE < va + size; ++page) {
            armed.insert(page);
        }
    }
    [[nodiscard]] bool SupportsDisarmWritten() const override {
        return true;
    }
    void TakeWritten(u64, u64 va, u64 size, std::vector<std::pair<u64, u64>>& runs) override {
        std::scoped_lock lock{mutex};
        std::erase_if(written, [&](u64 page) {
            const bool inside = page * PAGE >= va && page * PAGE < va + size;
            if (inside) {
                runs.emplace_back(page * PAGE, (page + 1) * PAGE);
            }
            return inside;
        });
    }

    [[nodiscard]] u32 Word(u64 va) {
        u32 value;
        std::memcpy(&value, Pointer(va), sizeof(value));
        return value;
    }
    /// A write of the game
    void SetWord(u64 va, u32 value) {
        std::scoped_lock lock{mutex};
        std::memcpy(Pointer(va), &value, sizeof(value));
        if (armed.erase(va / PAGE) != 0) {
            written.insert(va / PAGE);
        }
    }

    /// Runs right before a page of the data pool is protected: what a guest thread can do then.
    std::function<void()> before_protect;

private:
    std::vector<u8> raw;
    u8* host{};
    std::mutex mutex;
    std::atomic<u64> tracks{0};
    std::set<u64> armed;
    std::set<u64> written;
};

VC::ProgramDesc WithThreeStorageBuffers(VC::ProgramDesc desc) {
    std::vector<u8>& control = desc.control[5];
    control[0xb2] = 3;
    control[0xba] += 0x20;
    return desc;
}

struct ProtectRig {
    ProtectRig() {
        context = std::make_unique<Vulkan::Nvn::Context>(
            *vulkan.device, vulkan.submit_mutex, nullptr,
            Vulkan::Nvn::ContextOptions{.allow_host_import = false, .background_backing = false});
        context->SetGuestMemory(&memory);
        context->CreatePool({.serial = 1,
                             .guest_address = DATA,
                             .size = POOL_SIZE,
                             .flags = Vulkan::Nvn::PoolFlag::CpuCached});
        context->CreatePool({.serial = 2,
                             .guest_address = RESULT,
                             .size = POOL_SIZE,
                             .flags = Vulkan::Nvn::PoolFlag::CpuCached});
        // Copies the first words of two storage buffers to a third.
        const std::vector<AmpereExec::Inst> program{
            AmpereExec::MovC0(2, 0x20), AmpereExec::MovC0(3, 0x24), AmpereExec::MovC0(4, 0x30),
            AmpereExec::MovC0(5, 0x34), AmpereExec::MovC0(6, 0x40), AmpereExec::MovC0(7, 0x44),
            AmpereExec::Ldg(8, 2, 0),   AmpereExec::Ldg(9, 6, 0),   AmpereExec::Stg(4, 0, 8),
            AmpereExec::Stg(4, 4, 9),   AmpereExec::Exit,
        };
        context->CreateProgram(WithThreeStorageBuffers(AmpereExec::Rig::MakeProgram(3, program)));
    }

    /// What a shader reads at DATA in a submission of its own.
    u32 ReadOnGpu() {
        std::vector<u64> list;
        AmpereExec::PushRecord(list, VC::Op::BindProgram,
                               VC::BindProgramPayload{.program_serial = 3, .stages = 1u << 5});
        // The first and the last are in one page, so each submission checks it twice, as the draws
        // of a pass do.
        const VC::BufferRange ranges[]{{DATA, 0x100}, {RESULT, 0x100}, {DATA + 0x400, 0x100}};
        AmpereExec::PushRecord(list, VC::Op::BindStorageBuffers,
                               VC::BindBuffersPayload{.stage = 5, .first = 0, .count = 3},
                               {reinterpret_cast<const u8*>(ranges), sizeof(ranges)});
        AmpereExec::PushRecord(list, VC::Op::Dispatch, VC::DispatchPayload{.x = 1, .y = 1, .z = 1});
        list.push_back(0);
        auto* const end = reinterpret_cast<VC::RecordHeader*>(&list.back());
        end->op = static_cast<u16>(VC::Op::End);
        end->size = 8;
        VC::Submission submission{};
        submission.seq = ++seq;
        submission.lists.push_back(std::move(list));
        submission.retained_serials = {3};
        context->Submit(std::move(submission));
        REQUIRE(context->Wait(seq, 20s));
        return memory.Word(RESULT);
    }

    NvnTest::HeadlessVulkan vulkan;
    ProtectedMemory memory;
    std::unique_ptr<Vulkan::Nvn::Context> context;
    u64 seq{};
};

} // Anonymous namespace

TEST_CASE("NVN mirror: a write right before the page is protected isn't lost",
          "[nvn][mirror_protect]") {
    ProtectRig rig;
    rig.memory.SetWord(DATA, 0xAAAA);
    REQUIRE(rig.ReadOnGpu() == 0xAAAA);

    // The game writes the same bytes again, so the page is only hashed and protected.
    rig.memory.SetWord(DATA, 0xAAAA);
    bool wrote = false;
    rig.memory.before_protect = [&] {
        if (!std::exchange(wrote, true)) {
            rig.memory.SetWord(DATA, 0xBBBB);
        }
    };
    static_cast<void>(rig.ReadOnGpu());
    REQUIRE(wrote);
    REQUIRE(rig.memory.Word(DATA) == 0xBBBB);
    CHECK(rig.ReadOnGpu() == 0xBBBB);
    CHECK(rig.context->Stats().ops_failed == 0);
}

TEST_CASE("NVN mirror: a page that changes in every frame is never read late",
          "[nvn][mirror_protect]") {
    ProtectRig rig;
    u32 value = 0;
    // The game's next write always comes at the worst moment.
    rig.memory.before_protect = [&] { rig.memory.SetWord(DATA, ++value); };
    std::vector<u32> late;
    for (u32 frame = 0; frame < 40; ++frame) {
        rig.memory.SetWord(DATA, ++value);
        for (u32 submission = 0; submission < 8; ++submission) {
            const u32 before = value;
            if (rig.ReadOnGpu() < before && (late.empty() || late.back() != frame)) {
                late.push_back(frame);
            }
        }
    }
    CAPTURE(late);
    CHECK(late.empty());
    CHECK(rig.context->Stats().ops_failed == 0);
}
