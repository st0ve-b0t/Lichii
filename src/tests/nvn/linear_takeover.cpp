// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <chrono>
#include <cstring>
#include <map>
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

constexpr u64 IMAGE = u64{1} << 32;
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
        if (va >= IMAGE && va + size <= IMAGE + POOL_SIZE) {
            return host + (va - IMAGE);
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
        std::scoped_lock lock{mutex};
        return owners.emplace(owners.size() + 1, Owner{}).first->first;
    }
    void Arm(u64 id, u64 va, u64 size) override {
        std::scoped_lock lock{mutex};
        for (u64 page = va / PAGE; page * PAGE < va + size; ++page) {
            owners[id].armed.insert(page);
            owners[id].written.erase(page);
        }
    }
    [[nodiscard]] bool SupportsDisarmWritten() const override {
        return true;
    }
    void TakeWritten(u64 id, u64 va, u64 size, std::vector<std::pair<u64, u64>>& runs) override {
        std::scoped_lock lock{mutex};
        std::erase_if(owners[id].written, [&](u64 page) {
            const bool inside = page * PAGE >= va && page * PAGE < va + size;
            if (inside) {
                runs.emplace_back(page * PAGE, (page + 1) * PAGE);
            }
            return inside;
        });
    }
    [[nodiscard]] bool AnyWritten(u64 id, u64 va, u64 size) override {
        std::scoped_lock lock{mutex};
        const auto page = owners[id].written.lower_bound(va / PAGE);
        return page != owners[id].written.end() && *page * PAGE < va + size;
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
        for (auto& [id, owner] : owners) {
            if (owner.armed.erase(va / PAGE) != 0) {
                owner.written.insert(va / PAGE);
            }
        }
    }

private:
    std::vector<u8> raw;
    u8* host{};
    std::mutex mutex;
    struct Owner {
        std::set<u64> armed;
        std::set<u64> written;
    };
    std::map<u64, Owner> owners;
};

constexpr u32 WIDTH = 64;
constexpr u32 STRIDE = WIDTH * 4;
constexpr u32 GPU_COLOR = 0xFF0000FF;
constexpr u32 CPU_COLOR = 0xFF00FF00;

struct LinearRig {
    LinearRig() {
        context = std::make_unique<Vulkan::Nvn::Context>(
            *vulkan.device, vulkan.submit_mutex, nullptr,
            Vulkan::Nvn::ContextOptions{.allow_host_import = false, .background_backing = false});
        context->SetGuestMemory(&memory);
        context->CreatePool({.serial = 1,
                             .guest_address = IMAGE,
                             .size = POOL_SIZE,
                             .flags = Vulkan::Nvn::PoolFlag::CpuUncached});
        context->CreatePool({.serial = 2,
                             .guest_address = RESULT,
                             .size = POOL_SIZE,
                             .flags = Vulkan::Nvn::PoolFlag::CpuUncached});
        CreateTexture(3, 64);
    }

    void CreateTexture(u64 serial, u32 height) {
        VC::TextureDesc desc{};
        desc.target = 1;
        desc.format = 0x25;
        desc.flags = 0x40;
        desc.width = WIDTH;
        desc.height = height;
        desc.depth = 1;
        desc.levels = 1;
        desc.stride = STRIDE;
        desc.serial = serial;
        desc.pool_serial = 1;
        context->CreateTexture(desc);
    }

    void Submit(std::vector<u64> list) {
        list.push_back(0);
        auto* const end = reinterpret_cast<VC::RecordHeader*>(&list.back());
        end->op = static_cast<u16>(VC::Op::End);
        end->size = 8;
        VC::Submission submission{};
        submission.seq = ++seq;
        submission.lists.push_back(std::move(list));
        context->Submit(std::move(submission));
        REQUIRE(context->Wait(seq, 20s));
    }

    void ClearOnGpu() {
        std::vector<u64> list;
        VC::ClearTexturePayload clear{};
        clear.texture.serial = 3;
        clear.region = {0, 0, 0, WIDTH, 64, 1};
        clear.layer_count = 1;
        clear.color[0] = clear.color[3] = 0x3F800000;
        AmpereExec::PushRecord(list, VC::Op::ClearTexture, clear, {}, 0xF);
        Submit(std::move(list));
    }

    void FillOnCpu() {
        for (u64 at = 0; at < STRIDE * 64; at += 4) {
            memory.SetWord(IMAGE + at, CPU_COLOR);
        }
    }

    /// The first texel that the GPU sees in the texture.
    u32 ReadOnGpu(u64 serial) {
        std::vector<u64> list;
        VC::CopyBufferTexturePayload copy{};
        copy.buffer = RESULT;
        copy.texture.serial = serial;
        copy.region = {0, 0, 0, WIDTH, 32, 1};
        copy.row_stride = STRIDE;
        AmpereExec::PushRecord(list, VC::Op::CopyTextureToBuffer, copy);
        Submit(std::move(list));
        return memory.Word(RESULT);
    }

    NvnTest::HeadlessVulkan vulkan;
    ProtectedMemory memory;
    std::unique_ptr<Vulkan::Nvn::Context> context;
    u64 seq{};
};

} // Anonymous namespace

TEST_CASE("NVN linear texture: a CPU write right after the GPU's is seen",
          "[nvn][linear_takeover]") {
    LinearRig rig;
    rig.ClearOnGpu();
    REQUIRE(rig.memory.Word(IMAGE) == GPU_COLOR);
    rig.FillOnCpu();
    CHECK(rig.ReadOnGpu(3) == CPU_COLOR);
    CHECK(rig.ReadOnGpu(3) == CPU_COLOR);
    CHECK(rig.context->Stats().ops_failed == 0);
}

TEST_CASE("NVN linear texture: an old GPU image doesn't cover a new texture in its memory",
          "[nvn][linear_takeover]") {
    LinearRig rig;
    rig.ClearOnGpu();
    REQUIRE(rig.memory.Word(IMAGE) == GPU_COLOR);
    rig.FillOnCpu();
    rig.CreateTexture(4, 32);
    CHECK(rig.ReadOnGpu(4) == CPU_COLOR);
    CHECK(rig.context->Stats().ops_failed == 0);
}

TEST_CASE("NVN linear texture: a GPU image that the CPU leaves alone is kept",
          "[nvn][linear_takeover]") {
    LinearRig rig;
    rig.ClearOnGpu();
    CHECK(rig.ReadOnGpu(3) == GPU_COLOR);
    rig.CreateTexture(4, 32);
    CHECK(rig.ReadOnGpu(4) == GPU_COLOR);
    CHECK(rig.context->Stats().ops_failed == 0);
}
