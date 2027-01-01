// SPDX-FileCopyrightText: Copyright 2026 Eglantine Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later


#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "ampere_exec.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "shader_recompiler/vtx/frontend/ampere/instruction.h"

namespace {

using namespace AmpereExec;

constexpr u64 OcarinaOfTimeProgramId = 0x0400486024DEC000ULL;

constexpr u32 ZeroGpr = 255U;
constexpr u32 ZeroUr = 63U;

Inst MovImm(u32 rd, u32 imm) {
    return {{0x00007802U | (rd << 16), imm, 0x00000f00U, Sched}};
}

Inst MovReg(u32 rd, u32 rs) {
    return {{0x00007202U | (rd << 16), rs, 0x00000f00U, Sched}};
}

Inst MovFromUr(u32 rd, u32 urs) {
    return {{0x00007c02U | (rd << 16), urs, 0x08000f00U, Sched}};
}

Inst UMovImm(u32 urd, u32 imm) {
    return {{0x00007882U | (urd << 16), imm, 0U, Sched}};
}

Inst ImadReg(u32 rd, u32 ra, u32 rb, u32 rc, bool neg_c = false) {
    return {{0x00007224U | (rd << 16) | (ra << 24), rb,
             0x078e0000U | (neg_c ? 0x800U : 0U) | rc, Sched}};
}

Inst ImadImm(u32 rd, u32 ra, u32 imm, u32 rc, bool neg_c = false) {
    return {{0x00007824U | (rd << 16) | (ra << 24), imm,
             0x078e0000U | (neg_c ? 0x800U : 0U) | rc, Sched}};
}

Inst ImadWideReg(u32 rd, u32 ra, u32 rb, u32 rc, bool is_signed, u32 pu = 7U) {
    return {{0x00007225U | (rd << 16) | (ra << 24), rb,
             0x07800000U | (pu << 17) | (is_signed ? 0x200U : 0U) | rc, Sched}};
}

Inst ImadHiReg(u32 rd, u32 ra, u32 rb, u32 rc, bool is_signed) {
    return {{0x00007227U | (rd << 16) | (ra << 24), rb,
             0x07800000U | (7U << 17) | (is_signed ? 0x200U : 0U) | rc, Sched}};
}

Inst Idp2a(u32 rd, u32 ra, u32 rb, u32 rc) {
    return {{0x00007226U | (rd << 16) | (ra << 24), rb, 0x00001000U | rc, Sched}};
}

Inst Iadd3Reg(u32 rd, u32 ra, u32 rb, u32 rc, bool neg_a = false, bool neg_b = false,
              bool neg_c = false, u32 pu = 7U, u32 pv = 7U, bool extended = false, u32 p_in = 15U) {
    u32 w2 = 0x07800000U | rc | (neg_a ? (1U << 8) : 0U) | (neg_c ? (1U << 11) : 0U) |
             (extended ? (1U << 10) : 0U) | (15U << 13) | (pu << 17) | (pv << 20);
    if (p_in != 15U) {
        w2 = (w2 & ~(15U << 23)) | (p_in << 23);
    }
    return {{0x00007210U | (rd << 16) | (ra << 24), rb | (neg_b ? 0x80000000U : 0U), w2, Sched}};
}

Inst LeaReg(u32 rd, u32 ra, u32 rb, u32 rc, u32 shift, bool high, bool sx32, bool neg_b = false,
            u32 pu = 7U, bool extended = false, u32 p_in = 15U) {
    const u32 w2 = (p_in << 23) | (7U << 20) | (pu << 17) | (high ? (1U << 16) : 0U) |
                   (shift << 11) | (extended ? (1U << 10) : 0U) | (sx32 ? (1U << 9) : 0U) | rc;
    return {{0x00007211U | (rd << 16) | (ra << 24), rb | (neg_b ? 0x80000000U : 0U), w2, Sched}};
}

Inst Lop3Reg(u32 rd, u32 ra, u32 rb, u32 rc, u32 lut, u32 pu = 7U) {
    return {{0x00007212U | (rd << 16) | (ra << 24), rb,
             0x07800000U | (pu << 17) | (lut << 8) | rc, Sched}};
}

Inst Plop3(u32 target1, u32 target2, u32 pa, u32 pb, u32 pc, u32 lut1, u32 lut2,
           bool uniform_c = false) {
    const u32 w2 = (pa << 23) | (target2 << 20) | (target1 << 17) | (pb << 13) |
                   ((lut1 >> 3) << 8) | (pc << 4) | (uniform_c ? (1U << 3) : 0U) | (lut1 & 7U);
    return {{0x0000781cU | (lut2 << 16), 0U, w2, Sched}};
}

Inst IsetpReg(u32 cmp, u32 comb, bool is_signed, u32 pu, u32 pv, u32 ra, u32 rb, u32 accum = 7U,
              bool ex = false, u32 p_low = 7U) {
    const u32 w2 = (accum << 23) | (pv << 20) | (pu << 17) | (cmp << 12) | (comb << 10) |
                   (is_signed ? (1U << 9) : 0U) | (ex ? (1U << 8) : 0U) | (p_low << 4);
    return {{0x0000720cU | (ra << 24), rb, w2, Sched}};
}

Inst SelReg(u32 rd, u32 ra, u32 rb, u32 pred4) {
    return {{0x00007207U | (rd << 16) | (ra << 24), rb, (pred4 << 23), Sched}};
}

Inst ShfReg(u32 rd, u32 lo, u32 shift_reg, u32 hi, u32 data_type, bool right, bool high_result,
            bool wrap) {
    const u32 w2 = (high_result ? (1U << 16) : 0U) | (right ? (1U << 12) : 0U) |
                   (wrap ? (1U << 11) : 0U) | (data_type << 9) | hi;
    return {{0x00007219U | (rd << 16) | (lo << 24), shift_reg, w2, Sched}};
}

Inst SgxtImm(u32 rd, u32 ra, u32 width, bool is_signed) {
    return {{0x0000781aU | (rd << 16) | (ra << 24), width, is_signed ? 0x200U : 0U, Sched}};
}

Inst PrmtImm(u32 rd, u32 ra, u32 rc, u32 sel) {
    return {{0x00007816U | (rd << 16) | (ra << 24), sel, rc, Sched}};
}

Inst FloReg(u32 rd, u32 rb, bool is_signed, bool shift, bool tilde = false) {
    return {{0xff007300U | (rd << 16), rb | (tilde ? 0x80000000U : 0U),
             0x000e0000U | (shift ? (1U << 10) : 0U) | (is_signed ? (1U << 9) : 0U), Sched}};
}

Inst PopcReg(u32 rd, u32 rb, bool tilde = false) {
    return {{0xff007309U | (rd << 16), rb | (tilde ? 0x80000000U : 0U), 0U, Sched}};
}

Inst BrevReg(u32 rd, u32 rb) {
    return {{0x00007301U | (rd << 16), rb, 0U, Sched}};
}

Inst P2R(u32 rd, u32 ra, u32 mask, u32 byte_sel = 0U) {
    return {{0x00007803U | (rd << 16) | (ra << 24), mask, byte_sel << 12, Sched}};
}

Inst R2P(u32 ra, u32 mask, u32 byte_sel = 0U) {
    return {{0x00007804U | (ra << 24), mask, byte_sel << 12, Sched}};
}

Inst IabsReg(u32 rd, u32 rb) {
    return {{0xff007213U | (rd << 16), rb, 0U, Sched}};
}

Inst ImnmxReg(u32 rd, u32 ra, u32 rb, u32 pred4, bool is_signed) {
    return {{0x00007217U | (rd << 16) | (ra << 24), rb,
             0x03800000U | (pred4 << 23) | (is_signed ? (1U << 9) : 0U), Sched}};
}

Inst Redux(u32 urd, u32 ra, u32 mode_word2, u32 pred4 = 7U) {
    return {{0x000003c4U | (pred4 << 12) | (urd << 16) | (ra << 24), 0U, mode_word2, Sched}};
}

Inst R2ur(u32 urd, u32 ra, u32 pred4 = 7U) {
    return {{0x000003c2U | (pred4 << 12) | (urd << 16) | (ra << 24), 0U, 0x000e0000U, Sched}};
}

Inst VoteU(u32 urd, u32 up_dst, u32 mode, u32 p_in) {
    return {{0x00007886U | (urd << 16), 0U,
             0x08000000U | (p_in << 23) | (up_dst << 17) | (mode << 8), Sched}};
}

std::array<u32, 2> Rel50(s64 byte_offset) {
    const u64 raw = static_cast<u64>(byte_offset) & ((1ULL << 50) - 1ULL);
    return {static_cast<u32>(raw), static_cast<u32>((raw >> 32) & 0x3ffffU)};
}

class CustomComputeRig {
public:
    /// The context's helper threads make pipelines, so what changes the device has to come before.
    static std::unique_ptr<CustomComputeRig> Create(
        const std::function<void(Vulkan::Device&)>& before_context = {}) {
        auto vulkan = std::make_unique<HeadlessVulkan>();
        if (before_context) {
            before_context(*vulkan->device);
        }
        return std::unique_ptr<CustomComputeRig>(new CustomComputeRig(std::move(vulkan)));
    }

    u32 SubgroupSize() const {
        return vulkan->device->GetDefaultSubgroupSize();
    }

    /// The renderer can ask for 32 lanes in a compute shader that sees them.
    bool CanAskForGuestWarp() const {
        return vulkan->device->IsExtSubgroupSizeControlSupported() &&
               vulkan->device->IsGuestWarpSizeSupported(VK_SHADER_STAGE_COMPUTE_BIT);
    }

    void RequireFullWarp() const {
        if (SubgroupSize() < Vulkan::GuestWarpSize && !CanAskForGuestWarp()) {
            SKIP("this kernel needs a 32-lane warp; the compute subgroup has " << SubgroupSize()
                                                                              << " lanes");
        }
    }

    bool Run(std::span<const Inst> instructions, std::span<const u32> c1_words, u32 thread_x,
             u32 dispatch_x, std::span<const u32> init_words, std::span<u32> out_words,
             u32 reg_count = 32, u32 shared_bytes = 0, u32 local_bytes = 0,
             u8 push_constant_words = 0) {
        using namespace std::chrono_literals;
        const u32 inst_bytes = static_cast<u32>(instructions.size() * sizeof(Inst));
        const u32 c1_offset = (inst_bytes + 0xffU) / 0x100U * 0x100U;
        const u32 code_bytes = c1_offset + static_cast<u32>(c1_words.size() * sizeof(u32));

        std::vector<u8> control(0x100, 0);
        Put32(control, 0, VC::ControlMagic);
        Put32(control, 4, VC::ControlVersion);
        Put32(control, 0x38, inst_bytes);
        Put32(control, 0x40, c1_offset);
        Put32(control, 0x44, code_bytes);
        control[0x4c] = static_cast<u8>(reg_count);
        Put32(control, 0x50, local_bytes * 32U);
        control[0x56] = 5;
        Put32(control, 0x58, thread_x);
        Put32(control, 0x5c, 1);
        Put32(control, 0x60, 1);
        Put32(control, 0x64, shared_bytes);
        control[0xa9] = push_constant_words;
        control[0xb1] = 1;
        control[0xb2] = 1;
        const u32 end_of_bindings = (0x10 + push_constant_words * 4 + 0xf) / 0x10 * 0x10 + 0x20;
        control[0xba] = static_cast<u8>(end_of_bindings);
        control[0xbb] = static_cast<u8>(end_of_bindings >> 8);

        std::vector<u8> code(code_bytes, 0);
        std::memcpy(code.data(), instructions.data(), inst_bytes);
        if (!c1_words.empty()) {
            std::memcpy(code.data() + c1_offset, c1_words.data(), c1_words.size() * sizeof(u32));
        }

        const u64 serial = next_program++;
        VC::ProgramDesc desc{};
        desc.serial = serial;
        desc.control[5] = std::move(control);
        desc.code[5] = std::move(code);
        desc.stage_mask = 1u << 5;

        const size_t storage_bytes =
            (std::max)(init_words.size(), out_words.size()) * sizeof(u32);
        std::memset(data + kStorageOffset, 0xAA, storage_bytes);
        if (!init_words.empty()) {
            std::memcpy(data + kStorageOffset, init_words.data(), init_words.size() * sizeof(u32));
        }

        context->CreateProgram(desc);
        std::vector<u64> list;
        PushRecord(list, VC::Op::BindProgram,
                   VC::BindProgramPayload{.program_serial = serial, .stages = 1u << 5});
        const VC::BufferRange range{kPoolVa + kStorageOffset, storage_bytes};
        PushRecord(list, VC::Op::BindStorageBuffers,
                   VC::BindBuffersPayload{.stage = 5, .first = 0, .count = 1},
                   {reinterpret_cast<const u8*>(&range), sizeof(range)});
        PushRecord(list, VC::Op::Dispatch, VC::DispatchPayload{.x = dispatch_x, .y = 1, .z = 1});
        list.push_back(0);
        auto* end = reinterpret_cast<VC::RecordHeader*>(&list.back());
        end->op = static_cast<u16>(VC::Op::End);
        end->size = 8;

        VC::Submission sub{};
        sub.seq = ++next_seq;
        sub.queue = 0;
        sub.lists.push_back(std::move(list));
        sub.retained_serials = {serial, 1};
        const auto before = context->Stats();
        context->Submit(std::move(sub));
        if (!context->Wait(next_seq, 60s)) {
            return false;
        }
        const auto after = context->Stats();
        if (after.ops_failed != before.ops_failed || after.ops_unsupported != before.ops_unsupported) {
            return false;
        }
        std::memcpy(out_words.data(), data + kStorageOffset, out_words.size() * sizeof(u32));
        return true;
    }

private:
    static constexpr u64 kPoolVa = 0x5000'0000;
    static constexpr u64 kPoolSize = 4ull * 1024 * 1024;
    static constexpr u64 kStorageOffset = 0x1000;

    explicit CustomComputeRig(std::unique_ptr<HeadlessVulkan> vulkan_) : vulkan(std::move(vulkan_)) {
        data = memory.Add(kPoolVa, kPoolSize);
        context = std::make_unique<Vulkan::Nvn::Context>(
            *vulkan->device, vulkan->submit_mutex, nullptr,
            Vulkan::Nvn::ContextOptions{.allow_host_import = true});
        context->SetGuestMemory(&memory);
        context->CreatePool({.serial = 1, .guest_address = kPoolVa, .size = kPoolSize, .flags = 4});
    }

    static void Put32(std::vector<u8>& bytes, size_t off, u32 value) {
        std::memcpy(bytes.data() + off, &value, sizeof(value));
    }

    std::unique_ptr<HeadlessVulkan> vulkan;
    FakeMemory memory;
    u8* data{};
    std::unique_ptr<Vulkan::Nvn::Context> context;
    u64 next_program = 500;
    u64 next_seq = 0;
};

}

TEST_CASE("Amberlith SM86 scale dispatch matches its integer reference",
          "[nvn][ampere_direct_exec][amberlith]") {
    auto rig = CustomComputeRig::Create();

    constexpr std::array<Inst, 11> shader{{
        {{0x00007919U, 0x00000000U, 0x00002100U, 0x000fc000U}},
        {{0x00017919U, 0x00000000U, 0x00002500U, 0x000fc000U}},
        {{0x01017819U, 0x00000006U, 0x000006ffU, 0x000fc000U}},
        {{0x00007210U, 0x00000001U, 0x007e00ffU, 0x000fc000U}},
        {{0x00037819U, 0x00000002U, 0x000006ffU, 0x000fc000U}},
        {{0x00047ab9U, 0x0000c400U, 0x00000a00U, 0x000fc000U}},
        {{0x03027981U, 0x00000004U, 0x080e0900U, 0x000fc000U}},
        {{0x02027824U, 0x00000003U, 0x00000000U, 0x000fc000U}},
        {{0x03007986U, 0x00020002U, 0x08000904U, 0x000fc000U}},
        {{0x0000794dU, 0x00000000U, 0x03800000U, 0x000fc000U}},
        {{0x00007947U, 0xfffffff0U, 0x0383ffffU, 0x000fc000U}},
    }};

    constexpr u32 threads = 64;
    constexpr u32 groups = 2;
    constexpr u32 words = threads * groups;
    std::array<u32, 2 * words> input;
    std::fill(input.begin() + words, input.end(), 0xdeadbeefU);
    for (u32 index = 0; index < words; ++index) {
        input[index] = 0x01020304U + index * 0x00010203U;
    }
    std::array<u32, 2 * words> output{};
    constexpr u8 push_constant_words = (0x310 - 0x20) / 4;
    REQUIRE(rig->Run(shader, {}, threads, groups, input, output, 32, 0, 0, push_constant_words));
    for (u32 index = 0; index < words; ++index) {
        CAPTURE(index);
        CHECK(output[index] == input[index]);
        CHECK(output[words + index] == input[index] * 3 + index);
    }
}

TEST_CASE("Direct Ampere GPU execution: integer multiply, wide/hi, and IDP.2A",
          "[nvn][ampere_direct_exec]") {
    auto rig = Rig::Create();

    const std::array<Inst, 7> body{{
        ImadReg(16, 8, 9, 10, false),
        ImadReg(17, 8, 9, 10, true),
        ImadWideReg(18, 8, 9, 10, false, 0),
        ImadHiReg(20, 8, 9, 10, true),
        Idp2a(21, 8, 9, 10),
        SelReg(22, 255, 255, 0),
        MovImm(22, 0),
    }};
    const std::array<Inst, 7> prog{{
        ImadReg(16, 8, 9, 10, false),
        ImadReg(17, 8, 9, 10, true),
        ImadWideReg(18, 8, 9, 10, false, 0),
        ImadHiReg(20, 8, 9, 10, true),
        Idp2a(21, 8, 9, 10),
        MovImm(23, 1),
        SelReg(22, 23, ZeroGpr, 0),
    }};

    const std::vector<Words> cases{
        {0U, 0U, 0U, 0U},
        {3U, 7U, 11U, 0U},
        {0xffffffffU, 0xffffffffU, 0xffffffffU, 0xffffffffU},
        {0x80000001U, 0xfffffffdU, 0x12345678U, 0x9abcdef0U},
        {0x12345678U, 0x87654321U, 0xfedcba98U, 0x76543210U},
        {0xffff0002U, 0x00000304U, 100U, 0U},
    };
    const auto res = rig->Run(prog, cases);
    INFO(res.error);
    REQUIRE(res.error.empty());

    for (size_t i = 0; i < cases.size(); ++i) {
        const u32 a = cases[i][0], b = cases[i][1], clo = cases[i][2], chi = cases[i][3];
        const u64 wide = u64{a} * u64{b} + ((u64{chi} << 32) | clo);
        const bool carry =
            (u64{a} * u64{b} > ~((u64{chi} << 32) | clo));
        const s64 swide = static_cast<s64>(static_cast<s32>(a)) *
                              static_cast<s64>(static_cast<s32>(b)) +
                          static_cast<s64>((u64{chi} << 32) | clo);
        const u32 idp = (a & 0xffffU) * (b & 0xffU) + (a >> 16) * ((b >> 8) & 0xffU) + clo;
        CHECK(res.outputs[i][0] == a * b + clo);
        CHECK(res.outputs[i][1] == a * b - clo);
        CHECK(res.outputs[i][2] == static_cast<u32>(wide));
        CHECK(res.outputs[i][3] == static_cast<u32>(wide >> 32));
        CHECK(res.outputs[i][4] == static_cast<u32>(static_cast<u64>(swide) >> 32));
        CHECK(res.outputs[i][5] == idp);
        CHECK(res.outputs[i][6] == (carry ? 1U : 0U));
    }
}

TEST_CASE("Direct Ampere GPU execution: IADD3, LEA, IABS, IMNMX", "[nvn][ampere_direct_exec]") {
    auto rig = Rig::Create();

    const std::array<Inst, 8> prog{{
        Iadd3Reg(16, 8, 9, ZeroGpr, false, false, false, 0),
        Iadd3Reg(17, 10, 11, ZeroGpr, false, false, false, 7, 7, true, 0),
        Iadd3Reg(18, 8, 9, 10, false, true, false),
        LeaReg(19, 8, 9, ZeroGpr, 5, false, false, false, 1),
        LeaReg(20, 8, 11, 10, 5, true, false, false, 7, true, 1),
        IabsReg(21, 8),
        ImnmxReg(22, 8, 9, 7, true),
        ImnmxReg(23, 8, 9, 15, false),
    }};

    const std::vector<Words> cases{
        {0U, 0U, 0U, 0U},
        {0xffffffffU, 1U, 10U, 20U},
        {0x80000000U, 0xffffffffU, 0x12345678U, 0x9abcdef0U},
        {static_cast<u32>(-42), 17U, 0xdeadbeefU, 0xcafebabeU},
        {0x30000001U, 0x40000000U, 5U, 9U},
        {0x04000001U, 0x90000000U, 5U, 9U},
    };
    const auto res = rig->Run(prog, cases);
    INFO(res.error);
    REQUIRE(res.error.empty());

    for (size_t i = 0; i < cases.size(); ++i) {
        const u32 a = cases[i][0], b = cases[i][1], c = cases[i][2], d = cases[i][3];
        const u64 add_lo = u64{a} + b;
        const u32 carry0 = static_cast<u32>(add_lo >> 32);
        const u64 lea_lo = (u64{a} << 5) & 0xffffffffULL;
        const u64 lea_sum_lo = lea_lo + b;
        const u32 carry1 = static_cast<u32>(lea_sum_lo >> 32);
        const u32 lea_hi = ((c << 5) | (a >> 27)) + d + carry1;

        CHECK(res.outputs[i][0] == static_cast<u32>(add_lo));
        CHECK(res.outputs[i][1] == c + d + carry0);
        CHECK(res.outputs[i][2] == a - b + c);
        CHECK(res.outputs[i][3] == static_cast<u32>(lea_sum_lo));
        CHECK(res.outputs[i][4] == lea_hi);
        const s32 sa = static_cast<s32>(a);
        CHECK(res.outputs[i][5] == static_cast<u32>(sa == std::numeric_limits<s32>::min() ? sa : (sa < 0 ? -sa : sa)));
        CHECK(res.outputs[i][6] == static_cast<u32>((std::min)(static_cast<s32>(a), static_cast<s32>(b))));
        CHECK(res.outputs[i][7] == (std::max)(a, b));
    }
}

TEST_CASE("Direct Ampere GPU execution: logic, bitfield, shifts, predicates, P2R/R2P",
          "[nvn][ampere_direct_exec]") {
    auto rig = Rig::Create();

    const std::array<Inst, 14> prog{{
        Lop3Reg(16, 8, 9, 10, 0xcaU),
        ShfReg(17, 8, 11, 10, 2U, true, false, false),
        SgxtImm(18, 8, 12U, true),
        PrmtImm(19, 8, 10, 0x9421U),
        FloReg(20, 8, true, false),
        PopcReg(21, 8),
        BrevReg(22, 8),
        IsetpReg(1U, 0U, false, 0U, 7U, 8U, 9U),
        IsetpReg(1U, 0U, false, 0U, 7U, 10U, 10U, 7U, true, 0U),
        IsetpReg(2U, 0U, false, 2U, 7U, 8U, 9U),
        Plop3(1U, 3U, 0U, 2U, 7U, 0x3cU , 0x0cU ),
        R2P(8, 0x10U, 0U),
        MovImm(23, 0),
        P2R(23, 23, 0x1fU, 0U),
    }};

    const std::vector<Words> cases{
        {0U, 0U, 0U, 0U},
        {0x00000800U, 0x00001000U, 0xffffffffU, 4U},
        {0x80000f00U, 0x80000f00U, 0x12345678U, 17U},
        {0xffffffffU, 0x12345678U, 0x9abcdef0U, 63U},
        {0x12345678U, 0x87654321U, 0x80000000U, 70U},
    };
    const auto res = rig->Run(prog, cases);
    INFO(res.error);
    REQUIRE(res.error.empty());

    for (size_t i = 0; i < cases.size(); ++i) {
        const u32 a = cases[i][0], b = cases[i][1], c = cases[i][2], sh = cases[i][3];
        u32 expected_lop3 = (~a & c) | (a & b);
        const s64 packed = static_cast<s64>((u64{c} << 32) | a);
        const u32 safe_sh = (std::min)(sh, 63U);
        const s64 shifted = packed >> safe_sh;
        const s32 sgxt = static_cast<s32>(a << 20) >> 20;
        auto prmt_byte = [&](u32 idx) -> u32 {
            const u32 nib = (0x9421U >> (idx * 4)) & 0xfU;
            const u32 src = (nib & 4U) ? c : a;
            const u32 pos = (nib & 3U) * 8U;
            if (nib & 8U) {
                return ((src >> (pos + 7U)) & 1U) ? 0xffU : 0U;
            }
            return (src >> pos) & 0xffU;
        };
        const u32 prmt = prmt_byte(0) | (prmt_byte(1) << 8) | (prmt_byte(2) << 16) | (prmt_byte(3) << 24);
        const s32 flo_expected = [&] {
            if (a == 0 || a == 0xffffffffU) {
                return -1;
            }
            const u32 v = (static_cast<s32>(a) < 0) ? ~a : a;
            return 31 - std::countl_zero(v);
        }();
        u32 brev = 0;
        for (u32 bit = 0; bit < 32; ++bit) {
            if ((a >> bit) & 1U) {
                brev |= 1U << (31U - bit);
            }
        }
        const bool p0 = ((u64{c} << 32) | a) < ((u64{c} << 32) | b);
        const bool p2 = (a == b);
        const bool p1 = p0 ^ p2;
        const bool p3 = !p0 && p2;
        const bool p4 = ((a >> 4) & 1U) != 0U;
        const u32 pmask =
            u32{p0} | (u32{p1} << 1) | (u32{p2} << 2) | (u32{p3} << 3) | (u32{p4} << 4);

        CHECK(res.outputs[i][0] == expected_lop3);
        CHECK(res.outputs[i][1] == static_cast<u32>(shifted));
        CHECK(res.outputs[i][2] == static_cast<u32>(sgxt));
        CHECK(res.outputs[i][3] == prmt);
        CHECK(res.outputs[i][4] == static_cast<u32>(flo_expected));
        CHECK(res.outputs[i][5] == static_cast<u32>(std::popcount(a)));
        CHECK(res.outputs[i][6] == brev);
        CHECK(res.outputs[i][7] == pmask);
    }
}

TEST_CASE("Direct Ampere GPU execution: PRMT selects every byte with any selector",
          "[nvn][ampere_direct_exec][prmt]") {
    auto rig = Rig::Create();
    struct Permute {
        u32 a;
        u32 c;
        u32 sel;
    };
    const std::vector<Permute> permutes{
        {8, 255, 0x4410U},  {8, 255, 0x4432U},  {8, 255, 0x4440U},  {8, 255, 0x4443U},
        {255, 10, 0x3254U}, {8, 10, 0x3210U},   {8, 10, 0x7654U},   {8, 10, 0x6543U},
        {8, 10, 0x4321U},   {8, 10, 0x2107U},   {8, 10, 0x0123U},   {8, 10, 0x1032U},
        {8, 10, 0x5410U},   {8, 10, 0x5432U},   {8, 10, 0x7610U},   {8, 10, 0x7632U},
        {8, 10, 0xba98U},   {8, 10, 0x9810U},   {8, 10, 0x2198U},   {8, 10, 0xfedcU},
        {8, 10, 0x0000U},   {8, 10, 0x6521U},   {255, 255, 0x3210U}, {8, 255, 0xc210U},
    };
    const std::vector<Words> cases{
        {0U, 0U, 0U, 0U},
        {0x12345678U, 0U, 0x9abcdef0U, 0U},
        {0x80ff7f01U, 0U, 0x7f8001feU, 0U},
        {0xffffffffU, 0U, 0xffffffffU, 0U},
    };
    for (size_t first = 0; first < permutes.size(); first += 8) {
        std::vector<Inst> body;
        for (u32 i = 0; i < 8U; ++i) {
            const Permute& permute = permutes[first + i];
            body.push_back(PrmtImm(16U + i, permute.a, permute.c, permute.sel));
        }
        const auto res = rig->Run(body, cases);
        INFO(res.error);
        REQUIRE(res.error.empty());
        for (size_t i = 0; i < cases.size(); ++i) {
            for (size_t out = 0; out < 8; ++out) {
                const Permute& permute = permutes[first + out];
                const u64 a = permute.a == 255U ? 0U : cases[i][0];
                const u64 c = permute.c == 255U ? 0U : cases[i][2];
                const u64 bytes = a | (c << 32);
                u32 expected = 0U;
                for (u32 byte = 0; byte < 4U; ++byte) {
                    const u32 nib = (permute.sel >> (byte * 4U)) & 0xfU;
                    const u32 value = static_cast<u32>(bytes >> ((nib & 7U) * 8U)) & 0xffU;
                    expected |= ((nib & 8U) == 0U ? value : (value >> 7U) * 0xffU) << (byte * 8U);
                }
                INFO("selector " << permute.sel << " case " << i);
                CHECK(res.outputs[i][out] == expected);
            }
        }
    }
}

TEST_CASE("Direct Ampere GPU execution: UPRMT extends a signed byte into a uniform register",
          "[nvn][ampere_direct_exec][uprmt]") {
    auto rig = Rig::Create();

    const std::array<Inst, 6> program{
        R2ur(7, 8),
        R2ur(8, 9),
        Inst{{0x07047896, 0x00008880, 0x0800003f, 0x000fce00}},
        MovFromUr(16, 4),
        Inst{{0x08047896, 0x00008880, 0x0800003f, 0x000fcc00}},
        MovFromUr(17, 4),
    };
    const std::array<Words, 3> inputs{{{0x1234567f, 0x65432180}, {0xabcdef91, 0xfedcba23},
                                      {0xffff0000, 0x0000ffff}}};
    const std::array<Words, 3> expected{{{0x7f, 0xffffff80}, {0xffffff91, 0x23}, {0, 0xffffffff}}};
    const auto result = rig->Run(program, inputs);
    INFO(result.error);
    REQUIRE(result.error.empty());
    REQUIRE(result.outputs.size() == expected.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        CHECK(result.outputs[i][0] == expected[i][0]);
        CHECK(result.outputs[i][1] == expected[i][1]);
    }
}

TEST_CASE("Direct Ampere GPU execution: only compute shaders that see their lanes ask for 32",
          "[nvn][ampere_direct_exec]") {
    static PFN_vkCreateComputePipelines create;
    static std::atomic<u32> asked;
    asked = 0;
    // The table is the device's own and goes with it.
    auto rig = CustomComputeRig::Create([](Vulkan::Device& device) {
        auto& dispatch = const_cast<Vulkan::vk::DeviceDispatch&>(device.GetDispatchLoader());
        create = dispatch.vkCreateComputePipelines;
        dispatch.vkCreateComputePipelines = [](VkDevice logical, VkPipelineCache cache, u32 count,
                                               const VkComputePipelineCreateInfo* infos,
                                               const VkAllocationCallbacks* allocator,
                                               VkPipeline* pipelines) {
            for (u32 i = 0; i < count; ++i) {
                auto* next = static_cast<const VkBaseInStructure*>(infos[i].stage.pNext);
                for (; next != nullptr; next = next->pNext) {
                    using RequiredSize = VkPipelineShaderStageRequiredSubgroupSizeCreateInfoEXT;
                    constexpr VkStructureType required_size =
                        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO_EXT;
                    if (next->sType == required_size) {
                        const auto* size = reinterpret_cast<const RequiredSize*>(next);
                        asked += size->requiredSubgroupSize == Vulkan::GuestWarpSize ? 1 : 0;
                    }
                }
            }
            return create(logical, cache, count, infos, allocator, pipelines);
        };
    });
    if (!rig->CanAskForGuestWarp()) {
        SKIP("the device can't be asked for 32 lanes in a compute shader");
    }

    std::vector<u32> out(32);
    const std::array<Inst, 8> plain{{
        S2R(4, 33),
        MovC0(2, 0x20),
        MovC0(3, 0x24),
        MovImm(5, 7),
        MulImm(4, 4, 4),
        Add(2, 2, 4),
        Stg(2, 0, 5),
        Exit,
    }};
    REQUIRE(rig->Run(plain, {}, 32, 1, {}, out));
    CHECK(std::ranges::count(out, 7U) == 32);
    CHECK(asked == 0);

    const std::array<Inst, 10> counts_lanes{{
        S2R(4, 33),
        MovC0(2, 0x20),
        MovC0(3, 0x24),
        MovImm(5, 1),
        Redux(4, 5, 0xc000U),
        MovFromUr(5, 4),
        MulImm(4, 4, 4),
        Add(2, 2, 4),
        Stg(2, 0, 5),
        Exit,
    }};
    REQUIRE(rig->Run(counts_lanes, {}, 32, 1, {}, out));
    CHECK(asked > 0);
    CHECK(std::ranges::count(out, 32U) == 32);
}

TEST_CASE("Direct Ampere GPU execution: REDUX counts active lanes in one subgroup",
          "[nvn][ampere_direct_exec]") {
    auto rig = CustomComputeRig::Create();
    const u32 lanes = (std::min)(rig->SubgroupSize(), Vulkan::GuestWarpSize);
    REQUIRE(lanes > 0);
    const std::array<Inst, 10> shader{{
        S2R(4, 33),
        MovC0(2, 0x20),
        MovC0(3, 0x24),
        MovImm(5, 1),
        Redux(4, 5, 0xc000U),
        MovFromUr(5, 4),
        MulImm(4, 4, 4),
        Add(2, 2, 4),
        Stg(2, 0, 5),
        Exit,
    }};
    std::vector<u32> out(lanes);
    REQUIRE(rig->Run(shader, {}, lanes, 1, {}, out));
    for (const u32 count : out) {
        CHECK(count == lanes);
    }
}

TEST_CASE("Direct Ampere GPU execution: REDUX counts 32 lanes with 64 threads",
          "[nvn][ampere_direct_exec][amd_lanes]") {
    auto rig = CustomComputeRig::Create();
    WARN("the driver's own subgroup has " << rig->SubgroupSize() << " lanes");
    const std::array<Inst, 10> shader{{
        S2R(4, 33),
        MovC0(2, 0x20),
        MovC0(3, 0x24),
        MovImm(5, 1),
        Redux(4, 5, 0xc000U),
        MovFromUr(5, 4),
        MulImm(4, 4, 4),
        Add(2, 2, 4),
        Stg(2, 0, 5),
        Exit,
    }};
    std::vector<u32> out(64);
    REQUIRE(rig->Run(shader, {}, 64, 1, {}, out));
    WARN("counted " << out[0] << " lanes in the first thread, " << out[63] << " in the last");
    CHECK(std::ranges::count(out, 32U) == 64);
}

TEST_CASE("Direct Ampere GPU execution: multi-lane warp ops and BRXU jump table",
          "[nvn][ampere_direct_exec]") {
    auto rig = CustomComputeRig::Create();

    SECTION("32-thread REDUX, R2UR, VOTEU, UIADD3, @UPn") {
        rig->RequireFullWarp();
        const std::array<Inst, 27> shader{{
            S2R(4, 33),
            MovC0(2, 0x20),
            MovC0(3, 0x24),
            ImadImm(5, 4, 2, ZeroGpr),
            {{0x00007810U | (5U << 16) | (5U << 24), static_cast<u32>(-10), 0x07ffe0ffU, Sched}},
            Redux(4, 5, 0xc000U),
            Redux(5, 5, 0x10200U),
            IsetpReg(6U, 0U, false, 0U, 7U, 4U, ZeroGpr),
            UMovImm(6, 999),
            R2ur(6, 5, 0U),
            VoteU(7, 0U, 1U, 0U),
            UMovImm(8, 0x99U),
            {{0x00000882U | (8U << 16), 0x77U, 0U, Sched}},
            LeaReg(6, 4, 2, ZeroGpr, 5U, false, false, false, 1U),
            Iadd3Reg(7, 3, ZeroGpr, ZeroGpr, false, false, false, 7U, 7U, true, 1U),
            Stg(6, 0U, 5U),
            MovFromUr(9, 4U), Stg(6, 4U, 9U),
            MovFromUr(9, 5U), Stg(6, 8U, 9U),
            MovFromUr(9, 6U), Stg(6, 12U, 9U),
            MovFromUr(9, 7U), Stg(6, 16U, 9U),
            MovFromUr(9, 8U), Stg(6, 20U, 9U),
            Exit,
        }};
        auto patched = shader;
        patched[7] = {{0x0000780cU | (4U << 24), 10U, (7U << 23) | (7U << 20) | (0U << 17) | (6U << 12), Sched}};

        std::vector<u32> out(32 * 8, 0);
        REQUIRE(rig->Run(patched, {}, 32, 1, {}, out));

        s32 expected_sum = 0;
        s32 expected_min = std::numeric_limits<s32>::max();
        for (u32 t = 0; t < 32; ++t) {
            const s32 v = static_cast<s32>(t * 2) - 10;
            expected_sum += v;
            expected_min = (std::min)(expected_min, v);
        }
        CHECK(out[1] == static_cast<u32>(expected_sum));
        CHECK(out[2] == static_cast<u32>(expected_min));
        CHECK(out[3] == 10U);
        CHECK(out[4] == 0xfffffc00U);
        CHECK(out[5] == 0x77U);
    }

    SECTION("BRXU uniform jump table with c1 targets") {
        const auto rel_brxu = Rel50(-12 * 16);
        const std::array<Inst, 21> shader{{
            S2R(4, SR_CTAID_X),
            MovC0(2, 0x20),
            MovC0(3, 0x24),
            LeaReg(6, 4, 2, ZeroGpr, 2U, false, false, false, 0U),
            Iadd3Reg(7, 3, ZeroGpr, ZeroGpr, false, false, false, 7U, 7U, true, 0U),
            Ldg(5, 6, 0U),
            R2ur(4, 5, 7U),
            {{0x0400788cU, 3U, 0x0bf01070U, Sched}},
            {{0x04047887U, 3U, 0x08000000U, Sched}},
            {{0x04047899U, 2U, 0x0800063fU, Sched}},
            {{0x04047abbU, (1U << 22), 0x08000800U, Sched}},
            {{0x04007958U, rel_brxu[0], 0x0b800000U | rel_brxu[1], Sched}},
            MovImm(9, 100U), Stg(6, 16U, 9U), Exit,
            MovImm(9, 201U), Stg(6, 16U, 9U), Exit,
            MovImm(9, 302U), Stg(6, 16U, 9U), Exit,
        }};
        const auto rel_brxu2 = Rel50(-12 * 16);
        std::vector<Inst> full(shader.begin(), shader.end());
        full[11] = {{0x04007958U, rel_brxu2[0], 0x0b800000U | rel_brxu2[1], Sched}};
        full.push_back(MovImm(9, 403U));
        full.push_back(Stg(6, 16U, 9U));
        full.push_back(Exit);
        const auto self_rel = Rel50(-16);
        full.push_back({{0x00007947U, self_rel[0], 0x03800000U | self_rel[1], Sched}});

        const std::vector<u32> c1{12U * 16U, 15U * 16U, 18U * 16U, 21U * 16U};
        const std::vector<u32> init{2U, 0U, 99U, 1U, 0U, 0U, 0U, 0U};
        std::vector<u32> out(8, 0);
        REQUIRE(rig->Run(full, c1, 1, 4, init, out));
        CHECK(out[4] == 302U);
        CHECK(out[5] == 100U);
        CHECK(out[6] == 403U);
        CHECK(out[7] == 201U);

        constexpr u32 base = 18U * 16U;
        const auto relative = Rel50(base - 12U * 16U);
        full[11] = {{0x04000958U, relative[0], 0x0b800000U | relative[1], Sched}};
        const std::vector<u32> offsets{12U * 16U - base, 15U * 16U - base, 0, 21U * 16U - base};
        std::fill(out.begin(), out.end(), 0);
        REQUIRE(rig->Run(full, offsets, 1, 4, init, out));
        CHECK(out[4] == 302U);
        CHECK(out[5] == 100U);
        CHECK(out[6] == 100U);
        CHECK(out[7] == 201U);
    }

    SECTION("Predicated calls and returns preserve per-lane fallthrough") {
        const auto call_rel = Rel50(2 * 16);
        const auto early_return_rel = Rel50(-14 * 16);
        const auto final_return_rel = Rel50(-16 * 16);
        const std::array<Inst, 16> shader{{
            S2R(4, 33),
            MovC0(2, 0x20),
            MovC0(3, 0x24),
            LeaReg(6, 4, 2, ZeroGpr, 2U, false, false, false, 0U),
            Iadd3Reg(7, 3, ZeroGpr, ZeroGpr, false, false, false, 7U, 7U, true, 0U),
            MovImm(9, 0),
            {{0x0400780cU, 2U, 0x03f01000U, Sched}},
            {{0x0400780cU, 0U, 0x03f22000U, Sched}},
            MovImm(11, 10 * 16),
            {{0x00000944U, call_rel[0], 0x03c00000U | call_rel[1], Sched}},
            Stg(6, 0, 9),
            Exit,
            MovImm(9, 100),
            {{0x0b001950U, early_return_rel[0], 0x03c00000U | early_return_rel[1], Sched}},
            MovImm(9, 200),
            {{0x0b007950U, final_return_rel[0], 0x03c00000U | final_return_rel[1], Sched}},
        }};
        std::vector<u32> out(4);
        REQUIRE(rig->Run(shader, {}, 4, 1, {}, out));
        CHECK(out == std::vector<u32>{100, 200, 0, 0});
    }
}

TEST_CASE("Direct Ampere GPU execution: high GPRs + UR40 + @UPn + Tier 2 FFMA",
          "[nvn][ampere_direct_exec]") {
    auto rig = Rig::Create();

    const std::array<Inst, 10> prog{{
        UMovImm(40U, 0x40000000U),
        MovReg(220U, 8U),
        MovReg(239U, 9U),
        {{0xdc007e23U | (250U << 16), 40U, 0x080000efU, Sched}},
        MovFromUr(16U, 40U),
        {{0x2800788cU, 0x40000001U, (4U << 17) | (7U << 20) | (7U << 23) | (1U << 12) | 0x08000000U, Sched}},
        {{0x00107882U | (41U << 16), 11U, 0U, Sched}},
        {{0x00107882U | (41U << 16), 22U, 0U, Sched}},
        MovReg(17U, 250U),
        MovFromUr(18U, 41U),
    }};
    auto patched = prog;
    patched[3] = {{0xdcfa7e23U, 40U, 0x080000efU, Sched}};
    patched[6] = UMovImm(41U, 11U);
    patched[7] = {{0x00004882U | (41U << 16), 22U, 0U, Sched}};

    const std::vector<Words> cases{
        {std::bit_cast<u32>(3.0f), std::bit_cast<u32>(4.0f)},
        {std::bit_cast<u32>(-1.5f), std::bit_cast<u32>(6.0f)},
    };
    const auto res = rig->Run(patched, cases);
    INFO(res.error);
    REQUIRE(res.error.empty());

    CHECK(res.outputs[0][0] == 0x40000000U);
    CHECK(res.outputs[0][1] == std::bit_cast<u32>(14.0f));
    CHECK(res.outputs[0][2] == 22U);
    CHECK(res.outputs[1][0] == 0x40000000U);
    CHECK(res.outputs[1][1] == std::bit_cast<u32>(-7.0f));
    CHECK(res.outputs[1][2] == 22U);
}

TEST_CASE("Direct Ampere GPU execution: Tier 2 FP32 ALU and predicated if-conversion",
          "[nvn][ampere_direct_exec]") {
    auto rig = Rig::Create();

    const std::array<Inst, 13> prog{{
        {{0x08107223U, 0x40000009U, 0x0000010aU, Sched}},
        {{0x08117220U, 0x00000009U, (5U << 20) | (1U << 16), Sched}},
        {{0x08127821U, 0x3f000000U, (1U << 13), Sched}},
        {{0x0800720bU, 0x00000009U, (7U << 23) | (1U << 20) | (0U << 17) | (1U << 12), Sched}},
        {{0x08137208U, 0x0000000aU, 0U, Sched}},
        {{0x0814720aU, 0x00000009U, (7U << 23) | (4U << 12), Sched}},
        {{0x08157209U, 0x00000009U, (7U << 23) | (1U << 17), Sched}},
        {{0x00167308U, 0x0000000aU, (4U << 10), Sched}},
        MovImm(23U, 10U),
        {{0x0b00780cU, 0U, (7U << 23) | (7U << 20) | (2U << 17) | (5U << 12), Sched}},
        {{0x00172802U, 77U, 0x00000f00U, Sched}},
        {{0x0b00280cU, 1U, (2U << 23) | (3U << 20) | (2U << 17) | (2U << 12), Sched}},
        {{0x17172810U, 5U, 0x07ffe0ffU, Sched}},
    }};

    const std::vector<Words> cases{
        {std::bit_cast<u32>(1.5f), std::bit_cast<u32>(-2.0f), std::bit_cast<u32>(4.0f), 1U},
        {std::bit_cast<u32>(-0.25f), std::bit_cast<u32>(3.0f), std::bit_cast<u32>(2.0f), 2U},
        {std::bit_cast<u32>(0.75f), 0x7fc00000U, std::bit_cast<u32>(2.0f), 0U},
    };
    const auto res = rig->Run(prog, cases);
    INFO(res.error);
    REQUIRE(res.error.empty());

    CHECK(res.outputs[0][0] == std::bit_cast<u32>(1.0f));
    CHECK(res.outputs[0][1] == std::bit_cast<u32>(-6.0f));
    CHECK(res.outputs[0][2] == std::bit_cast<u32>(1.0f));
    CHECK(res.outputs[0][3] == std::bit_cast<u32>(4.0f));
    CHECK(res.outputs[0][4] == std::bit_cast<u32>(1.0f));
    CHECK(res.outputs[0][5] == std::bit_cast<u32>(-2.0f));
    CHECK(std::abs(std::bit_cast<f32>(res.outputs[0][6]) - 0.25f) < 1e-5f);
    CHECK(res.outputs[0][7] == 82U);

    CHECK(res.outputs[1][0] == std::bit_cast<u32>(2.75f));
    CHECK(res.outputs[1][1] == std::bit_cast<u32>(-1.5f));
    CHECK(res.outputs[1][2] == std::bit_cast<u32>(0.25f));
    CHECK(res.outputs[1][3] == std::bit_cast<u32>(-0.25f));
    CHECK(res.outputs[1][4] == std::bit_cast<u32>(0.0f));
    CHECK(res.outputs[1][5] == std::bit_cast<u32>(-0.25f));
    CHECK(std::abs(std::bit_cast<f32>(res.outputs[1][6]) - 0.5f) < 1e-5f);
    CHECK(res.outputs[1][7] == 77U);

    CHECK((res.outputs[2][5] & 0x7fffffffU) > 0x7f800000U);
    CHECK(res.outputs[2][7] == 10U);
}

TEST_CASE("Direct Ampere GPU execution: Batch B1 FP16 ALU, comparisons, and MUFU.F16",
          "[nvn][ampere_direct_exec]") {
    auto rig = Rig::Create();

    const std::array<Inst, 10> checked_prog{{
        {{0x08107230U, 9U, 0U, Sched}},
        {{0x08117232U, 9U, 0U, Sched}},
        {{0x08127231U, 9U, (1U << 15) | (7U << 23) | 10U, Sched}},
        {{0x08137231U, 9U, (1U << 22) | (2U << 17) | (1U << 13) | 11U, Sched}},
        {{0x08147240U, 9U, (7U << 23), Sched}},
        {{0x08157233U, 9U, (7U << 23) | (1U << 12), Sched}},
        {{0x08007234U, 9U, (7U << 23) | (1U << 20) | (0U << 17) | (4U << 12), Sched}},
        MovImm(22U, 222U),
        {{0x00160802U, 111U, 0x00000f00U, Sched}},
        {{0x00177308U, (1U << 28) | 9U, (4U << 10) | (1U << 9), Sched}},
    }};

    const std::vector<Words> cases{
        {0xc0003e00U, 0x44003800U, 0x4900c200U, 0x00004680U},
    };
    const auto res = rig->Run(checked_prog, cases);
    INFO(res.error);
    REQUIRE(res.error.empty());

    CHECK(res.outputs[0][0] == 0x40004000U);
    CHECK(res.outputs[0][1] == 0xc8003a00U);
    CHECK(res.outputs[0][2] == 0x40000000U);
    CHECK(res.outputs[0][3] == 0x3c003800U);
    CHECK(res.outputs[0][4] == 0xc0003800U);
    CHECK(res.outputs[0][5] == 0xffff0000U);
    CHECK(res.outputs[0][6] == 111U);
    CHECK((res.outputs[0][7] & 0xffffU) == 0x3400U);
}

TEST_CASE("Direct Ampere GPU execution: Batch B1 scalar/packed conversions and FRND/FSWZADD",
          "[nvn][ampere_direct_exec]") {
    auto rig = Rig::Create();

    const std::array<Inst, 8> prog{{
        {{0x0810723eU, 9U, 0U, Sched}},
        {{0xff11723eU, 9U, (1U << 14) | 11U, Sched}},
        {{0x00127307U, 8U, (2U << 20) | (1U << 14) | (2U << 11), Sched}},
        {{0x00137305U, 8U, 0x00207100U, Sched}},
        {{0x00147306U, (1U << 28) | 10U, 0x00001400U, Sched}},
        MovImm(21U, 0x51800000U),
        {{0x00167311U, 21U, 0x0021d800U, Sched}},
        {{0x00157312U, 22U, 0x00301000U, Sched}},
    }};

    const std::vector<Words> cases{
        {std::bit_cast<u32>(-3.75f), std::bit_cast<u32>(2.25f), 0x00ff8040U, 0x12345678U},
    };
    const auto res = rig->Run(prog, cases);
    INFO(res.error);
    REQUIRE(res.error.empty());

    CHECK(res.outputs[0][0] == 0xc3804080U);
    CHECK(res.outputs[0][1] == 0x56784080U);
    CHECK(res.outputs[0][2] == std::bit_cast<u32>(-4.0f));
    CHECK(res.outputs[0][3] == static_cast<u32>(-4));
    CHECK(res.outputs[0][4] == std::bit_cast<u32>(-128.0f));
    CHECK(res.outputs[0][5] == 0x51800000U);
    CHECK(res.outputs[0][6] == 0U);
    CHECK(res.outputs[0][7] == 0x10U);
}

TEST_CASE("Direct Ampere GPU execution: Batch B2 shared, LDGSTS dynamic enable, and global atomics",
          "[nvn][ampere_direct_exec]") {
    auto rig = CustomComputeRig::Create();

    const std::array<Inst, 29> shader{{
        S2R(4, 33),
        MovC0(2, 0x20),
        MovC0(3, 0x24),
        {{0x0400780cU, 0U, (7U << 23) | (7U << 20) | (0U << 17) | (2U << 12), Sched}},
        MovImm(10U, 0U),
        MovImm(11U, 0U),
        {{0x000a0202U, 2U, 0x00000f00U, Sched}},
        {{0x000b0202U, 3U, 0x00000f00U, Sched}},
        {{0x040c7824U, 16U, 0x078e02ffU, Sched}},
        {{0x0a0c7faeU, 0U, 0x0c101c00U, Sched}},
        {{0x000079afU, 0U, 0U, Sched}},
        {{0x0000791aU, 0x8000U, 0U, Sched}},
        {{0x00007b1dU, 0U, 0U, Sched}},
        {{0xff000388U, (64U << 8) | ZeroGpr, (4U << 9), Sched}},
        {{0x00007b1dU, 0U, 0U, Sched}},
        {{0x040d7810U, 1U, 0x07ffe0ffU, Sched}},
        {{0xff0e738cU, (64U << 8) | 13U, 0U, Sched}},
        {{0x00007b1dU, 0U, 0U, Sched}},
        {{0xff0f0984U, (0U << 8), (6U << 9) & ~0x08000000U, Sched}},
        MovImm(15U, 0U),
        Exit,
    }};
    std::vector<Inst> full(shader.begin(), shader.begin() + 18);
    auto append = [&](Inst i) { full.push_back(i); };
    append({{0x0400780cU, 0U, (7U << 23) | (7U << 20) | (1U << 17) | (5U << 12), Sched}});
    append({{0x0000194dU, 0U, 0x03800000U, Sched}});
    append({{0xff107984U, (0U << 8), (4U << 9), Sched}});
    append({{0xff117984U, (4U << 8), (4U << 9), Sched}});
    append({{0xff127984U, (16U << 8), (4U << 9), Sched}});
    append({{0xff137984U, (64U << 8), (4U << 9), Sched}});
    append(MovImm(20U, 7U));
    append({{0x021573a8U, (32U << 8) | 20U, 0x001ee100U, Sched}});
    full.pop_back();
    append({{0x021573a8U, (16U << 8) | 20U, 0x001ee100U, Sched}});
    append(MovImm(22U, 120U));
    append({{0x0200798eU, (20U << 8) | 22U, 0x0010e100U | (1U << 9) | (2U << 23), Sched}});
    append(MovImm(22U, 0xfeU));
    append({{0xff007387U, (0x10U << 8) | 22U, 0x00100000U | (0U << 9), Sched}});
    append({{0xff177983U, (0x10U << 8), 0x00100000U | (1U << 9), Sched}});
    append(Stg(2U, 32U, 16U));
    append(Stg(2U, 36U, 17U));
    append(Stg(2U, 40U, 18U));
    append(Stg(2U, 44U, 19U));
    append(Stg(2U, 48U, 21U));
    append(Stg(2U, 52U, 23U));
    append(Exit);

    const std::vector<u32> init{0x11223344U, 0x55667788U, 3U, 4U, 100U, 50U, 0U, 0U};
    std::vector<u32> out(16, 0U);
    REQUIRE(rig->Run(full, {}, 4, 1, init, out, 32, 1024, 256));
    CHECK(out[8] == 0x11223344U);
    CHECK(out[9] == 0x55667788U);
    CHECK(out[10] == 0U);
    CHECK(out[11] == 10U);
    CHECK(out[12] == 100U);
    CHECK(out[4] == 107U);
    CHECK(out[5] == 120U);
    CHECK(out[13] == static_cast<u32>(-2));
}

namespace {

[[nodiscard]] u16 FloatToHalfRn(f32 value) noexcept {
    const u32 bits = std::bit_cast<u32>(value);
    const u32 sign = (bits >> 16) & 0x8000U;
    const u32 mag = bits & 0x7fffffffU;
    if (mag == 0U) {
        return static_cast<u16>(sign);
    }
    if (mag >= 0x7f800000U) {
        return static_cast<u16>(sign | 0x7c00U | ((mag & 0x007fffffU) != 0 ? 0x0200U : 0U));
    }
    if (mag < 0x38800000U) {
        const u32 exp = mag >> 23;
        const u32 mant = (mag & 0x007fffffU) | 0x00800000U;
        const u32 shift = 126U - exp;
        if (shift > 24U) {
            return static_cast<u16>(sign);
        }
        const u32 half_mag = mant >> shift;
        const u32 rem = mant & ((1U << shift) - 1U);
        const u32 halfway = 1U << (shift - 1U);
        const u32 rounded =
            half_mag + ((rem > halfway || (rem == halfway && (half_mag & 1U))) ? 1U : 0U);
        return static_cast<u16>(sign | rounded);
    }
    const u32 rounded = mag + 0xfffU + ((mag >> 13) & 1U);
    if (rounded >= 0x47800000U) {
        return static_cast<u16>(sign | 0x7c00U);
    }
    return static_cast<u16>(sign | ((rounded - 0x38000000U) >> 13));
}

[[nodiscard]] f32 HalfToFloat(u16 h) noexcept {
    const u32 sign = u32{h & 0x8000U} << 16;
    const u32 exp = (h >> 10) & 0x1fU;
    const u32 frac = h & 0x3ffU;
    if (exp == 0U) {
        if (frac == 0U) {
            return std::bit_cast<f32>(sign);
        }
        f32 v = static_cast<f32>(frac) * 0x1p-24f;
        return sign != 0U ? -v : v;
    }
    if (exp == 31U) {
        return std::bit_cast<f32>(sign | 0x7f800000U | (frac != 0U ? 0x00400000U : 0U));
    }
    return std::bit_cast<f32>(sign | ((exp + 112U) << 23) | (frac << 13));
}

[[nodiscard]] u32 PackF16Pair(f32 lo, f32 hi) noexcept {
    return u32{FloatToHalfRn(lo)} | (u32{FloatToHalfRn(hi)} << 16);
}

}

TEST_CASE("Amberlith SM86 HMMA.F32 matches its integer matrix reference",
          "[nvn][ampere_direct_exec][amberlith]") {
    const u64 prev_program_id = Settings::GetCurrentProgramID();
    Settings::SetCurrentProgramID(OcarinaOfTimeProgramId);
    SCOPE_EXIT { Settings::SetCurrentProgramID(prev_program_id); };
    auto rig = CustomComputeRig::Create();
    rig->RequireFullWarp();

    constexpr std::array<Inst, 16> shader{{
        {{0x00007919U, 0x00000000U, 0x00002100U, 0x000fc000U}},
        {{0x00017819U, 0x00000005U, 0x000006ffU, 0x000fc000U}},
        {{0x00047ab9U, 0x0000c400U, 0x00000a00U, 0x000fc000U}},
        {{0x01087981U, 0x00000004U, 0x080e0900U, 0x000fc000U}},
        {{0x01097981U, 0x00000404U, 0x080e0900U, 0x000fc000U}},
        {{0x010a7981U, 0x00000804U, 0x080e0900U, 0x000fc000U}},
        {{0x010b7981U, 0x00000c04U, 0x080e0900U, 0x000fc000U}},
        {{0x010c7981U, 0x00001004U, 0x080e0900U, 0x000fc000U}},
        {{0x010d7981U, 0x00001404U, 0x080e0900U, 0x000fc000U}},
        {{0x0810723cU, 0x0000000cU, 0x000018ffU, 0x000fc000U}},
        {{0x01007986U, 0x00040010U, 0x08000904U, 0x000fc000U}},
        {{0x01007986U, 0x00040411U, 0x08000904U, 0x000fc000U}},
        {{0x01007986U, 0x00040812U, 0x08000904U, 0x000fc000U}},
        {{0x01007986U, 0x00040c13U, 0x08000904U, 0x000fc000U}},
        {{0x0000794dU, 0x00000000U, 0x03800000U, 0x000fc000U}},
        {{0x00007947U, 0xfffffff0U, 0x0383ffffU, 0x000fc000U}},
    }};

    u32 seed = 0x2545f491U;
    const auto quarters = [&] {
        seed = seed * 1664525U + 1013904223U;
        const s32 step = static_cast<s32>((seed >> 24) % 12);
        return step < 6 ? step - 6 : step - 5;
    };
    std::array<std::array<s32, 16>, 16> a;
    std::array<std::array<s32, 8>, 16> b;
    for (auto& row : a) {
        std::ranges::generate(row, quarters);
    }
    for (auto& row : b) {
        std::ranges::generate(row, quarters);
    }
    const auto pack = [](s32 lo, s32 hi) { return PackF16Pair(lo * 0.25f, hi * 0.25f); };
    constexpr u32 lanes = 32;
    constexpr u32 stride = 8;
    constexpr u32 output_offset = 0x400 / sizeof(u32);
    std::array<u32, output_offset + lanes * stride> words{};
    for (u32 lane = 0; lane < lanes; ++lane) {
        const u32 row = lane / 4;
        const u32 k = 2 * (lane % 4);
        const std::array packed{pack(a[row][k], a[row][k + 1]),
                                pack(a[row + 8][k], a[row + 8][k + 1]),
                                pack(a[row][k + 8], a[row][k + 9]),
                                pack(a[row + 8][k + 8], a[row + 8][k + 9]),
                                pack(b[k][row], b[k + 1][row]),
                                pack(b[k + 8][row], b[k + 9][row])};
        std::ranges::copy(packed, words.begin() + lane * stride);
        std::fill_n(words.begin() + output_offset + lane * stride, 4, 0xdeadbeefU);
    }
    decltype(words) output{};
    constexpr u8 push_constant_words = (0x310 - 0x20) / 4;
    REQUIRE(rig->Run(shader, {}, lanes, 1, words, output, 32, 0, 0, push_constant_words));
    s32 total = 0;
    for (u32 lane = 0; lane < lanes; ++lane) {
        for (u32 element = 0; element < 4; ++element) {
            const u32 row = lane / 4 + (element / 2) * 8;
            const u32 column = 2 * (lane % 4) + element % 2;
            s32 sixteenths = 0;
            for (u32 k = 0; k < 16; ++k) {
                sixteenths += a[row][k] * b[k][column];
            }
            total += sixteenths;
            CAPTURE(row, column);
            CHECK(output[output_offset + lane * stride + element] ==
                  std::bit_cast<u32>(sixteenths / 16.0f));
        }
    }
    CHECK(total == -176);
}

TEST_CASE("Direct Ampere GPU execution: Batch B3 SHFL, MATCH.ALL, MOVM, LDSM, and HMMA",
          "[nvn][ampere_direct_exec]") {
    const u64 prev_program_id = Settings::GetCurrentProgramID();
    Settings::SetCurrentProgramID(OcarinaOfTimeProgramId);
    SCOPE_EXIT { Settings::SetCurrentProgramID(prev_program_id); };

    auto rig = CustomComputeRig::Create();
    rig->RequireFullWarp();

    const auto stg_at = [](u32 base_reg, u32 val_reg, u32 byte_offset) -> Inst {
        return Stg(base_reg, byte_offset, val_reg);
    };
    const auto ldg_at = [](u32 dst_reg, u32 base_reg, u32 byte_offset) -> Inst {
        return Ldg(dst_reg, base_reg, byte_offset);
    };
    std::vector<Inst> prog{
        S2R(4U, 33U),
        MovC0(2U, 0x20U),
        MovC0(3U, 0x24U),
        LeaReg(6U, 4U, 2U, ZeroGpr, 2U, false, false, false, 0U),
        Iadd3Reg(7U, 3U, ZeroGpr, ZeroGpr, false, false, false, 7U, 7U, true, 0U),
        ldg_at(8U, 6U, 0U),
        ldg_at(9U, 6U, 128U),
        ldg_at(10U, 6U, 256U),
        ldg_at(11U, 6U, 384U),
        ldg_at(12U, 6U, 512U),
        ldg_at(13U, 6U, 640U),
        ldg_at(14U, 6U, 768U),
        MovImm(15U, 0U),
        {{0x04107824U, 4U, 0x078e02ffU, Sched}},
        {{0x10007388U, 8U, (4U << 9), Sched}},
        {{0x00007b1dU, 0U, 0U, Sched}},
        {{0x04117f89U, (3U << 26) | (1U << 21) | (0x1fU << 8), 0x000e0000U, Sched}},
        MovImm(18U, 77U),
        {{0x12ff73a1U, 0U, (0U << 17), Sched}},
        {{0x04ff73a1U, 0U, (1U << 17), Sched}},
        MovImm(21U, 1U),
        MovImm(22U, 2U),
        SelReg(20U, 21U, ZeroGpr, 0U),
        SelReg(23U, 22U, ZeroGpr, 1U),
        Iadd3Reg(20U, 20U, 23U, ZeroGpr),
        {{0x0812723aU, 0U, 0U, Sched}},
        {{0x04167824U, 16U, 0x078e02ffU, Sched}},
        {{0x1613783bU, 0U, 0x00000000U, Sched}},
        {{0x1615783bU, 0U, 0x00004000U, Sched}},
        {{0x0818723cU, 12U, (1U << 11) | 14U, Sched}},
        {{0x081a023cU, 12U, 255U, Sched}},
        stg_at(6U, 17U, 1024U),
        stg_at(6U, 20U, 1152U),
        stg_at(6U, 18U, 1280U),
        stg_at(6U, 19U, 1408U),
        stg_at(6U, 21U, 1536U),
        stg_at(6U, 24U, 1664U),
        stg_at(6U, 25U, 1792U),
        stg_at(6U, 26U, 1920U),
        Exit,
    };

    std::array<std::array<f32, 16>, 16> A{};
    std::array<std::array<f32, 8>, 16> B{};
    std::array<std::array<f32, 8>, 16> C{};
    for (u32 r = 0; r < 16; ++r) {
        for (u32 c = 0; c < 8; ++c) {
            A[r][c] = static_cast<f32>((r + c) % 5) * 0.5f - 0.5f;
            A[r][c + 8] = static_cast<f32>((r * 3 + c) % 4) * 0.25f;
            B[r][c] = (r < 8) ? static_cast<f32>(((r + c) % 4) + 1) * 0.5f
                              : static_cast<f32>((r + c) % 3) * 0.25f;
            C[r][c] = 0.25f * static_cast<f32>((r + c) % 3);
        }
    }
    for (u32 k = 0; k < 16; ++k) {
        A[0][k] = 0.0f;
        B[k][0] = 0.0f;
    }
    A[0][0] = 2048.0f;
    A[0][1] = 1.0f;
    B[0][0] = 1.0f;
    B[1][0] = 1.0f;
    A[0][8] = 0.5f;
    B[8][0] = 1.0f;
    C[0][0] = 0.0f;

    std::vector<u32> init(512, 0U);
    for (u32 t = 0; t < 32; ++t) {
        const u32 g = t / 4U;
        const u32 i = t % 4U;
        init[t] = PackF16Pair(A[g][2U * i], A[g][2U * i + 1U]);
        init[32U + t] = PackF16Pair(A[g + 8U][2U * i], A[g + 8U][2U * i + 1U]);
        init[64U + t] = PackF16Pair(A[g][8U + 2U * i], A[g][8U + 2U * i + 1U]);
        init[96U + t] = PackF16Pair(A[g + 8U][8U + 2U * i], A[g + 8U][8U + 2U * i + 1U]);
        init[128U + t] = PackF16Pair(B[2U * i][g], B[2U * i + 1U][g]);
        init[160U + t] = PackF16Pair(B[8U + 2U * i][g], B[8U + 2U * i + 1U][g]);
        init[192U + t] = PackF16Pair(C[g][2U * i], C[g][2U * i + 1U]);
    }

    std::vector<u32> out(512, 0U);
    REQUIRE(rig->Run(prog, {}, 32U, 1U, init, out, 32U, 512U, 0U));

    for (u32 t = 0; t < 32; ++t) {
        CAPTURE(t);
        CHECK(out[256U + t] == (t ^ 1U));
        CHECK(out[288U + t] == 1U);
        CHECK(out[352U + t] == init[t]);
        CHECK(out[320U + t] == out[384U + t]);
        const u32 g = t / 4U;
        const u32 i = t % 4U;
        const u32 expected_mt = PackF16Pair(A[2U * i][g], A[2U * i + 1U][g]);
        CHECK(out[320U + t] == expected_mt);

        const auto hmma_cell = [&](u32 row, u32 col, u32 k_max, f32 c_init) -> u16 {
            f32 sum = c_init;
            for (u32 k = 0; k < k_max; ++k) {
                sum = std::fma(A[row][k], B[k][col], sum);
                if (k == 7U && k_max > 8U) {
                    sum = HalfToFloat(FloatToHalfRn(sum));
                }
            }
            return FloatToHalfRn(sum);
        };
        const u32 exp_d0 = u32{hmma_cell(g, 2U * i, 16U, C[g][2U * i])} |
                           (u32{hmma_cell(g, 2U * i + 1U, 16U, C[g][2U * i + 1U])} << 16);
        const u32 exp_d1 = u32{hmma_cell(g + 8U, 2U * i, 16U, 0.0f)} |
                           (u32{hmma_cell(g + 8U, 2U * i + 1U, 16U, 0.0f)} << 16);
        const u32 exp_k8 = u32{hmma_cell(g, 2U * i, 8U, 0.0f)} |
                           (u32{hmma_cell(g, 2U * i + 1U, 8U, 0.0f)} << 16);
        CHECK(out[416U + t] == exp_d0);
        CHECK(out[448U + t] == exp_d1);
        CHECK(out[480U + t] == exp_k8);
    }
}
