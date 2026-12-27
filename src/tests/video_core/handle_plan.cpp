// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <random>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/handle_plan.h"

namespace {
using Op = Shader::HandleOp;

const auto read_cbuf = [](u32 index, u32 offset) { return (offset ^ index) * 0x9E3779B9U + 7; };
const auto read_storage = [](u32 binding, u32 offset) {
    return (offset + binding * 31) * 0x85EBCA6BU ^ 0x1234;
};

u32 Interpret(const std::vector<u32>& code) {
    return Shader::EvaluateHandleProgram(code, read_cbuf, read_storage).value_or(0U);
}
u32 Run(const VideoCommon::HandlePlan& plan) {
    return VideoCommon::RunHandlePlan(plan, read_cbuf, read_storage);
}
void Add(std::vector<u32>& code, Op op, std::initializer_list<u32> operands = {}) {
    code.push_back(static_cast<u32>(op));
    code.insert(code.end(), operands);
}
} // Anonymous namespace

TEST_CASE("Handle plans give what the handle programs give", "[video_core][handle_plan]") {
    std::mt19937 random{7};
    const auto below = [&random](u32 count) { return static_cast<u32>(random() % count); };
    const auto constant = [&] {
        const std::array<u32, 8> values{0, 1, 5, 31, 32, 0xfffff, 0xfff00000, static_cast<u32>(random())};
        return values[below(8)];
    };
    constexpr std::array binary{Op::Add, Op::Sub, Op::Mul, Op::And, Op::Or,
                                Op::Xor, Op::Shl, Op::Shr, Op::Eq,  Op::Sar};
    u32 planned = 0;
    for (u32 round = 0; round < 200000; ++round) {
        std::vector<u32> code;
        u32 depth = 0;
        const u32 length = 1 + below(12);
        for (u32 count = 0; count < length || depth > 1; ++count) {
            const u32 kind = count >= length ? 9U : below(12);
            if (depth == 0 || kind < 3) {
                if (below(2) == 0) {
                    Add(code, Op::Immediate, {constant()});
                } else {
                    Add(code, Op::Cbuf, {below(4), below(64) * 4});
                }
                ++depth;
            } else if (kind == 3) {
                Add(code, Op::Storage, {below(40)});
            } else if (kind == 4) {
                Add(code, Op::CbufDynamic, {below(4)});
            } else if (kind == 5) {
                Add(code, Op::Tee, {below(3)});
            } else if (kind == 6) {
                Add(code, Op::Load, {below(3)});
                ++depth;
            } else if (kind == 7 && below(4) == 0) {
                Add(code, below(2) != 0 ? Op::Index : Op::Not);
                depth += code.back() == static_cast<u32>(Op::Index) ? 1 : 0;
            } else if (depth > 1) {
                Add(code, binary[below(below(8) == 0 ? 10 : 8)]);
                --depth;
            }
        }
        const auto plan = VideoCommon::MakeHandlePlan(code);
        if (plan.num_steps != 0) {
            ++planned;
            REQUIRE(Run(plan) == Interpret(code));
        }
    }
    CHECK(planned > 50000);
}

TEST_CASE("Handle plans leave malformed programs alone", "[video_core][handle_plan]") {
    std::mt19937 random{11};
    for (u32 round = 0; round < 200000; ++round) {
        std::vector<u32> code(1 + random() % 12);
        for (u32& word : code) {
            word = static_cast<u32>(random() % 36);
        }
        const auto plan = VideoCommon::MakeHandlePlan(code);
        if (plan.num_steps != 0) {
            REQUIRE(Run(plan) == Interpret(code));
        }
    }
    CHECK(VideoCommon::MakeHandlePlan({}).num_steps == 0);
}

TEST_CASE("A handle read through a storage buffer takes two steps", "[video_core][handle_plan]") {
    std::vector<u32> code;
    Add(code, Op::Cbuf, {2, 0x40});
    Add(code, Op::Immediate, {6});
    Add(code, Op::Shl);
    Add(code, Op::Immediate, {0x18});
    Add(code, Op::Add);
    Add(code, Op::Storage, {3});
    Add(code, Op::Immediate, {0xfffff});
    Add(code, Op::And);
    const auto plan = VideoCommon::MakeHandlePlan(code);
    CHECK(plan.num_steps == 2);
    CHECK(Run(plan) == Interpret(code));
}
