// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <optional>
#include <span>
#include <utility>

#include "common/common_types.h"
#include "shader_recompiler/shader_info.h"

namespace VideoCommon {

/// A texture handle program (Shader::Info::handle_programs) as a few steps that each read at most
/// one word, prepared once for each pipeline (EDEN_NX2_HANDLE_PLANS). Each step gives
/// (((word * mul + add) >> shift) & mask), then `join` with a second value.
struct HandlePlan {
    enum class Read : u8 { None, Cbuf, Storage };
    static constexpr u8 NoStep = 0xff;
    /// `join` of a step without a second value.
    static constexpr Shader::HandleOp NoJoin = Shader::HandleOp::Immediate;

    struct Step {
        Read read{};
        u8 from{NoStep};   ///< the step whose value is the offset (Read::None: the word)...
        u8 second{NoStep}; ///< the step whose value `join` takes...
        u8 shift{};
        Shader::HandleOp join{NoJoin};
        u32 index{};        ///< constant buffer or storage buffer binding
        u32 from_value{};   ///< ...or this, without such a step
        u32 second_value{}; ///< ...or this
        u32 mul{1};
        u32 add{};
        u32 mask{~u32{0}};
    };
    static constexpr size_t MaxSteps = 6;

    std::array<Step, MaxSteps> steps;
    u32 num_steps{}; ///< 0: the program has no plan
};

[[nodiscard]] constexpr u32 JoinHandleValues(Shader::HandleOp op, u32 a, u32 b) noexcept {
    using Op = Shader::HandleOp;
    switch (op) {
    case Op::Add:
        return a + b;
    case Op::Sub:
        return a - b;
    case Op::Mul:
        return a * b;
    case Op::And:
        return a & b;
    case Op::Or:
        return a | b;
    case Op::Xor:
        return a ^ b;
    case Op::Shl:
        return b >= 32 ? 0U : a << b;
    case Op::Shr:
        return b >= 32 ? 0U : a >> b;
    default:
        return a;
    }
}

/// The plan of `code`, for element 0. Without steps when the program has an operation or a shape
/// plans don't cover: those stay with Shader::EvaluateHandleProgram.
[[nodiscard]] inline HandlePlan MakeHandlePlan(std::span<const u32> code) {
    using Op = Shader::HandleOp;
    using Read = HandlePlan::Read;
    struct Value {
        u8 step{HandlePlan::NoStep};
        u32 constant{};
        [[nodiscard]] bool IsConstant() const noexcept {
            return step == HandlePlan::NoStep;
        }
    };
    HandlePlan plan;
    // Steps a slot names as well as the stack: their value must stay what it is.
    u32 shared{};
    std::array<Value, 16> stack;
    std::array<std::optional<Value>, 256> slots;
    size_t size{};
    size_t pc{};
    bool failed{};
    const auto pop = [&]() -> Value {
        if (size == 0) {
            failed = true;
            return {};
        }
        return stack[--size];
    };
    const auto push = [&](Value value) {
        if (size == stack.size()) {
            failed = true;
            return;
        }
        stack[size++] = value;
    };
    const auto operand = [&]() -> u32 {
        if (pc == code.size()) {
            failed = true;
            return 0;
        }
        return code[pc++];
    };
    const auto new_step = [&](Read read, u32 index, Value from) -> Value {
        if (plan.num_steps == HandlePlan::MaxSteps) {
            failed = true;
            return {};
        }
        auto& step = plan.steps[plan.num_steps] = {};
        step.read = read;
        step.index = index;
        step.from = from.step;
        step.from_value = from.constant;
        return {static_cast<u8>(plan.num_steps++), 0};
    };
    // Whether nothing but the stack's one use of the value depends on its step's result.
    const auto open = [&](Value value) {
        return !value.IsConstant() && ((shared >> value.step) & 1) == 0 &&
               plan.steps[value.step].join == HandlePlan::NoJoin;
    };
    const auto folds = [&](Op op, Value a, Value b) -> std::optional<Value> {
        if (a.IsConstant() && op != Op::Sub && op != Op::Shl && op != Op::Shr) {
            std::swap(a, b);
        }
        if (!open(a) || !b.IsConstant()) {
            return std::nullopt;
        }
        auto& step = plan.steps[a.step];
        const u32 c = b.constant;
        if (op == Op::And) {
            step.mask &= c;
            return a;
        }
        if (step.shift != 0 || step.mask != ~u32{0}) {
            return std::nullopt;
        }
        switch (op) {
        case Op::Add:
            step.add += c;
            return a;
        case Op::Sub:
            step.add -= c;
            return a;
        case Op::Mul:
            step.mul *= c;
            step.add *= c;
            return a;
        case Op::Shl:
            if (c >= 32) {
                return std::nullopt;
            }
            step.mul <<= c;
            step.add <<= c;
            return a;
        case Op::Shr:
            if (c >= 32) {
                return std::nullopt;
            }
            step.shift = static_cast<u8>(c);
            return a;
        default:
            return std::nullopt;
        }
    };
    while (pc < code.size() && !failed) {
        const Op op = static_cast<Op>(code[pc++]);
        switch (op) {
        case Op::Immediate:
            push({HandlePlan::NoStep, operand()});
            break;
        case Op::Index:
            push({HandlePlan::NoStep, 0});
            break;
        case Op::Cbuf: {
            const u32 index = operand();
            push(new_step(Read::Cbuf, index, {HandlePlan::NoStep, operand()}));
            break;
        }
        case Op::CbufDynamic: {
            const u32 index = operand();
            push(new_step(Read::Cbuf, index, pop()));
            break;
        }
        case Op::Storage: {
            const u32 binding = operand();
            push(new_step(Read::Storage, binding, pop()));
            break;
        }
        case Op::Tee: {
            const u32 slot = operand();
            const Value value = pop();
            push(value);
            if (slot < slots.size()) {
                slots[slot] = value;
                shared |= value.IsConstant() ? 0U : 1U << value.step;
            }
            break;
        }
        case Op::Load: {
            const u32 slot = operand();
            push(slot < slots.size() && slots[slot] ? *slots[slot] : Value{});
            break;
        }
        case Op::Add:
        case Op::Sub:
        case Op::Mul:
        case Op::And:
        case Op::Or:
        case Op::Xor:
        case Op::Shl:
        case Op::Shr: {
            const Value b = pop();
            const Value a = pop();
            if (failed) {
                break;
            }
            if (a.IsConstant() && b.IsConstant()) {
                push({HandlePlan::NoStep, JoinHandleValues(op, a.constant, b.constant)});
                break;
            }
            if (const auto folded = folds(op, a, b)) {
                push(*folded);
                break;
            }
            // The first value's own step joins the second one, if that comes before it.
            const bool in_place = open(a) && (b.IsConstant() || b.step < a.step);
            const Value joined = in_place ? a : new_step(Read::None, 0, a);
            if (!failed) {
                auto& step = plan.steps[joined.step];
                step.join = op;
                step.second = b.step;
                step.second_value = b.constant;
            }
            push(joined);
            break;
        }
        default:
            failed = true;
            break;
        }
    }
    // The last step gives the handle.
    if (failed || size != 1 || stack[0].IsConstant() || stack[0].step + 1U != plan.num_steps) {
        plan.num_steps = 0;
    }
    return plan;
}

/// What Shader::EvaluateHandleProgram gives for the plan's program and element 0, with the same
/// read_cbuf(index, offset) and read_storage(binding, offset).
template <typename ReadCbuf, typename ReadStorage>
[[nodiscard]] u32 RunHandlePlan(const HandlePlan& plan, ReadCbuf&& read_cbuf,
                                ReadStorage&& read_storage) {
    std::array<u32, HandlePlan::MaxSteps> values;
    u32 value{};
    for (u32 index = 0; index < plan.num_steps; ++index) {
        const HandlePlan::Step& step = plan.steps[index];
        const u32 from = step.from != HandlePlan::NoStep ? values[step.from] : step.from_value;
        const u32 word = step.read == HandlePlan::Read::Storage ? read_storage(step.index, from)
                         : step.read == HandlePlan::Read::Cbuf  ? read_cbuf(step.index, from)
                                                                : from;
        value = ((word * step.mul + step.add) >> step.shift) & step.mask;
        if (step.join != HandlePlan::NoJoin) {
            const u32 second =
                step.second != HandlePlan::NoStep ? values[step.second] : step.second_value;
            value = JoinHandleValues(step.join, value, second);
        }
        values[index] = value;
    }
    return value;
}

} // namespace VideoCommon
