// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <list>
#include <memory>
#include <optional>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

// Eden's Xbyak configuration (its hash maps): every translation unit must see the same one.
#include "common/x64/xbyak.h"

#include "video_core/macro_turing.h"

namespace Tegra {

// One x86-64 function per macro for the split GPU thread's front (EDEN_NX2_MACRO_DIRECT). Where
// TuringMacroJit compiles each instruction by itself, with the machine's state in memory, this
// follows each path from the macro's start and settles what the code fixes while compiling: FIFO
// positions, constants, methods and their increments, END delay slots and counted loops. Most
// macros copy a few parameters to fixed registers that hold those values already, which leaves
// three compares a write.
//
// A macro it can't follow has no entry and stays with TuringMacroJit, which defines what a call
// does: a loop count or loop-closing branch the parameters decide, an MME DMA (it can change the
// FIFO), code that would fail, or too many paths. So does a call with fewer parameters than some
// path reads.
class TuringMacroDirect {
public:
    using Word = std::uint32_t;

    struct Context;
    /// Writes a register that doesn't hold `value` already, or that has effects of its own.
    /// Returns false for a method no macro may write.
    using EmitFn = bool (*)(Context*, Word method, Word value);
    using ReadFn = Word (*)(Context*, Word address);

    struct Context {
        void* user{};
        const Word* params{}; ///< An emit of a computed method may move them (MME DMA)
        Word* regs{}; ///< Layout's offsets are from here
        Word* dram{};
        ReadFn read{};
        /// Set by an emit after which registers may no longer be compared (shadow RAM mode).
        Word careful{};
    };

    /// What the compiled code knows of the caller.
    struct Layout {
        std::int32_t shadow{};    ///< Byte offsets from the registers to their shadow RAM,
        std::int32_t skip_mask{}; ///< a byte each: a write of the value held changes nothing,
        std::int32_t read_mask{}; ///< and a byte each: the register array holds the value
        Word num_regs{};
        Word control_method{}; ///< Sets the shadow RAM's mode
        /// By method: whether skip_mask can ever be set.
        std::function<bool(Word method)> skippable;
        /// The function that writes a register the code names, or ~0 for one it computes.
        std::function<EmitFn(Word method)> emitter;
    };

    struct Program {
        Word (*entry)(Context*){}; ///< Null: not compiled. Returns whether the call failed.
        Word parameters{};         ///< Fewer than these: not for `entry`
        bool reads_dram{};
        bool known{};              ///< Compiled, or found not to be
    };
    /// About a macro as it was compiled.
    struct Report {
        std::string_view reason; ///< Why it is not compiled
        std::size_t nodes{};     ///< Instructions compiled, over every path
        std::size_t bytes{};
    };

    explicit TuringMacroDirect(const Layout& layout_) : layout{layout_} {}

    /// The macro at `start` of `code` (3 words an instruction), compiled on its first call:
    /// `made` is then called with it and the Report.
    template <typename Made>
    const Program& Get(std::span<const Word> code, std::uint64_t code_generation, Word start,
                       Made made) {
        if (generation == code_generation && start < programs.size() && programs[start].known)
            [[likely]] {
            return programs[start];
        }
        if (generation != code_generation) {
            generation = code_generation;
            // Uploading any macro drops them all.
            if (std::ranges::any_of(programs, &Program::known)) {
                ++discards;
            }
            programs.assign(code.size() / 3, {});
            arena.reset();
        }
        if (start >= programs.size() || GaveUp()) {
            return outside;
        }
        const Report report = Compile(code, start);
        made(std::as_const(programs[start]), report);
        return programs[start];
    }

    /// Whether macros were uploaded between calls so often that nothing more is compiled.
    bool GaveUp() const {
        return discards >= MaxDiscards;
    }

    static constexpr Word MaxDiscards = 256;

private:
    static constexpr std::size_t MaxNodes = 512;
    static constexpr std::size_t MaxMacroBytes = 128 << 10;
    static constexpr std::size_t ArenaBytes = 2 << 20;

    using Decoded = TuringMacroInterpreter::Decoded;

    struct Unsupported {
        std::string_view reason;
    };

    /// Where a value is while the code runs.
    struct Value {
        enum Kind : std::uint8_t { Const, Param, Home, Temp } kind{Const};
        Word word{}; ///< The value, the FIFO position, the MME register or the temporary
        bool operator==(const Value&) const = default;
        bool Is(Word constant) const {
            return kind == Const && word == constant;
        }
    };

    /// The machine before an instruction, as far as the code fixes it.
    struct State {
        std::array<Value, 24> regs{}; ///< Const, Param, or the register's own Home
        Value carry{};                ///< Const or its Temp
        bool method_known{true};      ///< Else both are in their Temps
        Word method{}, increment{};
        Word consumed{};
        Word loop_count{}, loop_start{}, loop_end{};
        bool last{};    ///< The instruction before had END
        bool careful{}; ///< Context::careful may be set
        bool operator==(const State&) const = default;
    };

    class Compiler : public Xbyak::CodeGenerator {
    public:
        Compiler(std::span<const Word> code_, const Layout& layout_, bool uses_carry_)
            : Xbyak::CodeGenerator(MaxMacroBytes), code{code_}, layout{layout_},
              uses_carry{uses_carry_} {}

        void Run(Word start) {
            push(rbx); push(rbp); push(r12); push(r13); push(r14); push(r15);
            sub(rsp, FrameBytes);
            mov(ctx, arg0);
            mov(regs, qword[ctx + offsetof(Context, regs)]);
            mov(params, qword[ctx + offsetof(Context, params)]);
            pending.push_back(Reach(start, State{}));
            while (!pending.empty()) {
                const std::size_t index = pending.back();
                pending.pop_back();
                Follow(index);
            }
            L(fail);
            mov(eax, 1);
            jmp(leave, T_NEAR);
            for (Cold& cold : colds) {
                L(cold.enter);
                Call(cold.method, cold.value, cold.function);
                jmp(cold.done, T_NEAR);
            }
            L(success);
            xor_(eax, eax);
            L(leave);
            add(rsp, FrameBytes);
            pop(r15); pop(r14); pop(r13); pop(r12); pop(rbp); pop(rbx);
            ret();
            CheckAcyclic();
        }

        Word max_consumed{};
        bool reads_dram{};
        bool needs_carry{};
        std::size_t NodeCount() const {
            return nodes.size();
        }

    private:
        struct Node {
            Word pc;
            State state;
            Xbyak::Label label;
            bool done{};
            std::vector<std::size_t> next;
        };
        struct Cold {
            Xbyak::Label enter, done;
            Word method;
            Value value;
            EmitFn function;
        };
        /// A branch that the parameters decide, taken after the instruction's outputs.
        struct Branch {
            Word op;
            bool wanted;
            Value x, y;
        };

#ifdef _WIN32
        const Xbyak::Reg64 arg0 = rcx, arg1 = rdx, arg2 = r8;
#else
        const Xbyak::Reg64 arg0 = rdi, arg1 = rsi, arg2 = rdx;
#endif
        const Xbyak::Reg64 ctx = rbx, regs = rbp, params = r12;

        // Temporaries: the lanes' results, copies of their operands, then the state's own.
        enum : Word { Alu = 0, X = 2, Y = 4, Carry = 6, Method, Increment, TempCount };
        static constexpr Word ShadowSpace = 32; // For the callees, on Windows
        static constexpr Word TempBase = ShadowSpace;
        static constexpr Word HomeBase = TempBase + TempCount * 4;
        /// Aligns the stack after the return address and six pushes.
        static constexpr Word FrameBytes = ((HomeBase + 24 * 4 + 15) & ~15U) + 8;

        /// The first MME registers live in the callee-saved registers left over.
        static constexpr Word NumHostHomes = 3;
        Xbyak::Reg32 HostHome(Word reg) const {
            return reg == 0 ? r13d : reg == 1 ? r14d : r15d;
        }

        Xbyak::Address Memory(const Value& value) const {
            switch (value.kind) {
            case Value::Param: return dword[params + value.word * 4];
            case Value::Home: return dword[rsp + HomeBase + value.word * 4];
            default: return dword[rsp + TempBase + value.word * 4];
            }
        }
        static bool InHost(const Value& value) {
            return value.kind == Value::Home && value.word < NumHostHomes;
        }
        void Load(const Xbyak::Reg32& to, const Value& value) {
            if (value.kind == Value::Const) {
                if (value.word == 0) {
                    xor_(to, to);
                } else {
                    mov(to, value.word);
                }
            } else if (InHost(value)) {
                mov(to, HostHome(value.word));
            } else {
                mov(to, Memory(value));
            }
        }
        void Store(const Value& to, const Xbyak::Reg32& from) {
            if (InHost(to)) {
                mov(HostHome(to.word), from);
            } else {
                mov(Memory(to), from);
            }
        }
        /// `op` with a value as its second operand.
        template <typename Op>
        void With(const Value& value, Op op) {
            if (value.kind == Value::Const) {
                op(value.word);
            } else if (InHost(value)) {
                op(HostHome(value.word));
            } else {
                op(Memory(value));
            }
        }

        /// The node of `pc` in this state.
        std::size_t Reach(Word pc, const State& state) {
            for (std::size_t i = 0; i < nodes.size(); ++i) {
                if (nodes[i]->pc == pc && nodes[i]->state == state) {
                    return i;
                }
            }
            if (nodes.size() >= MaxNodes) {
                throw Unsupported{"it has too many paths"};
            }
            auto& node = nodes.emplace_back(std::make_unique<Node>());
            node->pc = pc;
            node->state = state;
            return nodes.size() - 1;
        }

        /// Compiles a node and what follows it, as far as nothing was compiled yet.
        void Follow(std::size_t index) {
            while (true) {
                Node& node = *nodes[index];
                if (node.done) {
                    return;
                }
                node.done = true;
                L(node.label);
                const std::optional<std::size_t> next = Instruction(node);
                if (!next) {
                    return;
                }
                if (nodes[*next]->done) {
                    jmp(nodes[*next]->label, T_NEAR);
                    return;
                }
                index = *next;
            }
        }

        /// A path that runs in circles has no instruction limit here.
        void CheckAcyclic() const {
            std::vector<std::size_t> incoming(nodes.size());
            for (const auto& node : nodes) {
                for (const std::size_t next : node->next) ++incoming[next];
            }
            std::vector<std::size_t> free;
            for (std::size_t i = 0; i < nodes.size(); ++i) {
                if (incoming[i] == 0) free.push_back(i);
            }
            std::size_t removed = 0;
            while (!free.empty()) {
                const std::size_t i = free.back();
                free.pop_back();
                ++removed;
                for (const std::size_t next : nodes[i]->next) {
                    if (--incoming[next] == 0) free.push_back(next);
                }
            }
            if (removed != nodes.size()) {
                throw Unsupported{"a loop depends on its parameters"};
            }
        }

        /// Returns the node that comes right behind, if one does.
        std::optional<std::size_t> Instruction(Node& node) {
            const Word pc = node.pc;
            if (std::size_t{pc} * 3 + 2 >= code.size()) {
                throw Unsupported{"it runs past the uploaded code"};
            }
            const Decoded d = TuringMacroInterpreter::Decode(
                {code[pc * 3 + 2], code[pc * 3 + 1], code[pc * 3]});
            State state = node.state;
            std::array<Value, 2> loads{};
            for (Word i = 0; i < 2; ++i) {
                if (d.load[i]) loads[i] = {Value::Param, state.consumed++};
            }
            max_consumed = std::max(max_consumed, state.consumed);
            if (!d.pred_mode) {
                return Body(node, d, 15, state, loads);
            }
            const Value predicate = Operand(state, d, d.pred_reg, 0, loads);
            if (predicate.kind == Value::Const) {
                return Body(node, d, predicate.word ? d.mask_true : d.mask_false, state, loads);
            }
            Xbyak::Label when_false;
            if (InHost(predicate)) {
                test(HostHome(predicate.word), HostHome(predicate.word));
            } else {
                cmp(Memory(predicate), 0);
            }
            jz(when_false, T_NEAR);
            if (const auto next = Body(node, d, d.mask_true, state, loads)) {
                jmp(nodes[*next]->label, T_NEAR);
                pending.push_back(*next);
            }
            L(when_false);
            return Body(node, d, d.mask_false, state, loads);
        }

        Value Operand(const State& state, const Decoded& d, Word reg, Word lane,
                      const std::array<Value, 2>& loads) const {
            if (reg < 24) return state.regs[reg];
            switch (reg) {
            case 24: return {};
            case 25: return {Value::Const, Word(std::int32_t(std::int16_t(d.imm[lane])))};
            case 26: return {Value::Const, Word(std::int32_t(std::int16_t(d.imm[1 - lane])))};
            case 27: return {Value::Const, (d.imm[0] << 16) | d.imm[1]};
            case 28: return loads[0];
            case 29: return loads[1];
            default: throw Unsupported{"it has an invalid source register"};
            }
        }

        std::optional<std::size_t> Body(Node& node, const Decoded& d, Word mask, State state,
                                        const std::array<Value, 2>& loads) {
            const Word pc = node.pc;
            const auto active = [&](Word lane) { return (mask & (1U << lane)) != 0; };
            const auto writes = [&](Word lane, const Value& value) {
                return active(lane) && value.kind == Value::Home && value.word == d.dst[lane];
            };
            // Both lanes read their operands before either writes its result.
            std::array<Value, 2> xs{}, ys{};
            for (Word lane = 0; lane < 2; ++lane) {
                if (!active(lane)) continue;
                xs[lane] = Operand(state, d, d.src_a[lane], lane, loads);
                ys[lane] = Operand(state, d, d.src_b[lane], lane, loads);
                const bool branches = d.op[lane] >= 25 && d.op[lane] <= 29;
                for (auto [value, temp] : {std::pair{&xs[lane], X}, std::pair{&ys[lane], Y}}) {
                    if ((lane == 1 && writes(0, *value)) ||
                        (branches && (writes(0, *value) || writes(1, *value)))) {
                        Load(eax, *value);
                        *value = {Value::Temp, temp + lane};
                        Store(*value, eax);
                    }
                }
            }
            std::array<Value, 2> alu{};
            Word next_pc = pc + 1;
            bool cancel_end = false, stopped = false;
            std::optional<Branch> branch;
            Word branch_lane = 0;
            for (Word lane = 0; lane < 2; ++lane) {
                if (!active(lane)) continue;
                bool selected = false;
                for (Word out = 0; out < 2; ++out) {
                    selected |= (mask & (4U << out)) != 0 &&
                                (d.out_method[out] == lane + 1 || d.out_emit[out] == lane + 1);
                }
                const Word dst = d.dst[lane];
                if (dst > 24) throw Unsupported{"it has an invalid destination register"};
                const Value x = xs[lane], y = ys[lane];
                const Word imm = d.imm[lane];
                switch (d.op[lane]) {
                case 23:
                    if (state.loop_count != 0 || imm < 2) throw Unsupported{"it has a bad loop"};
                    if (x.kind != Value::Const) {
                        throw Unsupported{"a loop depends on its parameters"};
                    }
                    if (x.word == 0) {
                        next_pc = pc + imm;
                    } else {
                        state.loop_count = x.word - 1;
                        // Spent, a loop leaves nothing for a path to differ in.
                        state.loop_start = state.loop_count != 0 ? pc : 0;
                        state.loop_end = state.loop_count != 0 ? pc + imm - 1 : 0;
                    }
                    break;
                case 24: next_pc = pc + (imm & 0x7fff); break;
                case 25: case 26: case 27: case 28: case 29:
                    if (x.kind == Value::Const && y.kind == Value::Const) {
                        if (Compares(d.op[lane], x.word, y.word) == ((imm & 0x8000) != 0)) {
                            Take(pc, imm, next_pc, cancel_end, stopped);
                        }
                    } else if (branch) {
                        throw Unsupported{"both lanes branch on its parameters"};
                    } else {
                        branch = Branch{d.op[lane], (imm & 0x8000) != 0, x, y};
                        branch_lane = lane;
                    }
                    break;
                default: break;
                }
                // Lane 0's result is needed past lane 1's when that overwrites it.
                const bool overwritten = lane == 0 && active(1) && d.dst[1] == dst;
                Value value = Lane(state, d.op[lane], imm, x, y, dst < 24 || selected);
                // Passed through: the operand serves where it stays as it is until the outputs.
                if ((value.kind == Value::Home || value.kind == Value::Temp) && value != InEax &&
                    (dst < 24 || writes(0, value) || writes(1, value))) {
                    Load(eax, value);
                    value = InEax;
                }
                if (value == InEax) {
                    if (selected && (dst == 24 || overwritten)) {
                        Store({Value::Temp, Alu + lane}, eax);
                        alu[lane] = {Value::Temp, Alu + lane};
                    } else {
                        alu[lane] = {Value::Home, dst};
                    }
                    if (dst < 24) {
                        state.regs[dst] = {Value::Home, dst};
                        Store(state.regs[dst], eax);
                    }
                } else {
                    alu[lane] = value;
                    if (dst < 24) state.regs[dst] = value; // Const or Param
                }
            }
            for (Word lane = 0; lane < 2; ++lane) {
                if (!(mask & (4U << lane))) continue;
                if (d.out_method[lane]) {
                    SetMethod(state, Output(d, d.out_method[lane], alu, loads));
                }
                if (d.out_emit[lane]) {
                    Emit(state, Output(d, d.out_emit[lane], alu, loads));
                }
            }
            if (branch) {
                // Taken, unless lane 1 overrides lane 0's branch.
                Word taken_pc = next_pc;
                bool taken_cancel = cancel_end, taken_stop = stopped;
                Take(pc, d.imm[branch_lane], taken_pc, taken_cancel, taken_stop);
                if (branch_lane == 0 && active(1) && (d.op[1] >= 23 && d.op[1] <= 29)) {
                    throw Unsupported{"both lanes set where it goes on"};
                }
                Xbyak::Label not_taken;
                JumpUnless(*branch, not_taken);
                if (const auto next = Edge(node, d, state, taken_pc, taken_cancel, taken_stop)) {
                    jmp(nodes[*next]->label, T_NEAR);
                    pending.push_back(*next);
                }
                L(not_taken);
            }
            return Edge(node, d, state, next_pc, cancel_end, stopped);
        }

        static void Take(Word pc, Word imm, Word& next_pc, bool& cancel_end, bool& stopped) {
            const auto offset = std::int32_t(imm << 19) >> 19;
            if (offset == -4096) {
                stopped = true;
            } else {
                next_pc = Word(std::int32_t(pc) + offset);
                cancel_end = (imm & 0x4000) != 0;
            }
        }

        /// Where the call goes on after an instruction; nowhere if it ends.
        std::optional<std::size_t> Edge(Node& node, const Decoded& d, State state, Word next_pc,
                                        bool cancel_end, bool stopped) {
            if (state.last || stopped) {
                jmp(success, T_NEAR);
                return std::nullopt;
            }
            state.last = d.end && !cancel_end;
            if (state.loop_count != 0 && state.loop_end == node.pc) {
                next_pc = state.loop_start + 1;
                if (--state.loop_count == 0) state.loop_start = state.loop_end = 0;
            }
            const std::size_t next = Reach(next_pc, state);
            node.next.push_back(next);
            return next;
        }

        static bool Compares(Word op, Word x, Word y) {
            switch (op) {
            case 17: case 25: return std::int32_t(x) < std::int32_t(y);
            case 18: case 26: return x < y;
            case 19: case 27: return std::int32_t(x) <= std::int32_t(y);
            case 20: case 28: return x <= y;
            default: return x == y;
            }
        }

        void Compare(const Value& x, const Value& y) {
            Load(eax, x);
            if (y.Is(0)) {
                test(eax, eax);
            } else {
                With(y, [&](const auto& operand) { cmp(eax, operand); });
            }
        }

        void JumpUnless(const Branch& branch, Xbyak::Label& label) {
            Compare(branch.x, branch.y);
            const bool on = !branch.wanted; // Jump when the comparison gives this
            switch (branch.op) {
            case 25: on ? jl(label, T_NEAR) : jge(label, T_NEAR); break;
            case 26: on ? jb(label, T_NEAR) : jae(label, T_NEAR); break;
            case 27: on ? jle(label, T_NEAR) : jg(label, T_NEAR); break;
            case 28: on ? jbe(label, T_NEAR) : ja(label, T_NEAR); break;
            default: on ? je(label, T_NEAR) : jne(label, T_NEAR); break;
            }
        }

        Value Output(const Decoded& d, Word selector, const std::array<Value, 2>& alu,
                     const std::array<Value, 2>& loads) const {
            switch (selector) {
            case 1: return alu[0];
            case 2: return alu[1];
            case 3: return loads[0];
            case 4: return loads[1];
            case 5: return {Value::Const, d.imm[0]};
            case 6: return {Value::Const, d.imm[1]};
            case 8: return {Value::Const, d.imm[0] >> 12};
            case 9: return {Value::Const, d.imm[1] >> 12};
            case 10: return {Value::Const, (d.imm[0] << 16) | d.imm[1]};
            default: throw Unsupported{"it has an invalid output"};
            }
        }

        void SetMethod(State& state, const Value& value) {
            if (value.kind == Value::Const) {
                state.method_known = true;
                state.method = value.word & 0xfff;
                state.increment = (value.word >> 12) & 15;
                return;
            }
            state.method_known = false;
            state.method = state.increment = 0;
            Load(eax, value);
            mov(ecx, eax);
            and_(ecx, 0xfff);
            Store({Value::Temp, Method}, ecx);
            shr(eax, 12);
            and_(eax, 15);
            Store({Value::Temp, Increment}, eax);
        }

        /// The registers' value, or their shadow RAM's, against `value` (in edx if not constant).
        void CompareRegister(const Xbyak::Address& held, const Value& value) {
            if (value.kind == Value::Const) {
                cmp(held, value.word);
            } else {
                cmp(held, edx);
            }
        }

        void Emit(State& state, const Value& value) {
            if (value.kind != Value::Const) {
                Load(edx, value);
            }
            if (!state.method_known) {
                EmitComputed(value);
                state.careful = true;
                return;
            }
            const Word method = state.method;
            state.method += state.increment;
            if (method >= 0x157 && method <= 0x15c) {
                throw Unsupported{"it starts an MME DMA"};
            }
            if (method == layout.control_method) {
                throw Unsupported{"it sets the shadow RAM's mode"};
            }
            if (method >= layout.num_regs) {
                throw Unsupported{"it writes a method outside the registers"};
            }
            const EmitFn function = layout.emitter(method);
            if (!layout.skippable(method)) {
                Call(method, value, function);
                return;
            }
            Cold& cold = NewCold(method, value, function);
            if (state.careful) {
                cmp(dword[ctx + offsetof(Context, careful)], 0);
                jne(cold.enter, T_NEAR);
            }
            cmp(byte[regs + layout.skip_mask + method], 0);
            je(cold.enter, T_NEAR);
            CompareRegister(dword[regs + method * 4], value);
            jne(cold.enter, T_NEAR);
            CompareRegister(dword[regs + layout.shadow + method * 4], value);
            jne(cold.enter, T_NEAR);
            L(cold.done);
        }

        Cold& NewCold(Word method, const Value& value, EmitFn function) {
            Cold& cold = colds.emplace_back();
            cold.method = method;
            cold.value = value;
            cold.function = function;
            return cold;
        }

        /// The value is in edx unless it is constant.
        void Call(Word method, const Value& value, EmitFn function) {
            if (value.kind == Value::Const) {
                mov(edx, value.word);
            }
            if (arg2.getIdx() != rdx.getIdx()) {
                mov(arg2.cvt32(), edx);
            }
            mov(arg1.cvt32(), method);
            CallEmit(function);
        }

        void CallEmit(EmitFn function) {
            mov(arg0, ctx);
            mov(rax, reinterpret_cast<std::uintptr_t>(function));
            call(rax);
            test(al, al);
            jz(fail, T_NEAR);
        }

        void EmitComputed(const Value& value) {
            Xbyak::Label changes, done;
            if (value.kind == Value::Const) {
                mov(edx, value.word);
            }
            Load(ecx, {Value::Temp, Method});
            cmp(dword[ctx + offsetof(Context, careful)], 0);
            jne(changes);
            cmp(ecx, layout.num_regs);
            jae(changes);
            cmp(byte[regs + rcx + layout.skip_mask], 0);
            je(changes);
            cmp(dword[regs + rcx * 4], edx);
            jne(changes);
            cmp(dword[regs + rcx * 4 + layout.shadow], edx);
            je(done);
            L(changes);
            // The method first: on Windows the arguments are rdx and r8.
            if (arg2.getIdx() != rdx.getIdx()) {
                mov(arg2.cvt32(), edx);
            }
            mov(arg1.cvt32(), ecx);
            CallEmit(layout.emitter(~Word{0}));
            // An MME DMA into the FIFO may have moved the parameters. The ones read here stay
            // where they are in it: it only grows.
            mov(params, qword[ctx + offsetof(Context, params)]);
            L(done);
            Load(eax, {Value::Temp, Increment});
            add(Memory({Value::Temp, Method}), eax);
        }

        /// Stands for a result left in eax.
        static constexpr Value InEax{Value::Temp, ~Word{0}};

        /// A lane's result: in eax, or the operand it passes through. `wanted`: something reads it.
        Value Lane(State& state, Word op, Word imm, const Value& x, const Value& y, bool wanted) {
            const bool known = x.kind == Value::Const && y.kind == Value::Const;
            const Word a = x.word, b = y.word;
            const auto constant = [](Word word) { return Value{Value::Const, word}; };
            const auto carry_flag = [&] {
                if (uses_carry) {
                    setc(cl);
                    movzx(ecx, cl);
                    state.carry = {Value::Temp, Carry};
                    Store(state.carry, ecx);
                }
            };
            switch (op) {
            case 0: case 2: {
                if (y.Is(0)) {
                    state.carry = {};
                    return x;
                }
                if (op == 0 && x.Is(0)) {
                    state.carry = {};
                    return y;
                }
                if (known) {
                    const Word result = op == 0 ? a + b : a - b;
                    state.carry = constant(op == 0 ? result < a : result > a);
                    return constant(result);
                }
                if (!wanted && !uses_carry) return {};
                Load(eax, x);
                With(y, [&](const auto& operand) {
                    op == 0 ? add(eax, operand) : sub(eax, operand);
                });
                carry_flag();
                return InEax;
            }
            case 1: case 3:
                needs_carry = true;
                if (known && state.carry.kind == Value::Const) {
                    return constant(op == 1 ? a + b + state.carry.word : a - b - state.carry.word);
                }
                Load(eax, x);
                With(y, [&](const auto& operand) {
                    op == 1 ? add(eax, operand) : sub(eax, operand);
                });
                With(state.carry, [&](const auto& operand) {
                    op == 1 ? add(eax, operand) : sub(eax, operand);
                });
                return InEax;
            case 4: case 6: {
                if (known) {
                    const std::uint64_t product =
                        op == 4 ? std::uint64_t(std::int64_t(std::int32_t(a)) *
                                                std::int64_t(std::int32_t(b)))
                                : std::uint64_t{a} * b;
                    state.carry = constant(Word(product >> 32));
                    return constant(Word(product));
                }
                Load(eax, x);
                Load(ecx, y);
                if (op == 4) {
                    movsxd(rax, eax);
                    movsxd(rcx, ecx);
                }
                imul(rax, rcx);
                if (uses_carry) {
                    mov(rcx, rax);
                    shr(rcx, 32);
                    state.carry = {Value::Temp, Carry};
                    Store(state.carry, ecx);
                }
                return InEax;
            }
            case 5:
                needs_carry = true;
                if (state.carry.kind == Value::Const) return state.carry;
                Load(eax, state.carry);
                return InEax;
            case 7:
                if (!x.Is(0x1000)) throw Unsupported{"it has an extended operation"};
                return {};
            case 8: {
                if (x.kind == Value::Const) return constant(Word(std::countl_zero(a)));
                Xbyak::Label done;
                Load(ecx, x);
                mov(eax, 32);
                test(ecx, ecx);
                jz(done);
                bsr(eax, ecx);
                xor_(eax, 31);
                L(done);
                return InEax;
            }
            case 9: case 10: case 11:
                if (known) {
                    return constant(op == 9    ? a << (b & 31)
                                    : op == 10 ? a >> (b & 31)
                                               : Word(std::int32_t(a) >> (b & 31)));
                }
                if (y.kind == Value::Const) {
                    if ((b & 31) == 0) return x;
                    Load(eax, x);
                    op == 9 ? shl(eax, b & 31) : op == 10 ? shr(eax, b & 31) : sar(eax, b & 31);
                    return InEax;
                }
                Load(eax, x);
                Load(ecx, y);
                op == 9 ? shl(eax, cl) : op == 10 ? shr(eax, cl) : sar(eax, cl);
                return InEax;
            case 12: case 13: case 14: case 15: {
                if (known) {
                    return constant(op == 12   ? a & b
                                    : op == 13 ? ~(a & b)
                                    : op == 14 ? a | b
                                               : a ^ b);
                }
                if (op >= 14 && y.Is(0)) return x;
                if (op >= 14 && x.Is(0)) return y;
                Load(eax, x);
                With(y, [&](const auto& operand) {
                    op <= 13 ? and_(eax, operand) : op == 14 ? or_(eax, operand) : xor_(eax, operand);
                });
                if (op == 13) not_(eax);
                return InEax;
            }
            case 16: {
                const Word dest = (imm >> 10) & 63, bit_count = (imm >> 5) & 31;
                const Word source = imm & 31;
                if (dest >= 32) throw Unsupported{"it has an invalid merge"};
                const Word bits_mask = (1U << bit_count) - 1;
                const Word keep = ~(bits_mask << dest);
                if (known) return constant((a & keep) | (((b >> source) & bits_mask) << dest));
                if (bits_mask == 0) return x;
                if (y.kind == Value::Const) {
                    Load(eax, x);
                    and_(eax, keep);
                    if (const Word bits = ((b >> source) & bits_mask) << dest) or_(eax, bits);
                    return InEax;
                }
                Load(eax, y);
                if (source != 0) shr(eax, source);
                if (source + bit_count < 32) and_(eax, bits_mask);
                if (dest != 0) shl(eax, dest);
                if (x.kind == Value::Const) {
                    if ((a & keep) != 0) or_(eax, a & keep);
                } else {
                    Load(ecx, x);
                    and_(ecx, keep);
                    or_(eax, ecx);
                }
                return InEax;
            }
            case 17: case 18: case 19: case 20: case 21:
                if (known) return constant(Compares(op, a, b) ? ~Word{0} : 0);
                Compare(x, y);
                switch (op) {
                case 17: setl(al); break;
                case 18: setb(al); break;
                case 19: setle(al); break;
                case 20: setbe(al); break;
                default: sete(al); break;
                }
                movzx(eax, al);
                neg(eax);
                return InEax;
            case 22: {
                // Read even when nothing wants it: a register of the back's is waited for.
                Xbyak::Label from_back, done;
                if (known) {
                    const Word address = (a + b) & 0xffff;
                    if (address >= layout.num_regs) return {};
                    cmp(byte[regs + layout.read_mask + address], 0);
                    je(from_back);
                    mov(eax, dword[regs + address * 4]);
                    jmp(done);
                    L(from_back);
                    mov(arg1.cvt32(), address);
                } else {
                    Load(eax, x);
                    With(y, [&](const auto& operand) { add(eax, operand); });
                    movzx(ecx, ax);
                    xor_(eax, eax);
                    cmp(ecx, layout.num_regs);
                    jae(done, T_NEAR);
                    cmp(byte[regs + rcx + layout.read_mask], 0);
                    je(from_back);
                    mov(eax, dword[regs + rcx * 4]);
                    jmp(done);
                    L(from_back);
                    mov(arg1.cvt32(), ecx);
                }
                mov(arg0, ctx);
                mov(rax, qword[ctx + offsetof(Context, read)]);
                call(rax);
                L(done);
                return InEax;
            }
            case 30:
                reads_dram = true;
                if (x.kind == Value::Const) {
                    if (a >= 0xc00) throw Unsupported{"it reads outside the data RAM"};
                    mov(rcx, qword[ctx + offsetof(Context, dram)]);
                    mov(eax, dword[rcx + a * 4]);
                } else {
                    Load(eax, x);
                    cmp(eax, 0xc00);
                    jae(fail, T_NEAR);
                    mov(rcx, qword[ctx + offsetof(Context, dram)]);
                    mov(eax, dword[rcx + rax * 4]);
                }
                return InEax;
            case 31:
                Load(eax, x);
                cmp(eax, 0xc00);
                jae(fail, T_NEAR);
                Load(edx, y);
                mov(rcx, qword[ctx + offsetof(Context, dram)]);
                mov(dword[rcx + rax * 4], edx);
                return {};
            default:
                return {}; // The flow operations, handled above
            }
        }

        std::span<const Word> code;
        const Layout& layout;
        const bool uses_carry;
        std::vector<std::unique_ptr<Node>> nodes;
        std::vector<std::size_t> pending;
        std::list<Cold> colds;
        Xbyak::Label success, leave, fail;
    };

    Report Compile(std::span<const Word> code, Word start) {
        Program& program = programs[start];
        program.known = true;
        Report report;
        try {
            auto compiler = std::make_unique<Compiler>(code, layout, false);
            compiler->Run(start);
            if (compiler->needs_carry) {
                compiler = std::make_unique<Compiler>(code, layout, true);
                compiler->Run(start);
            }
            if (!arena) {
                arena = std::make_unique<Xbyak::CodeGenerator>(ArenaBytes);
            }
            if (arena->getSize() + compiler->getSize() + 64 > ArenaBytes) {
                throw Unsupported{"there is no room for more code"};
            }
            // Its only absolute addresses are the emit functions': it runs anywhere.
            arena->align(64);
            const auto* const entry = arena->getCurr();
            arena->db(compiler->getCode(), compiler->getSize());
            program.entry = reinterpret_cast<Word (*)(Context*)>(
                reinterpret_cast<std::uintptr_t>(entry));
            program.parameters = compiler->max_consumed;
            program.reads_dram = compiler->reads_dram;
            report.nodes = compiler->NodeCount();
            report.bytes = compiler->getSize();
        } catch (const Unsupported& unsupported) {
            report.reason = unsupported.reason;
        } catch (const Xbyak::Error& error) {
            report.reason = error.what(); // Too long
        }
        return report;
    }

    const Layout layout;
    std::uint64_t generation{~std::uint64_t{0}};
    Word discards{};
    std::vector<Program> programs;
    std::unique_ptr<Xbyak::CodeGenerator> arena;
    const Program outside{};
};

} // namespace Tegra
