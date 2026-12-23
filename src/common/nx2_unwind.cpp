// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "common/nx2_unwind.h"

#if defined(__linux__) && defined(__x86_64__) && !defined(__ANDROID__)

#include <algorithm>
#include <cstring>
#include <iterator>
#include <optional>

#include <dlfcn.h>
#include <elf.h>
#include <link.h>
#include <unistd.h>

namespace Nx2Sampler::Unwind {
namespace {

/// Reads DWARF data, never past `end`. A read that would sets `ok` to false and gives 0.
struct Cursor {
    const unsigned char* at;
    const unsigned char* end;
    bool ok = true;

    size_t Left() const {
        return static_cast<size_t>(end - at);
    }

    template <typename T>
    T Read() {
        T value{};
        if (Left() < sizeof(T)) {
            ok = false;
            at = end;
            return value;
        }
        std::memcpy(&value, at, sizeof(T));
        at += sizeof(T);
        return value;
    }

    uint64_t Uleb() {
        uint64_t value = 0;
        for (unsigned shift = 0; ok; shift += 7) {
            const uint8_t byte = Read<uint8_t>();
            if (shift < 64) {
                value |= static_cast<uint64_t>(byte & 0x7f) << shift;
            }
            if ((byte & 0x80) == 0) {
                break;
            }
        }
        return value;
    }

    int64_t Sleb() {
        uint64_t value = 0;
        unsigned shift = 0;
        uint8_t byte = 0;
        do {
            byte = Read<uint8_t>();
            if (shift < 64) {
                value |= static_cast<uint64_t>(byte & 0x7f) << shift;
            }
            shift += 7;
        } while ((byte & 0x80) != 0 && ok);
        if (shift < 64 && (byte & 0x40) != 0) {
            value |= ~uint64_t{0} << shift;
        }
        return static_cast<int64_t>(value);
    }

    void Skip(uint64_t bytes) {
        if (bytes > Left()) {
            ok = false;
            at = end;
            return;
        }
        at += bytes;
    }

    /// A DW_EH_PE encoded pointer. Indirect ones (personality routines) keep the pointer's address.
    uint64_t Encoded(uint8_t encoding, uint64_t data_base) {
        if (encoding == 0xff) {
            return 0;
        }
        const auto here = reinterpret_cast<uint64_t>(at);
        uint64_t value = 0;
        switch (encoding & 0x0f) {
        case 0x00:
        case 0x04:
        case 0x0c:
            value = Read<uint64_t>();
            break;
        case 0x01:
            value = Uleb();
            break;
        case 0x02:
            value = Read<uint16_t>();
            break;
        case 0x03:
            value = Read<uint32_t>();
            break;
        case 0x09:
            value = static_cast<uint64_t>(Sleb());
            break;
        case 0x0a:
            value = static_cast<uint64_t>(int64_t{Read<int16_t>()});
            break;
        case 0x0b:
            value = static_cast<uint64_t>(int64_t{Read<int32_t>()});
            break;
        default:
            ok = false;
            break;
        }
        switch (encoding & 0x70) {
        case 0x00:
            break;
        case 0x10:
            value += here;
            break;
        case 0x30:
            value += data_base;
            break;
        default:
            ok = false;
            break;
        }
        return value;
    }
};

struct Rule {
    enum class Kind : uint8_t {
        Same,
        Undefined,
        Offset,      ///< saved at CFA + offset
        ValueOffset, ///< is CFA + offset
        Register,
        Expression, ///< saved at the expression's result
        ValueExpression,
    };
    Kind kind = Kind::Same;
    int64_t offset = 0;
    const unsigned char* block = nullptr;
    size_t block_size = 0;
};

struct Row {
    std::array<Rule, RegCount> rules{};
    uint64_t cfa_register = RegSp;
    int64_t cfa_offset = 0;
    const unsigned char* cfa_block = nullptr; ///< the CFA is this expression, if set
    size_t cfa_block_size = 0;
};

struct Function {
    uint64_t start;
    uint64_t end;
    uint64_t code_align;
    int64_t data_align;
    uint64_t return_register;
    uint8_t pointer_encoding;
    bool signal_frame;
    Cursor cie_code;
    Cursor fde_code;
};

/// The .eh_frame_hdr entry for `address`: the function's start and its FDE.
std::optional<std::pair<uint64_t, uint64_t>> FindEntry(const Module& module, uint64_t address) {
    if (module.eh_frame_hdr == nullptr) {
        return std::nullopt;
    }
    const auto base = reinterpret_cast<uint64_t>(module.eh_frame_hdr);
    Cursor hdr{module.eh_frame_hdr, module.eh_frame_hdr + module.eh_frame_hdr_size};
    const uint8_t version = hdr.Read<uint8_t>();
    const uint8_t frame_encoding = hdr.Read<uint8_t>();
    const uint8_t count_encoding = hdr.Read<uint8_t>();
    const uint8_t table_encoding = hdr.Read<uint8_t>();
    hdr.Encoded(frame_encoding, base);
    const uint64_t count = hdr.Encoded(count_encoding, base);
    // Every linker writes the search table as pairs of 32-bit offsets from the header.
    if (!hdr.ok || version != 1 || table_encoding != 0x3b || count == 0 ||
        count > hdr.Left() / 8) {
        return std::nullopt;
    }
    const auto entry = [&](uint64_t index) {
        std::array<int32_t, 2> offsets;
        std::memcpy(offsets.data(), hdr.at + index * 8, sizeof(offsets));
        return std::pair{base + static_cast<uint64_t>(int64_t{offsets[0]}),
                         base + static_cast<uint64_t>(int64_t{offsets[1]})};
    };
    uint64_t low = 0;
    uint64_t high = count;
    while (low < high) {
        const uint64_t middle = low + (high - low) / 2;
        if (entry(middle).first <= address) {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    if (low == 0) {
        return std::nullopt;
    }
    return entry(low - 1);
}

/// The body of the CIE or FDE at `address`, without its length.
Cursor RecordAt(const Module& module, uint64_t address) {
    const auto* const limit = reinterpret_cast<const unsigned char*>(module.end);
    if (address < module.begin || address >= module.end) {
        return {limit, limit, false};
    }
    Cursor record{reinterpret_cast<const unsigned char*>(address), limit};
    const uint32_t length = record.Read<uint32_t>();
    if (length == 0 || length == 0xffffffff || length > record.Left()) {
        record.ok = false;
        return record;
    }
    record.end = record.at + length;
    return record;
}

std::optional<Function> FindFunction(const Module& module, uint64_t address) {
    const auto entry = FindEntry(module, address);
    if (!entry) {
        return std::nullopt;
    }
    Cursor fde = RecordAt(module, entry->second);
    const auto cie_pointer_at = reinterpret_cast<uint64_t>(fde.at);
    const uint32_t cie_offset = fde.Read<uint32_t>();
    if (!fde.ok || cie_offset == 0) {
        return std::nullopt;
    }
    Cursor cie = RecordAt(module, cie_pointer_at - cie_offset);
    const uint32_t cie_id = cie.Read<uint32_t>();
    const uint8_t version = cie.Read<uint8_t>();
    if (!cie.ok || cie_id != 0 || (version != 1 && version != 3)) {
        return std::nullopt;
    }
    std::string augmentation;
    while (const char c = cie.Read<char>()) {
        augmentation += c;
    }
    Function function{};
    function.code_align = cie.Uleb();
    function.data_align = cie.Sleb();
    function.return_register = version == 1 ? cie.Read<uint8_t>() : cie.Uleb();
    if (!augmentation.empty() && augmentation[0] == 'z') {
        const uint64_t size = cie.Uleb();
        Cursor data = cie;
        cie.Skip(size);
        for (size_t i = 1; i < augmentation.size(); ++i) {
            switch (augmentation[i]) {
            case 'L':
                data.Read<uint8_t>();
                break;
            case 'P':
                data.Encoded(data.Read<uint8_t>(), 0);
                break;
            case 'R':
                function.pointer_encoding = data.Read<uint8_t>();
                break;
            case 'S':
                function.signal_frame = true;
                break;
            default:
                return std::nullopt;
            }
        }
        if (!data.ok) {
            return std::nullopt;
        }
    } else if (!augmentation.empty()) {
        return std::nullopt;
    }
    function.start = fde.Encoded(function.pointer_encoding, 0);
    function.end = function.start + fde.Encoded(function.pointer_encoding & 0x0f, 0);
    if (!augmentation.empty()) {
        fde.Skip(fde.Uleb());
    }
    if (!cie.ok || !fde.ok || address < function.start || address >= function.end) {
        return std::nullopt;
    }
    function.cie_code = cie;
    function.fde_code = fde;
    return function;
}

/// Runs call frame instructions up to `address`. False on one this doesn't know.
bool Execute(const Function& function, Cursor code, uint64_t address, const Row& initial,
             Row& row) {
    std::vector<Row> saved;
    uint64_t location = function.start;
    const auto set = [&](uint64_t reg, Rule rule) {
        if (reg < RegCount) {
            row.rules[reg] = rule;
        }
    };
    const auto block = [&](Rule::Kind kind) {
        Rule rule{kind};
        rule.block_size = code.Uleb();
        rule.block = code.at;
        code.Skip(rule.block_size);
        return rule;
    };
    const auto scaled = [&](uint64_t offset) {
        return static_cast<int64_t>(offset) * function.data_align;
    };
    while (code.ok && code.at < code.end) {
        const uint8_t op = code.Read<uint8_t>();
        const uint8_t low = op & 0x3f;
        switch (op & 0xc0) {
        case 0x40: // advance_loc
            location += low * function.code_align;
            if (location > address) {
                return true;
            }
            continue;
        case 0x80: // offset
            set(low, {Rule::Kind::Offset, scaled(code.Uleb())});
            continue;
        case 0xc0: // restore
            set(low, low < RegCount ? initial.rules[low] : Rule{});
            continue;
        default:
            break;
        }
        switch (op) {
        case 0x00: // nop
            break;
        case 0x01: // set_loc
            location = code.Encoded(function.pointer_encoding, 0);
            break;
        case 0x02: // advance_loc1
            location += code.Read<uint8_t>() * function.code_align;
            break;
        case 0x03: // advance_loc2
            location += code.Read<uint16_t>() * function.code_align;
            break;
        case 0x04: // advance_loc4
            location += code.Read<uint32_t>() * function.code_align;
            break;
        case 0x05: { // offset_extended
            const uint64_t reg = code.Uleb();
            set(reg, {Rule::Kind::Offset, scaled(code.Uleb())});
            break;
        }
        case 0x06: { // restore_extended
            const uint64_t reg = code.Uleb();
            set(reg, reg < RegCount ? initial.rules[reg] : Rule{});
            break;
        }
        case 0x07: // undefined
            set(code.Uleb(), {Rule::Kind::Undefined});
            break;
        case 0x08: // same_value
            set(code.Uleb(), {Rule::Kind::Same});
            break;
        case 0x09: { // register
            const uint64_t reg = code.Uleb();
            set(reg, {Rule::Kind::Register, static_cast<int64_t>(code.Uleb())});
            break;
        }
        case 0x0a: // remember_state
            saved.push_back(row);
            break;
        case 0x0b: // restore_state
            if (saved.empty()) {
                return false;
            }
            row = saved.back();
            saved.pop_back();
            break;
        case 0x0c: // def_cfa
            row.cfa_register = code.Uleb();
            row.cfa_offset = static_cast<int64_t>(code.Uleb());
            row.cfa_block = nullptr;
            break;
        case 0x0d: // def_cfa_register
            row.cfa_register = code.Uleb();
            row.cfa_block = nullptr;
            break;
        case 0x0e: // def_cfa_offset
            row.cfa_offset = static_cast<int64_t>(code.Uleb());
            break;
        case 0x0f: { // def_cfa_expression
            const Rule rule = block(Rule::Kind::Expression);
            row.cfa_block = rule.block;
            row.cfa_block_size = rule.block_size;
            break;
        }
        case 0x10: { // expression
            const uint64_t reg = code.Uleb();
            set(reg, block(Rule::Kind::Expression));
            break;
        }
        case 0x11: { // offset_extended_sf
            const uint64_t reg = code.Uleb();
            set(reg, {Rule::Kind::Offset, code.Sleb() * function.data_align});
            break;
        }
        case 0x12: // def_cfa_sf
            row.cfa_register = code.Uleb();
            row.cfa_offset = code.Sleb() * function.data_align;
            row.cfa_block = nullptr;
            break;
        case 0x13: // def_cfa_offset_sf
            row.cfa_offset = code.Sleb() * function.data_align;
            break;
        case 0x14: { // val_offset
            const uint64_t reg = code.Uleb();
            set(reg, {Rule::Kind::ValueOffset, scaled(code.Uleb())});
            break;
        }
        case 0x15: { // val_offset_sf
            const uint64_t reg = code.Uleb();
            set(reg, {Rule::Kind::ValueOffset, code.Sleb() * function.data_align});
            break;
        }
        case 0x16: { // val_expression
            const uint64_t reg = code.Uleb();
            set(reg, block(Rule::Kind::ValueExpression));
            break;
        }
        case 0x2e: // GNU_args_size
            code.Uleb();
            break;
        default:
            return false;
        }
        if (location > address) {
            return code.ok;
        }
    }
    return code.ok;
}

struct Evaluation {
    uint64_t value = 0;
    std::optional<Stop> error;
};

/// A DWARF expression: the operations compilers and hand-written code use in unwind data (PLT
/// entries, the signal return trampoline).
Evaluation Evaluate(const unsigned char* data, size_t size, const Registers& registers,
                    const Stack& memory, std::optional<uint64_t> initial) {
    std::array<uint64_t, 32> stack;
    size_t depth = 0;
    if (initial) {
        stack[depth++] = *initial;
    }
    Cursor code{data, data + size};
    const Evaluation failed{0, Stop::NoData};
    while (code.ok && code.at < code.end) {
        const uint8_t op = code.Read<uint8_t>();
        uint64_t value = 0;
        if (op >= 0x30 && op <= 0x4f) { // lit0..lit31
            value = op - 0x30;
        } else if (op >= 0x70 && op <= 0x8f) { // breg0..breg31
            const size_t reg = op - 0x70;
            const int64_t offset = code.Sleb();
            if (!registers.Has(reg)) {
                return {0, Stop::NoRegister};
            }
            value = registers.value[reg] + static_cast<uint64_t>(offset);
        } else {
            switch (op) {
            case 0x08:
                value = code.Read<uint8_t>();
                break;
            case 0x09:
                value = static_cast<uint64_t>(int64_t{code.Read<int8_t>()});
                break;
            case 0x0a:
                value = code.Read<uint16_t>();
                break;
            case 0x0b:
                value = static_cast<uint64_t>(int64_t{code.Read<int16_t>()});
                break;
            case 0x0c:
                value = code.Read<uint32_t>();
                break;
            case 0x0d:
                value = static_cast<uint64_t>(int64_t{code.Read<int32_t>()});
                break;
            case 0x0e:
            case 0x0f:
                value = code.Read<uint64_t>();
                break;
            case 0x10:
                value = code.Uleb();
                break;
            case 0x11:
                value = static_cast<uint64_t>(code.Sleb());
                break;
            case 0x12: // dup
                if (depth == 0) {
                    return failed;
                }
                value = stack[depth - 1];
                break;
            case 0x06: // deref
                if (depth == 0) {
                    return failed;
                }
                if (!memory.Read(stack[--depth], value)) {
                    return {0, Stop::NoStack};
                }
                break;
            case 0x23: // plus_uconst
                if (depth == 0) {
                    return failed;
                }
                value = stack[--depth] + code.Uleb();
                break;
            default: {
                if (depth < 2) {
                    return failed;
                }
                const uint64_t b = stack[--depth];
                const uint64_t a = stack[--depth];
                const auto sa = static_cast<int64_t>(a);
                const auto sb = static_cast<int64_t>(b);
                switch (op) {
                case 0x1a:
                    value = a & b;
                    break;
                case 0x1c:
                    value = a - b;
                    break;
                case 0x1e:
                    value = a * b;
                    break;
                case 0x21:
                    value = a | b;
                    break;
                case 0x22:
                    value = a + b;
                    break;
                case 0x24:
                    value = b < 64 ? a << b : 0;
                    break;
                case 0x25:
                    value = b < 64 ? a >> b : 0;
                    break;
                case 0x27:
                    value = a ^ b;
                    break;
                case 0x29:
                    value = a == b;
                    break;
                case 0x2a:
                    value = sa >= sb;
                    break;
                case 0x2b:
                    value = sa > sb;
                    break;
                case 0x2c:
                    value = sa <= sb;
                    break;
                case 0x2d:
                    value = sa < sb;
                    break;
                case 0x2e:
                    value = a != b;
                    break;
                default:
                    return failed;
                }
                break;
            }
            }
        }
        if (depth == stack.size()) {
            return failed;
        }
        stack[depth++] = value;
    }
    if (!code.ok || depth == 0) {
        return failed;
    }
    return {stack[depth - 1], std::nullopt};
}

/// Replaces `registers` with the caller's. Null on success.
std::optional<Stop> Step(const Function& function, uint64_t address, Registers& registers,
                         const Stack& stack) {
    Row initial;
    if (!Execute(function, function.cie_code, ~uint64_t{0}, initial, initial)) {
        return Stop::NoData;
    }
    Row row = initial;
    if (!Execute(function, function.fde_code, address, initial, row)) {
        return Stop::NoData;
    }
    uint64_t cfa = 0;
    if (row.cfa_block != nullptr) {
        const Evaluation result =
            Evaluate(row.cfa_block, row.cfa_block_size, registers, stack, std::nullopt);
        if (result.error) {
            return result.error;
        }
        cfa = result.value;
    } else {
        if (row.cfa_register >= RegCount) {
            return Stop::NoData;
        }
        if (!registers.Has(row.cfa_register)) {
            return Stop::NoRegister;
        }
        cfa = registers.value[row.cfa_register] + static_cast<uint64_t>(row.cfa_offset);
    }
    if (function.return_register >= RegCount) {
        return Stop::NoData;
    }
    if (row.rules[function.return_register].kind == Rule::Kind::Undefined) {
        return Stop::End;
    }

    Registers caller = registers;
    caller.Set(RegSp, cfa);
    for (size_t reg = 0; reg < RegCount; ++reg) {
        const Rule& rule = row.rules[reg];
        const bool needed = reg == function.return_register;
        uint64_t value = 0;
        std::optional<Stop> error;
        switch (rule.kind) {
        case Rule::Kind::Same:
            continue;
        case Rule::Kind::Undefined:
            caller.valid &= ~(1U << reg);
            continue;
        case Rule::Kind::Offset:
            if (!stack.Read(cfa + static_cast<uint64_t>(rule.offset), value)) {
                error = Stop::NoStack;
            }
            break;
        case Rule::Kind::ValueOffset:
            value = cfa + static_cast<uint64_t>(rule.offset);
            break;
        case Rule::Kind::Register:
            if (!registers.Has(static_cast<size_t>(rule.offset))) {
                error = Stop::NoRegister;
                break;
            }
            value = registers.value[static_cast<size_t>(rule.offset)];
            break;
        case Rule::Kind::Expression:
        case Rule::Kind::ValueExpression: {
            const Evaluation result = Evaluate(rule.block, rule.block_size, registers, stack, cfa);
            value = result.value;
            error = result.error;
            if (!error && rule.kind == Rule::Kind::Expression && !stack.Read(value, value)) {
                error = Stop::NoStack;
            }
            break;
        }
        }
        if (error) {
            if (needed || reg == RegSp) {
                return error;
            }
            caller.valid &= ~(1U << reg);
            continue;
        }
        caller.Set(reg, value);
    }
    caller.Set(RegIp, caller.value[function.return_register]);
    // The stack only shrinks on the way out, except where a signal frame leaves its own stack.
    if (!function.signal_frame && caller.value[RegSp] <= registers.value[RegSp]) {
        return Stop::NoData;
    }
    registers = caller;
    return std::nullopt;
}

/// Whether the bytes before `address` end a call instruction.
bool FollowsCall(const Module& module, uint64_t address) {
    if (!module.InText(address) || !module.InText(address - 7)) {
        return false;
    }
    const auto* const code = reinterpret_cast<const unsigned char*>(address);
    if (code[-5] == 0xe8) {
        return true;
    }
    for (int length = 2; length <= 7; ++length) { // call r/m64: ff /2
        if (code[-length] == 0xff && (code[1 - length] & 0x38) == 0x10) {
            return true;
        }
    }
    return false;
}

struct Found {
    std::vector<Module>* modules;
    const std::vector<Module>* known;
    unsigned long long adds;
};

int AddModule(dl_phdr_info* info, size_t, void* context) {
    auto& found = *static_cast<Found*>(context);
    found.adds = info->dlpi_adds;
    Module module;
    module.path = info->dlpi_name != nullptr ? info->dlpi_name : "";
    module.bias = info->dlpi_addr;
    module.begin = ~uint64_t{0};
    // Headers can name ranges the loader didn't map (tools that rewrite a library leave some).
    const auto is_loaded = [&](uint64_t begin, uint64_t end) {
        return std::any_of(info->dlpi_phdr, info->dlpi_phdr + info->dlpi_phnum,
                           [&](const ElfW(Phdr)& load) {
                               const uint64_t start = info->dlpi_addr + load.p_vaddr;
                               return load.p_type == PT_LOAD && (load.p_flags & PF_R) != 0 &&
                                      begin >= start && begin <= end &&
                                      end <= start + load.p_filesz;
                           });
    };
    for (size_t i = 0; i < info->dlpi_phnum; ++i) {
        const ElfW(Phdr)& header = info->dlpi_phdr[i];
        const uint64_t begin = info->dlpi_addr + header.p_vaddr;
        const uint64_t end = begin + header.p_memsz;
        if (header.p_type == PT_LOAD) {
            module.begin = (std::min)(module.begin, begin);
            module.end = (std::max)(module.end, end);
            if ((header.p_flags & PF_X) != 0) {
                module.text.emplace_back(begin, end);
            }
        } else if (header.p_type == PT_GNU_EH_FRAME && is_loaded(begin, end)) {
            module.eh_frame_hdr = reinterpret_cast<const unsigned char*>(begin);
            module.eh_frame_hdr_size = header.p_memsz;
        } else if (header.p_type == PT_NOTE && is_loaded(begin, end)) {
            const auto align = [&](uint64_t size) {
                const uint64_t to = header.p_align == 8 ? 8 : 4;
                return (size + to - 1) & ~(to - 1);
            };
            Cursor notes{reinterpret_cast<const unsigned char*>(begin),
                         reinterpret_cast<const unsigned char*>(end)};
            while (notes.ok && notes.Left() >= sizeof(ElfW(Nhdr))) {
                const auto note = notes.Read<ElfW(Nhdr)>();
                const unsigned char* const name = notes.at;
                notes.Skip(align(note.n_namesz));
                const unsigned char* const data = notes.at;
                notes.Skip((std::min<uint64_t>)(align(note.n_descsz), notes.Left()));
                if (notes.ok && note.n_type == NT_GNU_BUILD_ID && note.n_namesz == 4 &&
                    std::memcmp(name, "GNU", 4) == 0 && data + note.n_descsz <= notes.end) {
                    for (size_t byte = 0; byte < note.n_descsz; ++byte) {
                        constexpr char digits[] = "0123456789abcdef";
                        module.build_id += digits[data[byte] >> 4];
                        module.build_id += digits[data[byte] & 15];
                    }
                }
            }
        }
    }
    if (module.end == 0 ||
        std::any_of(found.known->begin(), found.known->end(),
                    [&](const Module& known) { return known.begin == module.begin; })) {
        return 0;
    }
    found.modules->push_back(std::move(module));
    return 0;
}

} // Anonymous namespace

bool Stack::Read(uint64_t address, uint64_t& value) const {
    if (address < base || size < sizeof(value) || address - base > size - sizeof(value)) {
        return false;
    }
    std::memcpy(&value, data + (address - base), sizeof(value));
    return true;
}

bool Module::InText(uint64_t address) const {
    return std::any_of(text.begin(), text.end(), [address](const auto& segment) {
        return address >= segment.first && address < segment.second;
    });
}

Modules::Modules() {
    Refresh();
}

Modules::~Modules() {
    for (const Module& module : modules) {
        if (module.pin != nullptr) {
            dlclose(module.pin);
        }
    }
}

void Modules::Refresh() {
    unsigned long long current = 0;
    dl_iterate_phdr(
        [](dl_phdr_info* info, size_t, void* out) {
            *static_cast<unsigned long long*>(out) = info->dlpi_adds;
            return 1;
        },
        &current);
    if (current == adds) {
        return;
    }
    std::vector<Module> added;
    Found found{&added, &modules, 0};
    dl_iterate_phdr(AddModule, &found);
    adds = found.adds;
    for (Module& module : added) {
        if (module.path.empty()) {
            // The program itself, which is never unloaded.
            char target[4096];
            const ssize_t length = readlink("/proc/self/exe", target, sizeof(target));
            const std::string path{target, static_cast<size_t>((std::max<ssize_t>)(length, 0))};
            module.name = path.substr(path.rfind('/') + 1);
            module.path = "/proc/self/exe";
        } else {
            module.name = module.path.substr(module.path.rfind('/') + 1);
            if (module.path.find('/') == std::string::npos) {
                module.path.clear(); // the vdso, which has no file
            } else {
                module.pin = dlopen(module.path.c_str(), RTLD_LAZY | RTLD_NOLOAD);
                if (module.pin == nullptr) {
                    // Unloaded since, or in another namespace: its memory could vanish, so
                    // only its name is used.
                    module.eh_frame_hdr = nullptr;
                    module.text.clear();
                }
            }
        }
        modules.push_back(std::move(module));
    }
    std::sort(modules.begin(), modules.end(),
              [](const Module& a, const Module& b) { return a.begin < b.begin; });
}

const Module* Modules::Find(uint64_t address) const {
    const auto next =
        std::upper_bound(modules.begin(), modules.end(), address,
                         [](uint64_t value, const Module& module) { return value < module.begin; });
    if (next == modules.begin() || address >= std::prev(next)->end) {
        return nullptr;
    }
    return &*std::prev(next);
}

uint64_t FunctionStart(const Module& module, uint64_t address) {
    const auto function = FindFunction(module, address);
    return function ? function->start : 0;
}

Stop Walk(const Modules& modules, Registers registers, const Stack& stack, size_t max_depth,
          std::vector<uint64_t>& frames) {
    frames.clear();
    bool exact = true; // the address is an instruction to run, not the one after a call
    while (true) {
        const uint64_t address = registers.value[RegIp];
        if (address == 0) {
            return Stop::End;
        }
        if (frames.size() == max_depth) {
            return Stop::Depth;
        }
        frames.push_back(address);
        const uint64_t lookup = exact ? address : address - 1;
        const Module* const module = modules.Find(lookup);
        // Generated code ends the walk, as on Windows: the JIT gives no usable unwind data, and
        // its registers hold guest values.
        if (module == nullptr || !module->InText(lookup)) {
            return Stop::Generated;
        }
        const auto function = FindFunction(*module, lookup);
        if (!function) {
            // Hand-written code without unwind data. Most of it is a leaf that pushed nothing, so
            // its return address is on top of the stack: checked, as a wrong one invents a caller.
            uint64_t caller = 0;
            if (frames.size() != 1 || !stack.Read(registers.value[RegSp], caller)) {
                return Stop::NoData;
            }
            const Module* const caller_module = modules.Find(caller);
            if (caller_module == nullptr || !FollowsCall(*caller_module, caller)) {
                return Stop::NoData;
            }
            registers.Set(RegIp, caller);
            registers.Set(RegSp, registers.value[RegSp] + 8);
            exact = false;
            continue;
        }
        if (const auto stop = Step(*function, lookup, registers, stack)) {
            return *stop;
        }
        exact = function->signal_frame;
    }
}

} // namespace Nx2Sampler::Unwind

#endif
