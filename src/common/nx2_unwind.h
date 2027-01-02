// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

// The Linux x86-64 half of nx2_sampler: unwinds a copy of a thread's registers and stack with the
// .eh_frame data of the loaded modules, outside the thread it came from.
namespace Nx2Sampler::Unwind {

// DWARF register numbers.
constexpr size_t RegBp = 6;
constexpr size_t RegSp = 7;
constexpr size_t RegIp = 16;
constexpr size_t RegCount = 17;

struct Registers {
    std::array<uint64_t, RegCount> value{};
    uint32_t valid = 0; ///< bit n: register n is known

    bool Has(size_t reg) const {
        return reg < RegCount && (valid >> reg & 1) != 0;
    }
    void Set(size_t reg, uint64_t v) {
        value[reg] = v;
        valid |= 1U << reg;
    }
};

/// Stack bytes copied from the thread; `base` is the address of the first.
struct Stack {
    uint64_t base = 0;
    size_t size = 0;
    const unsigned char* data = nullptr;

    bool Read(uint64_t address, uint64_t& value) const;
};

struct Module {
    std::string name; ///< file name without its directory
    std::string path; ///< what to open for its symbols; empty for the vdso
    uint64_t bias = 0; ///< address - bias = the address in the ELF file
    uint64_t begin = 0;
    uint64_t end = 0;
    std::vector<std::pair<uint64_t, uint64_t>> text; ///< executable segments
    const unsigned char* eh_frame_hdr = nullptr;
    size_t eh_frame_hdr_size = 0;
    void* pin = nullptr; ///< dlopen handle that keeps the module loaded

    bool InText(uint64_t address) const;
};

/// The loaded modules. Each is kept loaded until the list is destroyed, so its unwind data can be
/// read in place.
class Modules {
public:
    Modules();
    ~Modules();
    Modules(const Modules&) = delete;
    Modules& operator=(const Modules&) = delete;

    /// Adds modules loaded since the last call. Cheap when there are none.
    void Refresh();

    const Module* Find(uint64_t address) const;
    const std::vector<Module>& All() const {
        return modules;
    }

private:
    std::vector<Module> modules; ///< sorted by address
    unsigned long long adds = 0;
};

/// The start of the function holding `address` by the module's unwind table, 0 if it has none.
uint64_t FunctionStart(const Module& module, uint64_t address);

enum class Stop {
    End,       ///< the outermost frame
    Generated, ///< code outside every module (the JIT)
    Depth,     ///< `frames` is full
    NoData,    ///< no unwind data, or data this can't follow
    NoStack,   ///< past the copied stack
    NoRegister ///< needs a register that isn't known
};

/// Walks from `registers`, innermost frame first. Each frame is an address inside the function: the
/// instruction pointer, or the byte before a return address, which can be the next function's start.
Stop Walk(const Modules& modules, Registers registers, const Stack& stack, size_t max_depth,
          std::vector<uint64_t>& frames);

} // namespace Nx2Sampler::Unwind
