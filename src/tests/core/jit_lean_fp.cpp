// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// UserConfig::lean_scalar_fp must not change a bit of what guest code computes (the
// sticky FPSR flags may differ and are not compared), and
// Unsafe_HostNaNPayload only the sign and payload of NaNs. Random blocks of floating-point
// instructions on a few registers, so that results feed each other, run with and without them.

#if defined(ARCHITECTURE_x86_64) && !defined(_M_ARM64EC)

#include <algorithm>
#include <array>
#include <cstdlib>
#include <map>
#include <optional>
#include <random>
#include <string>
#include <string_view>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "jit_codegen_test_env.h"

namespace {

using namespace Dynarmic;
using namespace JitTest;

struct Encoding {
    u32 bits = 0;
    u32 mask = 0;
};

/// The decoder table's encodings whose function name starts with one of the prefixes.
std::vector<Encoding> Encodings(const std::vector<std::string_view>& prefixes) {
    const std::vector<std::pair<std::string_view, std::string_view>> list{
#define INST(fn, name, bitstring) {#fn, bitstring},
#include "dynarmic/frontend/A64/decoder/a64.inc"
#undef INST
    };
    std::vector<Encoding> result;
    for (const auto prefix : prefixes) {
        const size_t before = result.size();
        for (const auto& [fn, bitstring] : list) {
            if (!fn.starts_with(prefix)) {
                continue;
            }
            Encoding encoding;
            for (size_t i = 0; i < 32; ++i) {
                const u32 bit = 1u << (31 - i);
                if (bitstring[i] == '0' || bitstring[i] == '1') {
                    encoding.mask |= bit;
                    encoding.bits |= bitstring[i] == '1' ? bit : 0;
                }
            }
            result.push_back(encoding);
        }
        CAPTURE(prefix);
        REQUIRE(result.size() > before);
    }
    return result;
}

struct Result {
    std::array<u64, 31> regs;
    std::array<Vector, 32> vecs;
    u32 nzcv;
    std::map<u64, u8> memory;
    bool operator==(const Result&) const = default;
};

/// S0 to S7 and their neighbours: mostly ordinary numbers, some special ones.
u32 Word(std::mt19937_64& rng) {
    constexpr std::array<u32, 14> special{0,          0x80000000, 0x7F800000, 0xFF800000, 0x7FC00000,
                                          0xFFC01234, 0x7F800001, 0xFFA00000, 1,          0x807FFFFF,
                                          0x00800000, 0x7F7FFFFF, 0x3F800000, 0xBF800000};
    const u64 random = rng();
    if (random % 5 == 0) {
        return special[(random >> 8) % special.size()];
    }
    return (u32(random >> 32) & 0x807F'FFFF) | (u32(120 + (random >> 8) % 16) << 23);
}

u64 Double(std::mt19937_64& rng) {
    constexpr std::array<u64, 8> special{0,
                                         u64{1} << 63,
                                         0x7FF0000000000000,
                                         0x7FF8000000000000,
                                         0xFFF0000000000001,
                                         1,
                                         0x0010000000000000,
                                         0x3FF0000000000000};
    const u64 random = rng();
    if (random % 5 == 0) {
        return special[(random >> 8) % special.size()];
    }
    return (rng() & 0x800F'FFFF'FFFF'FFFF) | ((1018 + (random >> 8) % 12) << 52);
}

struct Machine {
    explicit Machine(bool lean, bool host_nan) : monitor{1} {
        A64::UserConfig config{};
        config.callbacks = &env;
        config.global_monitor = &monitor;
        config.enable_cycle_counting = false;
        EnableCodegenOptions(config);
        config.lean_scalar_fp = lean;
        if (host_nan) {
            config.unsafe_optimizations = true;
            config.optimizations |= OptimizationFlag::Unsafe_HostNaNPayload;
        }
        jit.emplace(config);
        env.jit = &*jit;
    }

    Result Run(const std::vector<u32>& code, u64 start, const std::array<u64, 31>& regs,
               const std::array<Vector, 32>& vecs, u32 nzcv, u32 fpcr) {
        env.code = code;
        env.code_start = start;
        env.memory.clear();
        jit->ClearCache();
        jit->SetRegisters(regs);
        jit->SetVectors(vecs);
        jit->SetSP(0x10000);
        jit->SetPC(start);
        jit->SetPstate(nzcv << 28);
        jit->SetFpcr(fpcr);
        jit->SetFpsr(0);
        jit->Run();
        return {jit->GetRegisters(), jit->GetVectors(), jit->GetPstate() >> 28, env.memory};
    }

    BlockEnv env;
    ExclusiveMonitor monitor;
    std::optional<A64::Jit> jit;
};

size_t Iterations() {
    const char* const text = std::getenv("LICHII_JIT_FUZZ_ITERATIONS");
    return text != nullptr ? std::strtoull(text, nullptr, 10) : 3000;
}

template <typename Check>
void Fuzz(const std::vector<Encoding>& encodings, bool singles_only, Machine& reference,
          std::vector<Machine*> machines, u64 seed, Check&& check) {
    std::mt19937_64 rng{seed};
    // AHP is left out: half precision takes the same host functions either way.
    constexpr std::array<u32, 8> fpcrs{0, 0, 0, 0x02000000, 0x01000000, 0x03000000, 0x00400000, 0x00C00000};
    for (size_t iteration = 0; iteration < Iterations(); ++iteration) {
        std::array<u64, 31> regs;
        std::array<Vector, 32> vecs;
        for (u64& reg : regs) {
            reg = rng() & 0xFFF0;
        }
        for (Vector& vec : vecs) {
            for (u64& half : vec) {
                half = singles_only || rng() % 2 ? u64{Word(rng)} << 32 | Word(rng) : Double(rng);
            }
        }
        std::vector<u32> code(1 + rng() % 24);
        for (u32& inst : code) {
            const Encoding& encoding = encodings[rng() % encodings.size()];
            // Registers 0 to 7, and with singles_only the single-precision forms.
            const u32 kept = singles_only ? 0x00D86318 : 0x00186318;
            inst = encoding.bits | (u32(rng()) & ~encoding.mask & ~kept);
        }
        code.push_back(Svc0);
        const u64 start = 0x100000 + iteration * 0x100;
        const u32 nzcv = u32(rng() % 16);
        const u32 fpcr = fpcrs[rng() % fpcrs.size()];
        const Result expected = reference.Run(code, start, regs, vecs, nzcv, fpcr);
        for (Machine* const machine : machines) {
            const Result actual = machine->Run(code, start, regs, vecs, nzcv, fpcr);
            if (!check(expected, actual)) {
                std::string text;
                for (const u32 inst : code) {
                    text += std::to_string(inst) + " ";
                }
                CAPTURE(iteration, fpcr, nzcv, text);
                for (size_t i = 0; i < 8; ++i) {
                    CAPTURE(i);
                    CHECK(expected.vecs[i] == actual.vecs[i]);
                }
                CHECK(expected.nzcv == actual.nzcv);
                FAIL("The option changed a result");
            }
        }
    }
}

TEST_CASE("JIT lean scalar floating point: same bits", "[jit_codegen_options][jit_lean_fp]") {
    const auto encodings = Encodings({
        "FADD_", "FSUB_", "FMUL_", "FDIV_", "FNMUL_", "FMADD_", "FMSUB_", "FNMADD_", "FNMSUB_", "FSQRT_",
        "FABS_", "FNEG_", "FABD_", "FMAX", "FMIN", "FRECP", "FRSQRT", "FMLA_", "FMLS_", "FADDP_",
        "FADD_float", "FSUB_float", "FMUL_float", "FDIV_float", "FMADD_float", "FMSUB_float", "FMUL_elt",
        "FCMP", "FCCMP", "FCSEL_", "FCSEL_", "FCVT_float", "FCVTZS_float_int", "SCVTF_float_int", "SCVTF_int",
        "FMOV_float", "FMOV_float_gen", "FRINT", "DUP_elt", "INS_", "INS_elt", "UMOV", "ZIP1", "EXT",
        "MOVI", "LDR_imm_fpsimd", "STR_imm_fpsimd", "STP_LDP_fpsimd", "LDUR_fpsimd",
    });
    Machine reference{false, false};
    Machine lean{true, false};
    Fuzz(encodings, false, reference, {&lean}, 3673, std::equal_to<Result>{});
}

TEST_CASE("JIT host NaN payloads: same numbers, and NaNs where they belong",
          "[jit_codegen_options][jit_lean_fp]") {
    // Only operations on single-precision lanes: anything else can see a NaN's payload.
    const auto encodings = Encodings({
        "FADD_float", "FSUB_float", "FMUL_float", "FDIV_float", "FNMUL_float", "FMADD_float", "FMSUB_float",
        "FNMADD_float", "FNMSUB_float", "FSQRT_float", "FABS_float", "FNEG_float", "FMAX_float", "FMIN_float",
        "FMAXNM_float", "FMINNM_float", "FCMP_float", "FCMPE_float", "FCCMP_float", "FCSEL_float", "FADD_2",
        "FSUB_2", "FMUL_vec_2", "FDIV_2", "FSQRT_2", "FMLA_vec_2", "FMLS_vec_2", "FMUL_elt_2", "FMUL_elt_4",
        "FMLA_elt_2", "FMLA_elt_4", "FMLS_elt_4", "FADDP_vec_2", "FMAX_2", "FMIN_2", "FRECPS_2", "FRECPS_4",
        "FRSQRTS_2", "FRSQRTS_4", "FCMGT_reg_4", "FCVTZS_int_4", "FCVTZS_float_int",
    });
    Machine reference{false, false};
    Machine host_nan{false, true};
    Machine both{true, true};
    Fuzz(encodings, true, reference, {&host_nan, &both}, 3683, [](const Result& a, const Result& b) {
        const auto is_nan = [](u32 word) { return (word & 0x7FFFFFFF) > 0x7F800000; };
        for (size_t i = 0; i < a.vecs.size(); ++i) {
            for (size_t lane = 0; lane < 4; ++lane) {
                const u32 x = u32(a.vecs[i][lane / 2] >> (lane % 2 * 32));
                const u32 y = u32(b.vecs[i][lane / 2] >> (lane % 2 * 32));
                if (x != y && !(is_nan(x) && is_nan(y))) {
                    return false;
                }
            }
        }
        return a.regs == b.regs && a.nzcv == b.nzcv;
    });
}

} // namespace

#endif
