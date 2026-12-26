// SPDX-License-Identifier: GPL-2.0-or-later

#include "common/bit_field.h"
#include "common/common_types.h"
#include "shader_recompiler/frontend/maxwell/translate/impl/impl.h"

namespace Shader::Maxwell {
namespace {
enum class MaxShift : u64 {
    U32,
    Undefined,
    U64,
    S64,
};

IR::U64 PackedShift(IR::IREmitter& ir, const IR::U64& packed_int, const IR::U32& safe_shift,
                    bool right_shift, bool is_signed) {
    if (!right_shift) {
        return ir.ShiftLeftLogical(packed_int, safe_shift);
    }
    if (is_signed) {
        return ir.ShiftRightArithmetic(packed_int, safe_shift);
    }
    return ir.ShiftRightLogical(packed_int, safe_shift);
}

void SHF(TranslatorVisitor& v, u64 insn, const IR::U32& shift, const IR::U32& high_bits,
         bool right_shift) {
    union {
        u64 insn;
        BitField<0, 8, IR::Reg> dest_reg;
        BitField<8, 8, IR::Reg> lo_bits_reg;
        BitField<37, 2, MaxShift> max_shift;
        BitField<47, 1, u64> cc;
        BitField<48, 1, u64> high_result;
        BitField<49, 1, u64> x_mode;
        BitField<50, 1, u64> wrap;
    } const shf{insn};

    if (shf.cc != 0) {
        throw NotImplementedException("SHF CC");
    }
    if (shf.x_mode != 0) {
        throw NotImplementedException("SHF X Mode");
    }
    // .HI (bit 48) makes SHF.R keep the high word of the shifted hi:lo, as in Mesa NAK's SM<70
    // fold, which its hardware tests exercise. NAK notes that SHF.L with .HI is an illegal
    // encoding; SHF.L keeps the high word anyway.
    if (shf.high_result != 0 && !right_shift) {
        throw NotImplementedException("SHF.L with .HI");
    }
    if (shf.max_shift == MaxShift::Undefined) {
        throw NotImplementedException("SHF Use of undefined MaxShift value");
    }
    const IR::U32 low_bits{v.X(shf.lo_bits_reg)};
    const IR::U64 packed_int{v.ir.PackUint2x32(v.ir.CompositeConstruct(low_bits, high_bits))};
    const IR::U32 max_shift{shf.max_shift == MaxShift::U32 ? v.ir.Imm32(32) : v.ir.Imm32(63)};
    const IR::U32 wrap_mask{v.ir.Imm32(shf.max_shift == MaxShift::U32 ? 31 : 63)};
    const IR::U32 safe_shift{shf.wrap != 0 ? v.ir.BitwiseAnd(shift, wrap_mask)
                                           : v.ir.UMin(shift, max_shift)};

    const bool is_signed{shf.max_shift == MaxShift::S64};
    const IR::U64 shifted_value{PackedShift(v.ir, packed_int, safe_shift, right_shift, is_signed)};
    const IR::Value unpacked_value{v.ir.UnpackUint2x32(shifted_value)};

    const bool keeps_high_word{!right_shift || shf.high_result != 0};
    IR::U32 result{v.ir.CompositeExtract(unpacked_value, keeps_high_word ? 1 : 0)};
    // A register can hold an amount of 64 or more. Unwrapped .U64/.S64 treat it as 64: SHF.L and
    // SHF.R.U64 then leave nothing, and SHF.R.S64 leaves the sign, which the shift by 63 above
    // already gave. The shift itself never takes 64, since a 64-bit OpShift by 64 is undefined.
    if (shf.max_shift != MaxShift::U32 && shf.wrap == 0 && !(right_shift && is_signed) &&
        !shift.IsImmediate()) {
        const IR::U1 below_width{v.ir.ILessThan(shift, v.ir.Imm32(64), false)};
        const IR::U32 zero{v.ir.Imm32(0)};
        result = IR::U32{v.ir.Select(below_width, result, zero)};
    }
    v.X(shf.dest_reg, result);
}

// Same fix as nxemu (https://github.com/N3xoX1/nxemu/commit/77001c5be3).
// SHF's immediate amount is bits 20-25: envytools decodes SHF.R by an immediate with U06_20, and
// nvdisasm reads those bits alone (per nxemu). GetImm20 reads 19 bits from 20 with a sign at 56,
// which takes in MaxShift from bits 37-38. Six bits cannot hold 64: an encoder other than ptxas
// that set bit 26 for it would be read as 0 here. ptxas folds constant shifts; in nxemu's ptxas
// output, SHF by a constant only takes amounts below 32, with bits 26-36 clear.
IR::U32 ImmediateAmount(TranslatorVisitor& v, u64 insn) {
    return v.ir.Imm32(static_cast<u32>((insn >> 20) & 0x3f));
}
} // Anonymous namespace

void TranslatorVisitor::SHF_l_reg(u64 insn) {
    SHF(*this, insn, GetReg20(insn), GetReg39(insn), false);
}

void TranslatorVisitor::SHF_l_imm(u64 insn) {
    SHF(*this, insn, ImmediateAmount(*this, insn), GetReg39(insn), false);
}

void TranslatorVisitor::SHF_r_reg(u64 insn) {
    SHF(*this, insn, GetReg20(insn), GetReg39(insn), true);
}

void TranslatorVisitor::SHF_r_imm(u64 insn) {
    SHF(*this, insn, ImmediateAmount(*this, insn), GetReg39(insn), true);
}

} // namespace Shader::Maxwell
