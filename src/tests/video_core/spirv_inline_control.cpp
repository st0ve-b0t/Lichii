// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "video_core/spirv_inline_control.h"

namespace {

struct ModuleBuilder {
    std::vector<u32> words{0x07230203u, 0x00010500u, 0u, 64u, 0u};

    void Emit(u32 opcode, std::initializer_list<u32> ops) {
        const u32 count = static_cast<u32>(ops.size() + 1);
        words.push_back((count << 16) | opcode);
        words.insert(words.end(), ops.begin(), ops.end());
    }

    size_t EmitFunction(u32 id, u32 control, size_t nop_body) {
        const size_t ctrl_idx = words.size() + 3;
        Emit(54u, {1u, id, control, 2u}); // OpFunction
        Emit(248u, {id + 100u});          // OpLabel
        for (size_t i = 0; i < nop_body; ++i) {
            Emit(0u, {}); // OpNop
        }
        Emit(253u, {}); // OpReturn
        Emit(56u, {});  // OpFunctionEnd
        return ctrl_idx;
    }

    void EmitEntryCalls(u32 exec_model, u32 entry_id, std::initializer_list<u32> callees) {
        Emit(15u, {exec_model, entry_id, 0x006e6961u}); // OpEntryPoint
        Emit(54u, {1u, entry_id, 0u, 2u});
        Emit(248u, {entry_id + 100u});
        u32 next_res = 200u;
        for (const u32 callee : callees) {
            Emit(57u, {1u, next_res++, callee}); // OpFunctionCall
        }
        Emit(253u, {});
        Emit(56u, {});
    }
};

} // namespace

TEST_CASE("MarkSharedFunctionsDontInline marks multi-call helpers and preserves entry points",
          "[video_core][spirv]") {
    ModuleBuilder m;
    const size_t ctrl_shared = m.EmitFunction(10u, 1u, 36); // Inline -> DontInline
    const size_t ctrl_once = m.EmitFunction(11u, 0u, 36);   // Called once -> untouched
    const size_t ctrl_small = m.EmitFunction(12u, 0u, 8);   // Too small -> untouched
    m.EmitEntryCalls(5u, 20u, {10u, 10u, 11u, 12u, 12u});

    REQUIRE(VideoCommon::MarkSharedFunctionsDontInline(m.words, 32, 2) == 1);
    CHECK(m.words[ctrl_shared] == 2u);
    CHECK(m.words[ctrl_once] == 0u);
    CHECK(m.words[ctrl_small] == 0u);

    // Threshold sensitivity
    CHECK(VideoCommon::MarkSharedFunctionsDontInline(m.words, 128, 2) == 0);
}

TEST_CASE("MarkSharedFunctionsDontInline ignores malformed modules", "[video_core][spirv]") {
    std::vector<u32> empty;
    CHECK(VideoCommon::MarkSharedFunctionsDontInline(empty) == 0);

    std::vector<u32> bad_magic{0x12345678u, 0u, 0u, 1u, 0u};
    CHECK(VideoCommon::MarkSharedFunctionsDontInline(bad_magic) == 0);

    std::vector<u32> zero_count{0x07230203u, 0u, 0u, 1u, 0u, 0u};
    CHECK(VideoCommon::MarkSharedFunctionsDontInline(zero_count) == 0);
}
