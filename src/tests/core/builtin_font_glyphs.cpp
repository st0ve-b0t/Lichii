// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <memory>
#include <optional>
#include <string_view>
#include <thread>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include "common/common_types.h"
#include "common/scope_exit.h"
#include "common/swap.h"
#include "core/file_sys/romfs.h"
#include "core/file_sys/system_archive/system_archive.h"
#include "core/file_sys/vfs/vfs.h"
#include "core/hle/kernel/k_shared_memory.h"
#include "core/hle/service/filesystem/filesystem.h"
#include "core/hle/service/hle_ipc.h"
#include "core/hle/service/ns/platform_service_manager.h"
#include "core/hle/service/server_manager.h"
#include "tests/audio_core/sysmix_test_context.h"

namespace {

u16 Be16(const std::vector<u8>& data, size_t offset) {
    REQUIRE(offset + 2 <= data.size());
    return static_cast<u16>((data[offset] << 8) | data[offset + 1]);
}

u32 Be32(const std::vector<u8>& data, size_t offset) {
    return (u32{Be16(data, offset)} << 16) | Be16(data, offset + 2);
}

// The standard font as the service decrypts it when there is no firmware font.
std::vector<u8> SynthesizedStandardFont() {
    const auto archive = FileSys::SystemArchive::SynthesizeSystemArchive(
        static_cast<u64>(Service::NS::FontArchives::Standard));
    REQUIRE(archive != nullptr);
    const auto romfs = FileSys::ExtractRomFS(archive);
    REQUIRE(romfs != nullptr);
    const auto file = romfs->GetFile(Service::NS::SHARED_FONTS[0].second);
    REQUIRE(file != nullptr);
    std::vector<u32> words(file->GetSize() / sizeof(u32));
    file->ReadBytes<u32>(words.data(), file->GetSize());
    std::transform(words.begin(), words.end(), words.begin(), Common::swap32);
    std::vector<u8> font(file->GetSize() - 8);
    Service::NS::DecryptSharedFontToTTF(words, font);
    return font;
}

size_t FindTable(const std::vector<u8>& font, std::string_view tag) {
    const u16 count = Be16(font, 4);
    for (u16 i = 0; i < count; ++i) {
        const size_t record = 12 + size_t{i} * 16;
        REQUIRE(record + 16 <= font.size());
        if (std::string_view{reinterpret_cast<const char*>(&font[record]), 4} == tag) {
            return Be32(font, record + 8);
        }
    }
    FAIL("no " << tag << " table");
    return 0;
}

// The glyph index of a code point in the Windows Unicode BMP (format 4) character map.
std::optional<u16> GlyphIndex(const std::vector<u8>& font, u16 code_point) {
    const size_t cmap = FindTable(font, "cmap");
    const u16 subtables = Be16(font, cmap + 2);
    for (u16 i = 0; i < subtables; ++i) {
        const size_t record = cmap + 4 + size_t{i} * 8;
        const size_t table = cmap + Be32(font, record + 4);
        if (Be16(font, record) != 3 || Be16(font, record + 2) != 1 || Be16(font, table) != 4) {
            continue;
        }
        const size_t segments = Be16(font, table + 6) / 2;
        const size_t ends = table + 14;
        const size_t starts = ends + segments * 2 + 2;
        const size_t deltas = starts + segments * 2;
        const size_t range_offsets = deltas + segments * 2;
        for (size_t s = 0; s < segments; ++s) {
            if (code_point > Be16(font, ends + s * 2)) {
                continue;
            }
            const u16 start = Be16(font, starts + s * 2);
            if (code_point < start) {
                return std::nullopt;
            }
            const u16 delta = Be16(font, deltas + s * 2);
            const size_t range_offset_at = range_offsets + s * 2;
            const u16 range_offset = Be16(font, range_offset_at);
            if (range_offset == 0) {
                return static_cast<u16>(code_point + delta);
            }
            const u16 glyph =
                Be16(font, range_offset_at + range_offset + static_cast<size_t>(code_point - start) * 2);
            return glyph == 0 ? std::nullopt : std::optional<u16>{static_cast<u16>(glyph + delta)};
        }
        return std::nullopt;
    }
    FAIL("no Windows Unicode BMP character map");
    return std::nullopt;
}

// The number of contours of a glyph's outline, 0 when it has none.
int ContourCount(const std::vector<u8>& font, u16 glyph) {
    const bool long_offsets = Be16(font, FindTable(font, "head") + 50) != 0;
    const size_t loca = FindTable(font, "loca");
    const auto offset = [&](u32 index) -> size_t {
        return long_offsets ? Be32(font, loca + size_t{index} * 4)
                            : size_t{Be16(font, loca + size_t{index} * 2)} * 2;
    };
    if (offset(glyph + 1) == offset(glyph)) {
        return 0;
    }
    return static_cast<s16>(Be16(font, FindTable(font, "glyf") + offset(glyph)));
}

} // Anonymous namespace

TEST_CASE("Synthesized standard font draws the controller button icons", "[font]") {
    // Switch 2 titles look these up in the standard font. Mario Tennis Fever draws U+E0AD (the
    // top face button) before "Details"; without a glyph it shows "?".
    constexpr std::array<u16, 29> button_icons{
        0xE0A0, 0xE0A1, 0xE0A2, 0xE0A3, 0xE0A4, 0xE0A5, 0xE0A6, 0xE0A7, 0xE0A8, 0xE0A9,
        0xE0AA, 0xE0AB, 0xE0AC, 0xE0AD, 0xE0AE, 0xE0B3, 0xE0B4, 0xE0E0, 0xE0E1, 0xE0E2,
        0xE0E3, 0xE0E4, 0xE0E5, 0xE0E6, 0xE0E7, 0xE0E8, 0xE0E9, 0xE0EF, 0xE0F0,
    };
    const std::vector<u8> font = SynthesizedStandardFont();
    REQUIRE(Be32(font, 0) == 0x00010000);
    for (const u16 code_point : button_icons) {
        INFO("U+" << std::hex << code_point);
        const auto glyph = GlyphIndex(font, code_point);
        REQUIRE(glyph.has_value());
        CHECK(ContourCount(font, *glyph) > 0);
    }
    CHECK_FALSE(GlyphIndex(font, 0xE0AF).has_value());
}

TEST_CASE("Games can draw every language with the shared fonts when there is no firmware",
          "[core][font]") {
    using Service::NS::IPlatformServiceManager;
    using Service::NS::SharedFontType;

    SysmixTests::Context context;
    auto& system = context.system;
    auto& kernel = system.Kernel();
    system.GetFileSystemController().CreateFactories(*system.GetFilesystem());

    const auto client_owner = std::make_unique<Kernel::KThread>(kernel);
    Kernel::KThread& client = *client_owner;
    Kernel::KAutoObject::Create(&client);
    REQUIRE(Kernel::KThread::InitializeDummyThread(system, &client, &*context.process).IsSuccess());
    SCOPE_EXIT {
        context.process->UnregisterThread(kernel, &client);
        context.process->Close(kernel);
        kernel.UnregisterKernelObject(&client);
    };
    std::optional<std::jthread> server_thread;
    const auto server = std::make_unique<Service::ServerManager>(system);
    server_thread.emplace(
        kernel.RunOnHostCoreProcess("shared-font-test", [&] { server->LoopProcess(); }));
    const auto manager = std::make_shared<Service::SessionRequestManager>(kernel, *server);
    const auto ns = std::make_unique<IPlatformServiceManager>(system, "pl:u");
    const auto request = [&](u32 command, SharedFontType type) {
        std::array<u32_le, IPC::COMMAND_BUFFER_LENGTH> words{};
        IPC::CommandHeader header{};
        header.type.Assign(IPC::CommandType::Request);
        header.data_size.Assign(9);
        std::memcpy(words.data(), &header, sizeof(header));
        words[4] = 0x49434653;
        words[6] = command;
        words[8] = static_cast<u32>(type);

        Service::HLERequestContext ctx{kernel, context.Memory(), nullptr, &client};
        ctx.SetSessionRequestManager(manager);
        REQUIRE(ctx.PopulateFromIncomingCommandBuffer(words.data()).IsSuccess());
        ns->InvokeRequest(ctx);
        REQUIRE(ctx.CommandBuffer()[4] == 0x4f434653);
        REQUIRE(ctx.CommandBuffer()[6] == ResultSuccess.raw);
        return u32{ctx.CommandBuffer()[8]};
    };
    const auto load_font = [&](SharedFontType type) {
        const u32 size = request(2, type);
        const u32 offset = request(3, type);
        REQUIRE(size > 0);
        REQUIRE(size_t{offset} + size <= 0x1100000); // what games map
        const u8* const data = kernel.GetFontSharedMem().GetPointer() + offset;
        const std::vector<u8> font(data, data + size);
        REQUIRE(Be32(font, 0) == 0x00010000);
        return font;
    };
    const auto check_draws = [&](const std::vector<u8>& font, u16 code_point) {
        const auto glyph = GlyphIndex(font, code_point);
        const bool draws = glyph && ContourCount(font, *glyph) > 0;
        INFO("U+" << std::hex << code_point);
        CHECK(draws);
    };
    request(4, SharedFontType::JapanUSEuropeStandard);

    struct Sample {
        SharedFontType type;
        std::u16string_view text;
    };
    constexpr std::array samples{
        Sample{SharedFontType::JapanUSEuropeStandard, u"Match!日本語の試合を始めるコート選択"},
        Sample{SharedFontType::ChineseSimplified, u"Match!选择球场开始比赛啰镕"},
        Sample{SharedFontType::ExtendedChineseSimplified, u"Match!"},
        Sample{SharedFontType::ChineseTraditional, u"Match!選擇球場開始比賽鬱"},
        Sample{SharedFontType::KoreanHangul, u"Match!경기를시작합니다韓國"},
        Sample{SharedFontType::NintendoExtended, u"\uE0E0\uE0E1\uE0E2\uE0E3"},
    };
    for (const auto& [type, text] : samples) {
        INFO("font type " << static_cast<u32>(type));
        const auto font = load_font(type);
        for (const char16_t code_point : text) {
            check_draws(font, code_point);
        }
    }

    for (const auto type : {SharedFontType::JapanUSEuropeStandard, SharedFontType::ChineseSimplified,
                            SharedFontType::ChineseTraditional, SharedFontType::KoreanHangul}) {
        INFO("font type " << static_cast<u32>(type));
        const auto space = GlyphIndex(load_font(type), 0x3000);
        CHECK(space.value_or(0) != 0); // the full-width space, which has no outline
    }

    // The combining voiced sound marks go over the kana before them, so they take no width.
    const auto standard = load_font(SharedFontType::JapanUSEuropeStandard);
    const size_t metrics = FindTable(standard, "hmtx");
    REQUIRE(Be16(standard, FindTable(standard, "hhea") + 34) ==
            Be16(standard, FindTable(standard, "maxp") + 4));
    for (const u16 mark : {u16{0x3099}, u16{0x309A}}) {
        INFO("U+" << std::hex << mark);
        const auto glyph = GlyphIndex(standard, mark);
        REQUIRE(glyph.value_or(0) != 0);
        CHECK(Be16(standard, metrics + size_t{*glyph} * 4) == 0);
    }

    const auto simplified = load_font(SharedFontType::ChineseSimplified);
    for (u16 code_point = 0x4E00; code_point <= 0x9FA5; ++code_point) {
        check_draws(simplified, code_point);
    }
    const auto korean = load_font(SharedFontType::KoreanHangul);
    for (u16 code_point = 0xAC00; code_point <= 0xD7A3; ++code_point) {
        check_draws(korean, code_point);
    }

    // Switch 2 titles bring their own memory for all the fonts, so these must not need more than the
    // console's own (0x10ac658 bytes on firmware 2.2).
    CHECK(request(2000, SharedFontType::JapanUSEuropeStandard) <= 0x10ac658);
}

TEST_CASE("DecryptSharedFontToTTF rejects undersized inputs without reading them", "[font]") {
    // A font file shorter than the two-word header must not be read past its
    // end. The magic assert used to run before the size check and read
    // input[0] of an empty vector.
    std::vector<u8> out;

    std::vector<u32> empty;
    Service::NS::DecryptSharedFontToTTF(empty, out);
    CHECK(out.empty());

    std::vector<u32> one{0x12345678u};
    Service::NS::DecryptSharedFontToTTF(one, out);
    CHECK(out.empty());
}
