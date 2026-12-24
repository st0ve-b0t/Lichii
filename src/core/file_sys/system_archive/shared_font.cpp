// SPDX-License-Identifier: GPL-2.0-or-later

#include <cstring>
#include <numeric>
#include <span>
#include <vector>

#include "core/file_sys/system_archive/data/font_extended_chinese_simplified.h"
#include "core/file_sys/system_archive/data/font_nintendo_extended.h"
#include "core/file_sys/system_archive/data/font_standard.h"
#include "core/file_sys/system_archive/data/noto_sans_cjk.h"
#include "core/file_sys/system_archive/shared_font.h"
#include "core/file_sys/vfs/vfs_vector.h"
#include "core/hle/service/ns/font_merge.h"
#include "core/hle/service/ns/platform_service_manager.h"

namespace FileSys::SystemArchive {

namespace {

VirtualFile PackBFTTF(std::span<const u8> data, const std::string& name) {
    std::vector<u32> vec(data.size() / sizeof(u32));
    std::memcpy(vec.data(), data.data(), vec.size() * sizeof(u32));

    std::vector<u8> bfttf(data.size() + sizeof(u64));

    size_t offset = 0;
    Service::NS::EncryptSharedFont(vec, bfttf, offset);
    return std::make_shared<VectorVfsFile>(std::move(bfttf), name);
}

/// The Latin text and button icons of FONT_STANDARD with the Japanese characters added.
std::vector<u8> StandardFont() {
    std::vector<u32> codepoints(0xffff);
    std::iota(codepoints.begin(), codepoints.end(), 0);
    auto merged = Service::NS::MergeGlyphs(SharedFontData::FONT_STANDARD,
                                           SharedFontData::NotoSansJP(), codepoints);
    if (merged.empty()) {
        merged.assign(SharedFontData::FONT_STANDARD.begin(), SharedFontData::FONT_STANDARD.end());
    }
    return merged;
}

std::span<const u8> OrStandard(std::span<const u8> font) {
    return font.empty() ? std::span<const u8>{SharedFontData::FONT_STANDARD} : font;
}

} // Anonymous namespace

VirtualDir FontNintendoExtension() {
    return std::make_shared<VectorVfsDirectory>(
        std::vector<VirtualFile>{
            PackBFTTF(SharedFontData::FONT_NINTENDO_EXTENDED, "nintendo_ext_003.bfttf"),
            PackBFTTF(SharedFontData::FONT_NINTENDO_EXTENDED, "nintendo_ext2_003.bfttf"),
        },
        std::vector<VirtualDir>{});
}

VirtualDir FontStandard() {
    return std::make_shared<VectorVfsDirectory>(
        std::vector<VirtualFile>{
            PackBFTTF(StandardFont(), "nintendo_udsg-r_std_003.bfttf"),
        },
        std::vector<VirtualDir>{});
}

VirtualDir FontKorean() {
    return std::make_shared<VectorVfsDirectory>(
        std::vector<VirtualFile>{
            PackBFTTF(OrStandard(SharedFontData::NotoSansKR()), "nintendo_udsg-r_ko_003.bfttf"),
        },
        std::vector<VirtualDir>{});
}

VirtualDir FontChineseTraditional() {
    return std::make_shared<VectorVfsDirectory>(
        std::vector<VirtualFile>{
            PackBFTTF(OrStandard(SharedFontData::NotoSansTC()), "nintendo_udjxh-db_zh-tw_003.bfttf"),
        },
        std::vector<VirtualDir>{});
}

VirtualDir FontChineseSimple() {
    return std::make_shared<VectorVfsDirectory>(
        std::vector<VirtualFile>{
            PackBFTTF(OrStandard(SharedFontData::NotoSansSC()), "nintendo_udsg-r_org_zh-cn_003.bfttf"),
            PackBFTTF(SharedFontData::FONT_EXTENDED_CHINESE_SIMPLIFIED,
                      "nintendo_udsg-r_ext_zh-cn_003.bfttf"),
        },
        std::vector<VirtualDir>{});
}

} // namespace FileSys::SystemArchive
