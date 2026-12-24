// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <filesystem>
#include <string_view>
#include <system_error>
#include <vector>

#ifdef __APPLE__
#include <mach-o/dyld.h>
#endif

#include "common/fs/file.h"
#include "common/fs/fs.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "core/file_sys/system_archive/data/noto_sans_cjk.h"

namespace FileSys::SystemArchive::SharedFontData {

namespace {

std::filesystem::path ExeDirectory() {
#ifdef _WIN32
    return Common::FS::GetExeDirectory();
#elif defined(__APPLE__)
    std::array<char, 4096> path{};
    u32 size = static_cast<u32>(path.size());
    std::error_code ec;
    if (_NSGetExecutablePath(path.data(), &size) != 0) {
        return {};
    }
    return std::filesystem::canonical(path.data(), ec).parent_path();
#else
    std::error_code ec;
    return std::filesystem::read_symlink("/proc/self/exe", ec).parent_path();
#endif
}

std::vector<u8> ReadFont(std::string_view name) {
    const auto exe = ExeDirectory();
    // Beside the program, in a macOS bundle, and installed on Linux or in its packages.
    for (const auto& folder : {exe / "fonts", exe.parent_path() / "Resources" / "fonts",
                               exe.parent_path() / "share" / "lichii" / "fonts"}) {
        const auto path = folder / name;
        if (exe.empty() || !Common::FS::IsFile(path)) {
            continue;
        }
        const Common::FS::IOFile file{path, Common::FS::FileAccessMode::Read,
                                      Common::FS::FileType::BinaryFile};
        std::vector<u8> font(file.GetSize());
        if (file.ReadSpan(std::span{font}) == font.size() && font.size() > 4) {
            return font;
        }
    }
    LOG_ERROR(Common_Filesystem,
              "{} is missing from the fonts folder of this installation; games without firmware "
              "will lack Chinese, Japanese or Korean text",
              name);
    return {};
}

} // Anonymous namespace

std::span<const u8> NotoSansJP() {
    static const std::vector<u8> font = ReadFont("noto_sans_jp.ttf");
    return font;
}

std::span<const u8> NotoSansSC() {
    static const std::vector<u8> font = ReadFont("noto_sans_sc.ttf");
    return font;
}

std::span<const u8> NotoSansTC() {
    static const std::vector<u8> font = ReadFont("noto_sans_tc.ttf");
    return font;
}

std::span<const u8> NotoSansKR() {
    static const std::vector<u8> font = ReadFont("noto_sans_kr.ttf");
    return font;
}

} // namespace FileSys::SystemArchive::SharedFontData
