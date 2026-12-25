// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include <cstring>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "common/common_types.h"
#include "core/file_sys/romfs.h"
#include "core/file_sys/vfs/vfs_vector.h"

namespace {

using FileSys::VirtualDir;
using FileSys::VirtualFile;

VirtualFile File(const std::string& name, std::string_view content) {
    return std::make_shared<FileSys::VectorVfsFile>(std::vector<u8>{content.begin(), content.end()},
                                                    name);
}

VirtualDir Dir(const std::string& name, std::vector<VirtualFile> files,
               std::vector<VirtualDir> dirs = {}) {
    return std::make_shared<FileSys::VectorVfsDirectory>(std::move(files), std::move(dirs), name);
}

// Finds a file as the console's SDK does: through the hash tables, with names as unsigned bytes.
class GuestRomFS {
public:
    explicit GuestRomFS(const VirtualFile& file) : image{file->ReadAllBytes()} {}

    std::optional<std::string> Read(std::string_view path) const {
        u32 parent = 0;
        while (true) {
            const auto slash = path.find('/');
            const bool is_file = slash == std::string_view::npos;
            const auto entry = Find(is_file, parent, path.substr(0, slash));
            if (!entry) {
                return std::nullopt;
            }
            if (is_file) {
                const u64 at = Get<u64>(0x38) + *entry;
                const u64 offset = Get<u64>(0x48) + Get<u64>(at + 0x8);
                return std::string(reinterpret_cast<const char*>(image.data() + offset),
                                   Get<u64>(at + 0x10));
            }
            parent = *entry;
            path.remove_prefix(slash + 1);
        }
    }

private:
    template <typename T>
    T Get(u64 at) const {
        T value;
        REQUIRE(at + sizeof(T) <= image.size());
        std::memcpy(&value, image.data() + at, sizeof(T));
        return value;
    }

    std::optional<u32> Find(bool is_file, u32 parent, std::string_view name) const {
        const u64 buckets = Get<u64>(is_file ? 0x28 : 0x08);
        const u64 buckets_size = Get<u64>(is_file ? 0x30 : 0x10);
        const u64 table = Get<u64>(is_file ? 0x38 : 0x18);
        const u64 next_at = is_file ? 0x18 : 0x10;
        u32 hash = parent ^ 123456789;
        for (const char c : name) {
            hash = ((hash >> 5) | (hash << 27)) ^ static_cast<u8>(c);
        }
        u32 entry = Get<u32>(buckets + hash % (buckets_size / 4) * 4);
        while (entry != 0xFFFFFFFF) {
            const u64 at = table + entry;
            const u32 length = Get<u32>(at + next_at + 4);
            if (Get<u32>(at) == parent && length == name.size() &&
                std::memcmp(image.data() + at + next_at + 8, name.data(), length) == 0) {
                return entry;
            }
            entry = Get<u32>(at + next_at);
        }
        return std::nullopt;
    }

    std::vector<u8> image;
};

} // namespace

TEST_CASE("A built RomFS finds names outside ASCII", "[core][file_sys]") {
    std::vector<VirtualFile> files;
    std::vector<std::string> names;
    for (int i = 0; i < 40; ++i) {
        names.push_back("音声_" + std::to_string(i) + ".bin");
        files.push_back(File(names.back(), names.back()));
    }
    const auto romfs = FileSys::CreateRomFS(
        Dir("romfs", {File("plain.bin", "plain")}, {Dir("données", std::move(files))}));
    REQUIRE(romfs != nullptr);

    const GuestRomFS guest{romfs};
    CHECK(guest.Read("plain.bin") == "plain");
    for (const auto& name : names) {
        CAPTURE(name);
        CHECK(guest.Read("données/" + name) == name);
    }
}

// An empty file shares its offset with the file after it, so the two must keep their order.
TEST_CASE("A built RomFS keeps files that follow an empty file", "[core][file_sys]") {
    std::vector<VirtualFile> files;
    std::vector<std::string> names;
    for (int i = 0; i < 400; ++i) {
        names.push_back("f" + std::to_string(1000 + i));
        files.push_back(File(names.back(), i % 3 == 0 ? "" : names.back()));
    }
    const auto romfs = FileSys::CreateRomFS(Dir("romfs", std::move(files)));
    REQUIRE(romfs != nullptr);
    REQUIRE(romfs->ReadAllBytes().size() == romfs->GetSize());

    const GuestRomFS guest{romfs};
    for (int i = 0; i < 400; ++i) {
        CAPTURE(names[i]);
        CHECK(guest.Read(names[i]) == (i % 3 == 0 ? "" : names[i]));
    }
}
