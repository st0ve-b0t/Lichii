// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <atomic>
#include <chrono>
#include <fstream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include "common/fs/file.h"
#include "common/fs/path_util.h"
#include "common/scope_exit.h"
#include "core/file_sys/errors.h"
#include "core/file_sys/fsa/fs_i_filesystem.h"
#include "core/file_sys/vfs/vfs_real.h"
#include "tests/common/temp_dir.h"

TEST_CASE("Closing and committing a save keeps its bytes unchanged", "[core][vfs]") {
    const Tests::TempDir temp{"lichii-save-close"};
    FileSys::RealVfsFilesystem real;
    const auto root = real.OpenDirectory(Common::FS::PathToUTF8String(temp.Path()),
                                         FileSys::OpenMode::ReadWrite);
    FileSys::Fsa::IFileSystem save{root, true};
    const std::array<u8, 5> data{0x42, 0, 0x0a, 0x0d, 0xff};
    {
        const auto file = root->CreateFile("game_data.sav");
        REQUIRE(file);
        REQUIRE(file->Write(data.data(), data.size(), 0) == data.size());
    }
    CHECK(save.Commit() == ResultSuccess);
    const Common::FS::IOFile file{temp / "game_data.sav", Common::FS::FileAccessMode::Read};
    REQUIRE(file.IsOpen());
    CHECK(file.GetSize() == data.size());
    std::array<u8, data.size()> stored{};
    REQUIRE(file.ReadSpan(std::span<u8>{stored}) == data.size());
    CHECK(stored == data);
}

#ifdef __linux__
#include <csignal>
#include <sys/resource.h>

TEST_CASE("Save commit reports a buffered write that failed on close", "[core][vfs]") {
    const Tests::TempDir temp{"lichii-save-close"};
    FileSys::RealVfsFilesystem real;
    const auto root = real.OpenDirectory(Common::FS::PathToUTF8String(temp.Path()),
                                         FileSys::OpenMode::ReadWrite);
    FileSys::Fsa::IFileSystem save{root, true};
    const auto nested = root->CreateSubdirectory("second_save");
    REQUIRE(nested);
    FileSys::Fsa::IFileSystem other_save{nested, true};
    auto file = root->CreateFile("game_data.sav");
    REQUIRE(file);

    struct rlimit previous_limit {};
    REQUIRE(getrlimit(RLIMIT_FSIZE, &previous_limit) == 0);
    const auto previous_handler = std::signal(SIGXFSZ, SIG_IGN);
    REQUIRE(previous_handler != SIG_ERR);
    SCOPE_EXIT { std::signal(SIGXFSZ, previous_handler); };
    const struct rlimit blocked_limit {0, previous_limit.rlim_max};
    REQUIRE(setrlimit(RLIMIT_FSIZE, &blocked_limit) == 0);
    SCOPE_EXIT { setrlimit(RLIMIT_FSIZE, &previous_limit); };

    REQUIRE(file->WriteByte(0x42));
    SECTION("the pending bytes are flushed by close") {}
    SECTION("a size query already tried to flush the pending bytes") {
        CHECK(file->GetSize() == 0);
    }
    file.reset();
    CHECK(std::filesystem::file_size(temp / "game_data.sav") == 0);
    CHECK(save.Commit() == ResultUnknown);
    CHECK(save.Commit() == ResultUnknown);
    CHECK(other_save.Commit() == ResultSuccess);
}
#endif

TEST_CASE("Real VFS can replace a file while its old reference is live", "[core][vfs]") {
    const Tests::TempDir temp{"lichii-vfs"};
    const auto path = Common::FS::PathToUTF8String(temp / "trial.ghost");
    FileSys::RealVfsFilesystem fs;
    const auto ghost = fs.CreateFile(path);
    REQUIRE(ghost);
    REQUIRE(ghost->WriteByte(0x42));
    REQUIRE(ghost->ReadByte(0) == 0x42);

    REQUIRE(fs.DeleteFile(path));
    REQUIRE_FALSE(fs.OpenFile(path));
    const auto replacement = fs.CreateFile(path);
    REQUIRE(replacement);
    REQUIRE(replacement->WriteByte(0x24));
    CHECK(replacement->ReadByte(0) == 0x24);
#ifdef _WIN32
    CHECK_FALSE(ghost->ReadByte(0));
    CHECK_FALSE(ghost->WriteByte(0x55));
#else
    CHECK(ghost->ReadByte(0) == 0x42);
    REQUIRE(ghost->WriteByte(0x55));
#endif
    CHECK(replacement->ReadByte(0) == 0x24);
}

TEST_CASE("Real VFS can rename a file while its reference is live", "[core][vfs]") {
    const Tests::TempDir temp{"lichii-vfs"};
    const auto old_path = Common::FS::PathToUTF8String(temp / "old.ghost");
    const auto new_path = Common::FS::PathToUTF8String(temp / "new.ghost");
    FileSys::RealVfsFilesystem fs;
    const auto ghost = fs.CreateFile(old_path);
    REQUIRE(ghost);
    REQUIRE(ghost->WriteByte(0x42));

    {
        const auto other = fs.CreateFile(new_path);
        REQUIRE(other);
        REQUIRE(other->WriteByte(0x24));
        CHECK_FALSE(ghost->Rename("new.ghost"));
        CHECK(ghost->ReadByte(0) == 0x42);
        CHECK(other->ReadByte(0) == 0x24);
        REQUIRE(fs.DeleteFile(new_path));
    }
    REQUIRE(ghost->Rename("new.ghost"));
    REQUIRE_FALSE(fs.OpenFile(old_path));
    const auto renamed = fs.OpenFile(new_path);
    REQUIRE(renamed);
    CHECK(renamed == ghost);
    CHECK(renamed->GetSize() == 1);
    CHECK(renamed->ReadAllBytes() == std::vector<u8>{0x42});
    const auto replacement = fs.CreateFile(old_path);
    REQUIRE(replacement);
    REQUIRE(replacement->Resize(2));
    CHECK(renamed->GetSize() == 1);
    CHECK(renamed->ReadByte(0) == 0x42);
}

#ifdef _WIN32
TEST_CASE("Real VFS reports a genuinely locked delete", "[core][vfs]") {
    const Tests::TempDir temp{"lichii-vfs"};
    const auto path = temp / "trial.ghost";
    FileSys::RealVfsFilesystem fs;
    const auto dir = fs.OpenDirectory(Common::FS::PathToUTF8String(temp.Path()));
    {
        const auto seed = fs.CreateFile(Common::FS::PathToUTF8String(path));
        REQUIRE(seed);
        REQUIRE(seed->WriteByte('a'));
    }
    const auto ghost = dir->GetFile("trial.ghost");
    REQUIRE(ghost);
    REQUIRE(ghost->ReadByte(0) == 'a');
    Common::FS::IOFile external{path, Common::FS::FileAccessMode::Read};
    REQUIRE(external.IsOpen());

    CHECK(dir->DeleteFileWithResult("trial.ghost") == FileSys::ResultTargetLocked);
    CHECK(std::filesystem::exists(path));
    CHECK(dir->GetFile("trial.ghost") == ghost);
    CHECK(ghost->ReadByte(0) == 'a');
    external.Close();
    CHECK(dir->DeleteFileWithResult("trial.ghost") == ResultSuccess);
    CHECK_FALSE(std::filesystem::exists(path));
}
#endif

TEST_CASE("RealVfsFile survives its RealVfsFilesystem", "[core][vfs]") {
    // Regression test for Lichii #1673: a RealVfsFile that outlives its
    // RealVfsFilesystem must not dereference the destroyed filesystem. Before
    // the fix this was a use-after-free (ASan) when ~RealVfsFile touched the
    // destroyed filesystem's mutex and reference lists during app shutdown.
    const Tests::TempDir temp{"lichii-vfs-lifetime"};
    const auto path = Common::FS::PathToUTF8String(temp / "lifetime.txt");

    FileSys::VirtualFile file;
    FileSys::VirtualFile lazy;
    {
        FileSys::RealVfsFilesystem real_fs;
        {
            const auto seed = real_fs.CreateFile(path, FileSys::OpenMode::ReadWrite);
            REQUIRE(seed);
            const std::string contents{"hello-vfs"};
            REQUIRE(seed->Write(reinterpret_cast<const u8*>(contents.data()), contents.size(),
                                0) == contents.size());
        }

        file = real_fs.OpenFile(path, FileSys::OpenMode::Read);
        REQUIRE(file != nullptr);

        // Open the OS handle before teardown.
        std::array<u8, 16> buf{};
        REQUIRE(file->Read(buf.data(), buf.size() - 1, 0) == 9);

        lazy = real_fs.OpenFile(path, FileSys::OpenMode::Read);
        REQUIRE(lazy != nullptr);
    } // real_fs is destroyed with both files outstanding

    // Destruction of the surviving files must be safe.
    file = nullptr;
    lazy = nullptr;
    SUCCEED("files outlived the filesystem without touching it");
}

TEST_CASE("RealVfsFile operations after filesystem teardown are defined", "[core][vfs]") {
    const Tests::TempDir temp{"lichii-vfs-postmortem"};
    const auto path = Common::FS::PathToUTF8String(temp / "postmortem.txt");

    FileSys::VirtualFile file;
    {
        FileSys::RealVfsFilesystem real_fs;
        {
            const auto seed = real_fs.CreateFile(path, FileSys::OpenMode::ReadWrite);
            REQUIRE(seed);
            const std::string contents{"hello-vfs"};
            REQUIRE(seed->Write(reinterpret_cast<const u8*>(contents.data()), contents.size(),
                                0) == contents.size());
        }

        file = real_fs.OpenFile(path, FileSys::OpenMode::Read);
        REQUIRE(file != nullptr);
        std::array<u8, 16> buf{};
        REQUIRE(file->Read(buf.data(), buf.size() - 1, 0) == 9);
    } // real_fs is destroyed with the file outstanding

    // An already-open handle stays usable; the filesystem object is not touched.
    std::array<u8, 16> buf{};
    CHECK(file->Read(buf.data(), buf.size() - 1, 0) == 9);
    CHECK(file->GetSize() == 9);

    // Operations that need the filesystem itself fail cleanly instead.
    CHECK(file->GetContainingDirectory() == nullptr);
    CHECK_FALSE(file->Rename("renamed"));
}

TEST_CASE("RealVfsFilesystem alive during concurrent file destruction", "[core][vfs]") {
    // Coverage: files are dropped on another thread while the filesystem is
    // alive, then the remaining files outlive the filesystem. This does NOT
    // race the filesystem's own destruction (see the next case for that).
    // Distinct paths: the cache dedupes same-path opens into one object.
    const Tests::TempDir temp{"lichii-vfs-concurrent"};
    std::vector<std::string> paths;
    for (int i = 0; i < 16; i++) {
        const auto p = Common::FS::PathToUTF8String(temp / ("c" + std::to_string(i) + ".txt"));
        const std::ofstream seed{p, std::ios::binary | std::ios::trunc};
        paths.push_back(p);
    }

    std::vector<FileSys::VirtualFile> files;
    {
        FileSys::RealVfsFilesystem real_fs;
        for (int round = 0; round < 4; round++) {
            for (const auto& p : paths) {
                files.push_back(real_fs.OpenFile(p, FileSys::OpenMode::Read));
            }
        }
        std::thread t([&] {
            for (int i = 0; i < 32; i++) {
                files[i] = nullptr;
            }
        });
        t.join();
    } // real_fs dies with files outstanding

    for (auto& f : files) {
        f = nullptr;
    }
    SUCCEED("concurrent destruction completed safely");
}

TEST_CASE("RealVfsFilesystem destroyed concurrently with file destruction", "[core][vfs]") {
    // Genuine concurrent teardown: the filesystem object dies on this thread
    // while worker threads are destroying files it handed out. Safe because
    // file destruction only touches the shared state block, which outlives
    // every participant.
    const Tests::TempDir temp{"lichii-vfs-race"};
    auto real_fs = std::make_unique<FileSys::RealVfsFilesystem>();
    std::vector<FileSys::VirtualFile> files;
    for (int i = 0; i < 8; i++) {
        const auto p = Common::FS::PathToUTF8String(temp / ("r" + std::to_string(i) + ".txt"));
        const std::ofstream seed{p, std::ios::binary | std::ios::trunc};
    }
    for (int i = 0; i < 8; i++) {
        files.push_back(real_fs->OpenFile(
            Common::FS::PathToUTF8String(temp / ("r" + std::to_string(i) + ".txt")),
            FileSys::OpenMode::Read));
        REQUIRE(files.back() != nullptr);
    }

    std::atomic<bool> go{false};
    auto dropper = [&](std::size_t begin, std::size_t end) {
        while (!go.load(std::memory_order_acquire)) {
            std::this_thread::yield();
        }
        for (std::size_t i = begin; i < end; i++) {
            files[i] = nullptr;
        }
    };
    std::thread t1(dropper, 0, files.size() / 2);
    std::thread t2(dropper, files.size() / 2, files.size());

    go.store(true, std::memory_order_release);
    real_fs.reset(); // destroy the filesystem while the droppers run
    t1.join();
    t2.join();

    SUCCEED("filesystem destruction raced file destruction safely");
}

TEST_CASE("RealVfsFilesystem cache shares file objects for the same path", "[core][vfs]") {
    const Tests::TempDir temp{"lichii-vfs-cache"};
    const auto path = Common::FS::PathToUTF8String(temp / "cache.txt");
    FileSys::RealVfsFilesystem real_fs;
    {
        const auto seed = real_fs.CreateFile(path, FileSys::OpenMode::ReadWrite);
        REQUIRE(seed);
    }

    const auto a = real_fs.OpenFile(path, FileSys::OpenMode::Read);
    const auto b = real_fs.OpenFile(path, FileSys::OpenMode::Read);
    REQUIRE(a != nullptr);
    CHECK(a == b);
}

TEST_CASE("RealVfsFilesystem still evicts its least recently used handle", "[core][vfs]") {
    // The shared-state move must not break eviction: with room for one open
    // handle, reading a second file closes the first, and re-reading the
    // first reopens it.
    const Tests::TempDir temp{"lichii-vfs-evict"};
    const auto path_a = Common::FS::PathToUTF8String(temp / "a.txt");
    const auto path_b = Common::FS::PathToUTF8String(temp / "b.txt");
    FileSys::RealVfsFilesystem real_fs{1};
    for (const auto& p : {path_a, path_b}) {
        const auto seed = real_fs.CreateFile(p, FileSys::OpenMode::ReadWrite);
        REQUIRE(seed);
        const std::array<u8, 1> contents{p == path_a ? u8{'a'} : u8{'b'}};
        REQUIRE(seed->Write(contents.data(), 1, 0) == 1);
    }

    const auto a = real_fs.OpenFile(path_a, FileSys::OpenMode::Read);
    const auto b = real_fs.OpenFile(path_b, FileSys::OpenMode::Read);
    REQUIRE(a != nullptr);
    REQUIRE(b != nullptr);

    CHECK(a->ReadByte(0) == u8{'a'});
    CHECK(b->ReadByte(0) == u8{'b'}); // evicts a's handle
    CHECK(a->ReadByte(0) == u8{'a'}); // reopens a, evicting b
    CHECK(b->ReadByte(0) == u8{'b'});
}

namespace {

// Runs `operation` on one thread against a file whose filesystem is destroyed on the
// calling thread at the same moment, many times over. Before the owner-touching paths
// were synchronized with the destructor this was a heap-use-after-free under ASan.
template <typename Operation>
void RaceOperationAgainstTeardown(const char* prefix, Operation operation) {
    const Tests::TempDir temp{prefix};
    for (int round = 0; round < 300; ++round) {
        const auto path = Common::FS::PathToUTF8String(temp / "race.txt");
        auto real_fs = std::make_unique<FileSys::RealVfsFilesystem>();
        {
            const auto seed = real_fs->CreateFile(path, FileSys::OpenMode::ReadWrite);
            REQUIRE(seed);
        }
        FileSys::VirtualFile file = real_fs->OpenFile(path, FileSys::OpenMode::ReadWrite);
        REQUIRE(file != nullptr);

        std::atomic<bool> go{false};
        std::thread worker([&] {
            while (!go.load(std::memory_order_acquire)) {
                std::this_thread::yield();
            }
            for (int i = 0; i < 2000; ++i) {
                operation(*file);
            }
        });
        go.store(true, std::memory_order_release);
        std::this_thread::sleep_for(std::chrono::microseconds(round % 40));
        real_fs.reset();
        worker.join();
    }
}

} // Anonymous namespace

TEST_CASE("RealVfsFile::Rename racing filesystem teardown stays defined", "[core][vfs]") {
    // Rename only touches the shared state, so it may succeed (filesystem still alive) or
    // fail (torn down), but never touches the destroyed owner.
    RaceOperationAgainstTeardown("lichii-vfs-rename-race", [](FileSys::VfsFile& file) {
        (void)file.Rename("race.txt");
    });
    SUCCEED("rename raced teardown safely");
}

TEST_CASE("RealVfsFile::GetContainingDirectory racing filesystem teardown stays defined",
          "[core][vfs]") {
    RaceOperationAgainstTeardown("lichii-vfs-dir-race", [](FileSys::VfsFile& file) {
        (void)file.GetContainingDirectory();
    });
    SUCCEED("containing directory raced teardown safely");
}
