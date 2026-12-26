// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <filesystem>
#include "common/common_types.h"
#include "common/fs/path_util.h"
#include "tests/common/temp_dir.h"

namespace Settings {
enum class MemoryLayout : u32;
}

// Tests that change Settings include common/settings.h themselves.
class ScopedSystemTestContext {
public:
    ScopedSystemTestContext();
    ~ScopedSystemTestContext();

    ScopedSystemTestContext(const ScopedSystemTestContext&) = delete;
    ScopedSystemTestContext& operator=(const ScopedSystemTestContext&) = delete;

    const std::filesystem::path& Directory() const {
        return directory.Path();
    }

private:
    const std::filesystem::path previous_nand =
        Common::FS::GetEdenPath(Common::FS::EdenPath::NANDDir);
    const std::filesystem::path previous_sdmc =
        Common::FS::GetEdenPath(Common::FS::EdenPath::SDMCDir);
    const s32 previous_user;
    const Settings::MemoryLayout previous_memory;
    const bool previous_multicore;
    // A random name made with an exclusive create, retried while taken (Tests::TempDir). A name
    // from steady_clock was taken twice where the clock moves in steps (about 42 ns with macOS's
    // libc++): by contexts made back to back, and by tests processes started together, and the
    // second context failed. Declared last, so it is removed after the destructor has restored
    // the paths.
    const Tests::TempDir directory{"hwacod-system-test"};
};
