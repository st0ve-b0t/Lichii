// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <filesystem>
#include <stdexcept>
#include <system_error>

#include "common/fs/path_util.h"
#include "common/settings.h"
#include "tests/common/restore_eden_path.h"
#include "tests/core/system_test_context.h"

ScopedSystemTestContext::ScopedSystemTestContext()
    : previous_user{Settings::values.current_user.GetValue()},
      previous_memory{Settings::values.memory_layout_mode.GetValue()},
      previous_multicore{Settings::values.use_multi_core.GetValue()} {
    // The SD card folder is made before either path is redirected: a constructor that throws
    // does not run the destructor, so nothing may be left redirected if it fails (the folder
    // itself goes with `directory`).
    std::error_code error;
    if (!std::filesystem::create_directory(directory.Path() / "sdmc", error)) {
        throw std::runtime_error("Cannot create isolated System test directory");
    }
    Common::FS::SetEdenPath(Common::FS::EdenPath::NANDDir, directory.Path());
    // Core::System's Reporter empties sdmc/FsAccessLog.txt when it is made: keep that out of
    // the user's SD card folder too.
    Common::FS::SetEdenPath(Common::FS::EdenPath::SDMCDir, directory.Path() / "sdmc");
    Settings::values.memory_layout_mode.SetValue(Settings::MemoryLayout::Memory_4Gb);
    Settings::values.use_multi_core.SetValue(false);
}

ScopedSystemTestContext::~ScopedSystemTestContext() {
    Tests::RestoreEdenPath(Common::FS::EdenPath::NANDDir, previous_nand);
    Tests::RestoreEdenPath(Common::FS::EdenPath::SDMCDir, previous_sdmc);
    Settings::values.current_user = previous_user;
    Settings::values.memory_layout_mode.SetValue(previous_memory);
    Settings::values.use_multi_core.SetValue(previous_multicore);
}
