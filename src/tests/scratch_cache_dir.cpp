// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <filesystem>
#include <random>
#include <string>
#include <system_error>
#include <catch2/reporters/catch_reporter_event_listener.hpp>
#include <catch2/reporters/catch_reporter_registrars.hpp>
#include "common/fs/path_util.h"

namespace {

/// Solid NCZ and NUP files are unpacked in the cache directory: keeps the tests out of the one of
/// whoever runs them.
class ScratchCacheDir final : public Catch::EventListenerBase {
public:
    using Catch::EventListenerBase::EventListenerBase;

    void testRunStarting(const Catch::TestRunInfo&) override {
        std::random_device random;
        path = std::filesystem::temp_directory_path() /
               ("lichii-tests-cache-" + std::to_string(random()) + "-" + std::to_string(random()));
        std::filesystem::create_directories(path);
    }

    void testCaseStarting(const Catch::TestCaseInfo&) override {
        // Each time: a test that calls SetAppDirectory puts the real one back.
        Common::FS::SetEdenPath(Common::FS::EdenPath::CacheDir, path);
    }

    void testRunEnded(const Catch::TestRunStats&) override {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }

private:
    std::filesystem::path path;
};

} // Anonymous namespace

CATCH_REGISTER_LISTENER(ScratchCacheDir)
