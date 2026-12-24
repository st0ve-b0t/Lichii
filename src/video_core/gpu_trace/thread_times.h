// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <filesystem>
#include <fstream>
#include <map>
#include <string>

#include "common/common_types.h"

namespace VideoCommon::GpuTrace {

/// What the OS counted for the threads of one name.
struct ThreadTimes {
    u64 cpu_ns{};
    /// Ready to run without a core.
    u64 ready_ns{};
};

/// By thread name, for all threads of the process. Empty where the OS has no such files (all but
/// Linux).
[[nodiscard]] inline std::map<std::string, ThreadTimes> ReadThreadTimes(
    const std::filesystem::path& tasks = "/proc/self/task") {
    std::map<std::string, ThreadTimes> times;
    std::error_code error;
    for (std::filesystem::directory_iterator it{tasks, error}, end; !error && it != end;
         it.increment(error)) {
        std::string name;
        std::ifstream comm{it->path() / "comm"};
        std::getline(comm, name);
        ThreadTimes read;
        std::ifstream schedstat{it->path() / "schedstat"};
        if (name.empty() || !(schedstat >> read.cpu_ns >> read.ready_ns)) {
            continue; // The thread ended
        }
        auto& sum = times[name];
        sum.cpu_ns += read.cpu_ns;
        sum.ready_ns += read.ready_ns;
    }
    return times;
}

} // namespace VideoCommon::GpuTrace
