// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <functional>
#include <string>

namespace Nx2Sampler {

// EDEN_NX2_SAMPLE=<thread names>: a sampling profiler for named host threads (Windows and
// Linux x86-64). Names are comma separated; a name ending in '*' matches by prefix (CPUCore_*). From
// EDEN_NX2_SAMPLE_START seconds (default 60) for EDEN_NX2_SAMPLE_SECONDS (default 30), each
// thread's call stack is recorded about 1000 times a second; the counts per
// function (where the thread is, and everything on its stack) go to EDEN_NX2_SAMPLE_OUT
// (default nx2_samples.txt). On Linux, waiting threads are counted apart, and names are compared by
// their first 15 characters, which is all the kernel keeps.
void StartFromEnvironment();

/// Samples the named threads for `seconds` now (blocking), writes the report to `out` (and
/// the folded stacks to `out`.folded) and returns the report.
std::string Sample(const char* names, double seconds, const std::string& out);

/// Every host thread's name, id and distinct call stacks over `samples` looks `interval_ms` apart,
/// a frame per line as module+offset (for llvm-symbolizer with the build's symbols) and its exported
/// name. For a hang: a thread blocked in host code shows the same stack in every sample. Windows
/// pauses each thread only to read its registers; Linux and macOS pause none. `unnamed`, when set,
/// gets the report without names first, as looking names up can block on the module loader. With
/// `pause_limit_ms`, Windows pauses no more threads once one look took that long.
std::string StackSnapshot(unsigned samples, unsigned interval_ms,
                          const std::function<void(const std::string&)>& unnamed = {},
                          unsigned pause_limit_ms = 0);

} // namespace Nx2Sampler
