// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstddef>
#include <vector>

namespace Tests {

/// Whether a kernel start refused at each of its `commits` commits should succeed. Every position
/// fails, but where a refused commit changes nothing. Each of the kernel's four shared memories
/// makes two commits, its allocation and then the clear of the same pages, which are committed by
/// then: refused alone (`one_refused`), the clear changes nothing and the start succeeds. Refused
/// from a point on, every later commit is refused too, so only a start whose last commit is such
/// a clear succeeds. The commits before the shared memories (the kernel's regions, as many as the
/// memory layout has, and the page buffer slab heap) all fail the start.
inline std::vector<bool> ExpectedKernelStarts(size_t commits, bool one_refused) {
    constexpr size_t SharedMemories = 4;
    std::vector<bool> starts(commits, false);
    if (one_refused) {
        for (size_t memory = 0; memory < SharedMemories && 2 * memory < commits; ++memory) {
            starts[commits - 1 - 2 * memory] = true;
        }
    } else if (commits != 0) {
        starts[commits - 1] = true;
    }
    return starts;
}

} // namespace Tests
