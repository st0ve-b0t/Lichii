#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

"""Decides which build-check jobs the changed files on stdin need, as GitHub step outputs.

A file builds unless it is listed here as one that neither the build nor its tests read, so a new
folder builds until someone adds it. A list as long as the limit may be cut off and runs everything;
a limit of 0 says that the changes are unknown. An empty list, as in a manual run, leaves out ARM.

usage: check_scope.py <file limit of the API>
"""

import re
import sys

UNREAD = re.compile(
    r"docs/|.*\.md$|\.github/|tools/(?:bug-reports-server|modstore-server|ci)/"
)
# Under a path above, but part of the program or of the build jobs.
READ = re.compile(
    r"docs/nx2/bug-report-privacy\.md$|\.github/workflows/build-check\.yml$"
    r"|tools/ci/(?:cmake_probe_cache\.py|prune-caches\.sh)$"
)
ARM = re.compile(r"src/core/arm/|src/core/memory\.(?:cpp|h)$|src/tests/core/arm_cpu_guest")
# CMake and Qt resource files too: test_check_scope.py checks that they don't read a path above.
SCRIPTS = re.compile(
    r"tools/ci/|\.github/workflows/(?:build-check|release-binaries)\.yml$"
    r"|tools/nx2/(?:test_)?symbolize\.py$|(?:.*/)?CMakeLists\.txt$|.*\.(?:cmake|qrc)$"
)


def scope(files: list[str], limit: int) -> dict[str, bool]:
    if not files or len(files) >= limit:
        return {"build": True, "arm": len(files) >= limit, "scripts": True}
    return {
        "build": any(READ.match(f) or not UNREAD.match(f) for f in files),
        "arm": any(ARM.match(f) for f in files),
        "scripts": any(SCRIPTS.match(f) for f in files),
    }


if __name__ == "__main__":
    for name, needed in scope(sys.stdin.read().splitlines(), int(sys.argv[1])).items():
        print(f"{name}={str(needed).lower()}")
