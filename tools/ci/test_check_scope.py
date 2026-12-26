#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

import pathlib
import subprocess
import unittest

from check_scope import scope

ROOT = pathlib.Path(__file__).resolve().parents[2]


def needed(*files: str, limit: int = 300) -> set[str]:
    return {name for name, needs in scope(list(files), limit).items() if needs}


class CheckScopeTest(unittest.TestCase):
    def test_files_the_build_does_not_read(self) -> None:
        self.assertEqual(needed("docs/nx2/symbols.md", "AGENTS.md", "dist/icon_variations/README.md"), set())
        self.assertEqual(needed("tools/bug-reports-server/pages.go", "docs/CI.md"), set())
        self.assertEqual(needed(".github/ISSUE_TEMPLATE/game.yml", ".github/workflows/nightly.yml"), set())

    def test_one_file_the_build_reads_is_enough(self) -> None:
        self.assertEqual(needed("docs/CI.md", "src/common/fs/file.cpp"), {"build"})
        for file in ("dist/whats-new/2026.12.json", "dist/languages/de.ts", "tools/nx2/debug_mcp.py",
                     "tools/windows/install-llvm.ps1", "tests/gpu_traces/corpus.json", "cpmfile.json",
                     "eglantine.profdata", "a-new-folder/file"):
            self.assertEqual(needed(file), {"build"}, file)

    def test_scripts_without_a_build(self) -> None:
        self.assertEqual(needed("tools/ci/publish-nightly.sh"), {"scripts"})
        self.assertEqual(needed(".github/workflows/release-binaries.yml"), {"scripts"})
        for file in ("tools/nx2/symbolize.py", "CMakeLists.txt", "src/core/CMakeLists.txt",
                     "CMakeModules/NxFormat.cmake", "src/lichii/bug_report_privacy.qrc"):
            self.assertEqual(needed(file), {"build", "scripts"}, file)

    def test_a_document_in_the_program_builds(self) -> None:
        self.assertEqual(needed("docs/nx2/bug-report-privacy.md"), {"build"})

    def test_what_the_build_jobs_run_builds(self) -> None:
        for file in (".github/workflows/build-check.yml", "tools/ci/cmake_probe_cache.py",
                     "tools/ci/prune-caches.sh"):
            self.assertEqual(needed(file), {"build", "scripts"}, file)

    def test_guest_cpu_changes_need_arm(self) -> None:
        for file in ("src/core/arm/nce/patcher.cpp", "src/core/memory.h",
                     "src/tests/core/arm_cpu_guest.cpp"):
            self.assertEqual(needed(file), {"build", "arm"}, file)
        self.assertEqual(needed("src/core/memory_other.h"), {"build"})

    def test_unknown_changes_run_everything(self) -> None:
        self.assertEqual(needed(*["docs/a.md"] * 300), {"build", "arm", "scripts"})
        self.assertEqual(needed(limit=0), {"build", "arm", "scripts"})
        self.assertEqual(needed("docs/a.md", limit=0), {"build", "arm", "scripts"})

    def test_a_manual_run_leaves_out_arm(self) -> None:
        self.assertEqual(needed(), {"build", "scripts"})

    def test_the_build_reads_nothing_else_that_is_skipped(self) -> None:
        """Fails when CMake or a Qt resource file starts to use a file that doesn't build."""
        found = subprocess.run(
            ["git", "grep", "-hoE",
             r"^[^#]*((docs|\.github|tools/(bug-reports-server|modstore-server|ci))/[^ <\")]*|[^ <>\"/]+\.md\b)",
             "--", "CMakeLists.txt", ":(glob)src/**/CMakeLists.txt", ":(glob)src/**/*.cmake",
             ":(glob)src/**/*.qrc", "externals/CMakeLists.txt", "CMakeModules",
             ":(glob)tools/*/CMakeLists.txt"],
            cwd=ROOT, capture_output=True, text=True, check=False).stdout.splitlines()
        used = [line.split("../")[-1] for line in found]
        self.assertEqual(used, ["docs/nx2/bug-report-privacy.md"])


if __name__ == "__main__":
    unittest.main()
