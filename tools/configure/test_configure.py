#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

"""Runs configure.sh against a fake cmake whose build.ninja depends on what it is given."""

import os
import pathlib
import subprocess
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).with_name("configure.sh")

# With LOSES_SIZE set, stored answers lose a definition, as enet's HAS_SOCKLEN_T once did, and with
# LOSES_HEADER a generated file.
FAKE_CMAKE = """#!/usr/bin/env bash
echo "$*" >> "$CALLS"
stored=no
if [ "$1" = -C ]; then stored=yes; grep -q HAVE_SIZE "$2" || exit 1; shift 2; fi
build=$4
mkdir -p "$build/CMakeFiles"
echo "$stored" > "$build/CMakeFiles/record"
if [ "$stored" = no ] || [ -z "${LOSES_HEADER:-}" ]; then echo > "$build/config.h"; fi
printf 'HAVE_SIZE:INTERNAL=TRUE\\nSIZE:INTERNAL=4\\nSTORED:STRING=%s\\n' "$stored" > "$build/CMakeCache.txt"
defines="-DHAS_SIZE=1"
if [ "$stored" = yes ] && [ -n "${LOSES_SIZE:-}" ]; then defines=; fi
printf 'build a.o: CC a.c\\n  DEFINES = %s\\n\\nbuild build.ninja: RERUN_CMAKE | %s\\n' "$defines" "$stored" > "$build/build.ninja"
printf '# A missing CMake input file is not an error.\\n\\nbuild %s: phony\\n' "$stored" >> "$build/build.ninja"
"""


class ConfigureTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = pathlib.Path(directory.name)
        (self.root / "bin").mkdir()
        cmake = self.root / "bin/cmake"
        cmake.write_text(FAKE_CMAKE)
        cmake.chmod(0o755)
        self.answers = self.root / "answers.cmake"
        self.build = self.root / "out/release"

    def configure(self, **variables: str) -> subprocess.CompletedProcess:
        environment = os.environ | variables | {
            "PATH": f"{self.root / 'bin'}{os.pathsep}{os.environ['PATH']}",
            "CALLS": str(self.root / "calls"),
        }
        return subprocess.run([str(SCRIPT), str(self.answers), str(self.build), "-DA=b c"],
                              env=environment, capture_output=True, text=True, check=False)

    def calls(self) -> list[str]:
        return (self.root / "calls").read_text().splitlines()

    def test_stores_answers_that_change_nothing(self) -> None:
        result = self.configure()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn("SIZE", self.answers.read_text())
        self.assertEqual(os.listdir(self.build.parent), ["release"])
        self.assertEqual(self.calls(), [f"-S . -B {self.build} -DA=b c",
                                        f"-C {self.answers} -S . -B {self.build} -DA=b c"])
        self.assertEqual(self.configure().returncode, 0)
        self.assertEqual(len(self.calls()), 3)

    def test_keeps_files_restored_before(self) -> None:
        restored = self.build / "src/input common/library.a"
        restored.parent.mkdir(parents=True)
        restored.write_text("library")
        result = self.configure()
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertEqual(restored.read_text(), "library")
        self.assertIn("SIZE", self.answers.read_text())

    def test_refuses_answers_that_change_the_build(self) -> None:
        result = self.configure(LOSES_SIZE="1")
        self.assertEqual(result.returncode, 3)
        self.assertIn("DEFINES = -DHAS_SIZE=1", result.stdout)
        self.assertFalse(self.answers.exists())
        self.assertEqual(os.listdir(self.build.parent), ["release"])
        self.assertIn("-DHAS_SIZE=1", (self.build / "build.ninja").read_text())

    def test_reports_a_missing_generated_file(self) -> None:
        result = self.configure(LOSES_HEADER="1")
        self.assertEqual(result.returncode, 3)
        self.assertIn("only in one folder: config.h", result.stdout)


if __name__ == "__main__":
    unittest.main()
