#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

import os
import pathlib
import subprocess
import sys
import tempfile
import unittest

SCRIPT = pathlib.Path(__file__).with_name("moc_cache.py")

# Copies its input and the header next to it to the output, and counts its runs.
FAKE_MOC = """#!/usr/bin/env python3
import pathlib, sys
args = sys.argv[1:]
if args[0].startswith("@"):
    args = pathlib.Path(args[0][1:]).read_text().splitlines()
source = pathlib.Path(args[-1])
header = source.with_name("other header.h")
with open(pathlib.Path(__file__).with_name("runs"), "a") as runs:
    runs.write("x")
if "broken" in source.read_text():
    sys.exit("moc: parse error")
print("moc: a note", file=sys.stderr)
output = args[args.index("-o") + 1]
pathlib.Path(output).write_text(source.read_text() + header.read_text() + " ".join(args[:-1]))
escaped = str(header).replace(" ", "\\\\ ")
pathlib.Path(output + ".d").write_text(f"{output}: {source} \\\\\\n  {escaped}\\n")
"""


class MocCacheTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = pathlib.Path(directory.name)
        self.moc = self.root / "qt/libexec/moc"
        self.moc.parent.mkdir(parents=True)
        self.moc.write_text(FAKE_MOC)
        self.moc.chmod(0o755)
        self.source = self.root / "widget.h"
        self.source.write_text("source ")
        self.header = self.root / "other header.h"
        self.header.write_text("header ")
        self.output = self.root / "moc_widget.cpp"

    def call(self, *args: str) -> subprocess.CompletedProcess:
        environment = os.environ | {
            "QT_ROOT_DIR": str(self.root / "qt"),
            "CCACHE_DIR": str(self.root / "ccache"),
        }
        return subprocess.run([sys.executable, str(SCRIPT), *args], env=environment,
                              capture_output=True, text=True, check=False)

    def generate(self, *defines: str) -> tuple[str, str, str]:
        self.output.unlink(missing_ok=True)
        depfile = pathlib.Path(f"{self.output}.d")
        depfile.unlink(missing_ok=True)
        result = self.call(*defines, "--output-dep-file", "-o", str(self.output), str(self.source))
        self.assertEqual(result.returncode, 0, result.stderr)
        return self.output.read_text(), depfile.read_text(), result.stderr

    def runs(self) -> int:
        return len((self.moc.parent / "runs").read_text())

    def test_repeats_the_result_without_running_moc(self) -> None:
        first = self.generate("-DA")
        self.assertEqual(self.generate("-DA"), first)
        self.assertEqual(self.runs(), 1)

    def test_runs_moc_again_when_an_input_changes(self) -> None:
        self.generate()
        self.header.write_text("changed ")
        self.assertIn("changed", self.generate()[0])
        self.source.write_text("edited ")
        self.assertIn("edited", self.generate()[0])
        self.generate("-DB")
        with self.moc.open("a") as moc:
            moc.write("# another version\n")
        self.generate("-DB")
        self.assertEqual(self.runs(), 5)

    def test_replaces_a_damaged_result(self) -> None:
        first = self.generate()
        (entry,) = (self.root / "ccache/moc").glob("*.json")
        for damaged in ("", "null", '{"inputs": null}', '{"inputs": {}}',
                        '{"inputs": {}, "output": 1, "depfile": "", "stderr": ""}'):
            entry.write_text(damaged)
            self.assertEqual(self.generate(), first, damaged)
        self.assertEqual(self.generate(), first)
        self.assertEqual(self.runs(), 6)

    def test_reads_arguments_from_a_response_file(self) -> None:
        for name in ("a.rsp", "b.rsp"):
            response = self.root / name
            response.write_text(f"--output-dep-file\n-o\n{self.output}\n{self.source}")
            self.assertEqual(self.call(f"@{response}").returncode, 0)
        self.assertEqual(self.runs(), 1)

    def test_does_not_store_a_failure(self) -> None:
        self.source.write_text("broken")
        for _ in range(2):
            result = self.call("--output-dep-file", "-o", str(self.output), str(self.source))
            self.assertNotEqual(result.returncode, 0)
            self.assertIn("parse error", result.stderr)
        self.assertEqual(self.runs(), 2)

    def test_damaged_entries_run_moc(self) -> None:
        self.generate()
        for entry in (self.root / "ccache/moc").iterdir():
            entry.write_text("{")
        self.generate()
        self.assertEqual(self.runs(), 2)

    def test_evicts_what_the_build_did_not_use(self) -> None:
        self.generate("-DOLD")
        for entry in (self.root / "ccache/moc").iterdir():
            os.utime(entry, (0, 0))
        self.generate("-DNEW")
        self.assertIn("1 used by this build, 1 removed", self.call("--evict-older-than", "60s").stdout)
        self.generate("-DNEW")
        self.assertEqual(self.runs(), 2)


if __name__ == "__main__":
    unittest.main()
