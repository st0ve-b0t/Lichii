#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

"""Fails when two folders that CMake configured at the same path would build something else.

Compares build.ninja, which holds every compile and link command, and the files that configuring
generated. CMake's own records may differ: they list which checks ran.

usage: compare_configures.py <build folder> <build folder> [<list of files to leave out>]
"""

from __future__ import annotations

import pathlib
import sys

OWN_FOLDERS = {"CMakeFiles", "cmake.tmp"}
# compile_commands.json repeats build.ninja.
# xz leaves the program of one of its checks behind (tuklib_integer.cmake).
OWN_FILES = {"CMakeCache.txt", "compile_commands.json", ".ninja_log", ".ninja_deps",
             "tuklib_integer_strict_align.c", "tuklib_integer_strict_align.a"}
# The line after this one, and the rule that runs CMake again, list CMake's own input files.
CMAKE_INPUTS = "# A missing CMake input file is not an error."


def commands(text: str) -> list[str]:
    kept: list[str] = []
    skip = False
    for line in text.splitlines():
        if skip and line.startswith("build "):
            skip = False
        elif line == CMAKE_INPUTS:
            skip = True
        elif ": RERUN_CMAKE " not in line and not line.startswith("#define BUILD_DATE "):
            kept.append(line)
    return kept


def generated(root: pathlib.Path) -> dict[str, pathlib.Path]:
    return {
        path.relative_to(root).as_posix(): path
        for path in root.rglob("*")
        if path.is_file()
        and path.name not in OWN_FILES
        and not OWN_FOLDERS.intersection(path.relative_to(root).parts[:-1])
    }


def differences(first: pathlib.Path, second: pathlib.Path, left_out: set[str]) -> list[str]:
    before, after = generated(first), generated(second)
    one_sided = (before.keys() ^ after.keys()) - left_out
    found = [f"only in one folder: {name}" for name in sorted(one_sided)]
    for name in sorted(before.keys() & after.keys()):
        if before[name].read_bytes() == after[name].read_bytes():
            continue
        old, new = (commands(path.read_text(encoding="utf-8", errors="replace"))
                    for path in (before[name], after[name]))
        if old == new:
            continue
        lines = [f"-{a}\n+{b}" for a, b in zip(old, new) if a != b][:3]
        found.append("\n".join([f"differs: {name}", *lines]))
    return found


if __name__ == "__main__":
    listed = pathlib.Path(sys.argv[3]).read_text(encoding="utf-8") if len(sys.argv) > 3 else ""
    left_out = {name.removeprefix("./") for name in listed.splitlines()}
    result = differences(pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), left_out)
    for difference in result[:20]:
        print(difference[:2000])
    print(f"{len(result)} files differ between {sys.argv[1]} and {sys.argv[2]}")
    sys.exit(1 if result else 0)
