#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

"""Runs Qt's moc through a result cache, as ccache does for the compiler.

CI passes this file as CMAKE_AUTOMOC_EXECUTABLE (moc_cache.cmd on Windows). A stored result is used
only when moc itself, its arguments and the content of every file it read last time are the same.
moc lists those files in the dependency file that AUTOMOC asks for. Like ccache's direct mode, the
cache can't see a new file that would now be found earlier on the include path.

The results are in $CCACHE_DIR/moc, so they are saved and restored with the compiler's objects.
The real moc comes from $QT_ROOT_DIR.
"""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import subprocess
import sys
import tempfile
import time


def cache_dir() -> pathlib.Path:
    return pathlib.Path(os.environ["CCACHE_DIR"]) / "moc"


def real_moc() -> str:
    root = os.environ["QT_ROOT_DIR"]
    return os.path.join(root, "bin", "moc.exe") if os.name == "nt" else f"{root}/libexec/moc"


def digest(path: str) -> str:
    with open(path, "rb") as file:
        return hashlib.blake2b(file.read(), digest_size=16).hexdigest()


def expand(args: list[str]) -> list[str]:
    """Replaces response files, whose names are random, by the arguments in them."""
    expanded: list[str] = []
    for arg in args:
        if arg.startswith("@"):
            expanded += pathlib.Path(arg[1:]).read_text(encoding="utf-8").splitlines()
        else:
            expanded.append(arg)
    return expanded


def dependencies(depfile: str) -> list[str]:
    """The files a Makefile-style dependency file lists after its target."""
    text = pathlib.Path(depfile).read_text(encoding="utf-8").replace("\\\n", " ")
    listed = text.split(": ", 1)[1].replace("\\ ", "\0").replace("$$", "$").replace("\\#", "#")
    return [name.replace("\0", " ") for name in listed.split()]


def write_atomically(path: pathlib.Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix="tmp-")
    with os.fdopen(handle, "wb") as file:
        file.write(data)
    os.replace(temporary, path)


def restore(entry: pathlib.Path, output: str) -> bool:
    """Writes the stored result if every file moc read is unchanged."""
    try:
        stored = json.loads(entry.read_bytes())
        if any(digest(path) != expected for path, expected in stored["inputs"].items()):
            return False
        generated = stored["output"].encode("latin-1")
        depfile = stored["depfile"].encode("latin-1")
        stderr = str(stored["stderr"])
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return False
    pathlib.Path(output).write_bytes(generated)
    pathlib.Path(output + ".d").write_bytes(depfile)
    sys.stderr.write(stderr)
    os.utime(entry)
    return True


def store(entry: pathlib.Path, output: str, stderr: str) -> None:
    result = {
        "inputs": {path: digest(path) for path in dependencies(output + ".d")},
        "output": pathlib.Path(output).read_bytes().decode("latin-1"),
        "depfile": pathlib.Path(output + ".d").read_bytes().decode("latin-1"),
        "stderr": stderr,
    }
    write_atomically(entry, json.dumps(result).encode())


def run(args: list[str]) -> int:
    moc = real_moc()
    arguments = expand(args)
    if "-o" not in arguments or "--output-dep-file" not in arguments:
        return subprocess.run([moc, *args], check=False).returncode
    output = arguments[arguments.index("-o") + 1]
    key = hashlib.blake2b(json.dumps([digest(moc), arguments]).encode(), digest_size=16)
    entry = cache_dir() / f"{key.hexdigest()}.json"
    if restore(entry, output):
        return 0
    result = subprocess.run([moc, *args], stderr=subprocess.PIPE, text=True, check=False)
    sys.stderr.write(result.stderr)
    if result.returncode == 0:
        try:
            store(entry, output, result.stderr)
        except (OSError, IndexError) as error:
            sys.stderr.write(f"moc_cache: result not stored: {error}\n")
    return result.returncode


def evict(before: float) -> None:
    kept = removed = 0
    for entry in cache_dir().glob("*"):
        if entry.stat().st_mtime < before:
            entry.unlink()
            removed += 1
        else:
            kept += 1
    print(f"moc results: {kept} used by this build, {removed} removed")


if __name__ == "__main__":
    if sys.argv[1:2] == ["--evict-older-than"]:
        evict(time.time() - float(sys.argv[2].removesuffix("s")))
        sys.exit(0)
    sys.exit(run(sys.argv[1:]))
