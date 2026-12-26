#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

"""Prints the release-binaries job matrix as a GitHub step output.

A published build always has every platform. PLATFORMS picks fewer for a test build, and PGO_TRAIN
the two PGO entries. LINUX_TUNED picks Linux x86-64 PGO and its two ThinLTO variants.
"""

import json
import os
import sys

# Linux x86-64 PGO builds the same programs with clang against eglantine.profdata (see docs/CI.md).
# Eden's profile (Eden-CI/PGO) comes from Switch 1 games: with it Mario Kart World ran at about half
# the speed of the normal build, with eglantine.profdata at about the same speed. Both Windows builds
# are clang-cl with ThinLTO; windows-x86_64-pgo adds lichii-windows.profdata, an MSVC-ABI profile
# trained on Ocarina of Time (see docs/CI.md). MSVC still builds for development.
PLATFORMS = [
    {"platform": "linux-x86_64"},
    {"platform": "linux-x86_64-pgo", "pgo": True, "profile": "eglantine.profdata"},
    {"platform": "windows-x86_64"},
    {"platform": "windows-x86_64-pgo", "pgo": True, "profile": "lichii-windows.profdata"},
    {"platform": "linux-aarch64"},
    {"platform": "macos-arm64"},
]
TUNED = [
    {"platform": name, "pgo": True, "profile": "eglantine.profdata"}
    for name in ("linux-x86_64-pgo", "linux-x86_64-pgo-lto", "linux-x86_64-pgo-zen4")
]
GROUPS = {"windows and linux x86_64": ["linux-x86_64", "windows-x86_64"]}


def matrix(platforms: str, pgo_train: bool, publish: bool, linux_tuned: bool = False) -> dict:
    if linux_tuned:
        if publish or pgo_train:
            raise ValueError("linux_tuned builds are test builds without pgo_train")
        entries = TUNED
    elif pgo_train:
        entries = [entry for entry in PLATFORMS if entry.get("pgo")]
    elif platforms in ("", "all"):
        entries = PLATFORMS
    elif publish:
        raise ValueError("a published build needs every platform; run it with platforms=all")
    else:
        names = GROUPS.get(platforms, [platforms])
        entries = [entry for entry in PLATFORMS if entry["platform"] in names]
    if not entries:
        raise ValueError(f"unknown platforms '{platforms}'")
    return {"include": entries}


if __name__ == "__main__":
    try:
        result = matrix(os.environ.get("PLATFORMS", ""), os.environ.get("PGO_TRAIN") == "true",
                        os.environ.get("PUBLISH_RELEASE") == "true",
                        os.environ.get("LINUX_TUNED") == "true")
    except ValueError as error:
        sys.exit(f"::error::{error}")
    print(f"matrix={json.dumps(result)}")
