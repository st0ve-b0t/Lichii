#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

"""Extracts safe CMake feature-probe cache entries into a `-C` preload script.

Bundled dependencies (notably libarchive, xz, SDL3, and Boost) run hundreds of serial
try_compile probes on every clean CI configure (taking ~100 s on Windows and ~56 s on macOS).
Caching only pure boolean/integer system/compiler feature probe results skips those redundant
probes on subsequent builds while never caching paths, compiler locations, or build options.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import sys

ALLOWED_NAME = re.compile(
    r"^(?:"
    r"HAVE_[A-Z0-9_]+|"
    r"CHECK_[A-Z0-9_]+|"
    r"SDL_CPU_[A-Z0-9_]+|"
    r"TUKLIB_[A-Z0-9_]+|"
    r"BOOST_[A-Z0-9_]+_HAS_[A-Z0-9_]+|"
    r"SIZEOF_[A-Z0-9_]+|"
    r"WORDS_BIGENDIAN|"
    r"CMAKE_HAVE_[A-Z0-9_]+|"
    r"COMPILER_SUPPORTS_[A-Z0-9_]+|"
    r"CPU_INFO_[A-Z0-9_]+|"
    r"LIBC_HAS_[A-Z0-9_]+|"
    r"STDINT_H|"
    r"INTTYPES_H|"
    r"SAFE_TO_DEFINE_EXTENSIONS|"
    r"MAJOR_IN_[A-Z0-9_]+|"
    r"TIME_WITH_SYS_TIME|"
    r"STRUCT_STAT_[A-Z0-9_]+|"
    r"_PC_[A-Z0-9_]+|"
    r"C_SUPPORTS_[A-Z0-9_]+|"
    r"CXX_SUPPORTS_[A-Z0-9_]+|"
    r"HAS_C_[A-Z0-9_]+|"
    r"HAS_CXX_[A-Z0-9_]+|"
    r"HAS_(?:NULLPTR_WARNING|MSGHDR_FLAGS|FCNTL|POLL|GETADDRINFO|GETNAMEINFO|"
    r"GETHOSTBYNAME_R|GETHOSTBYADDR_R|INET_PTON|INET_NTOP)|"
    r"ARCHIVE_CRYPTO_[A-Z0-9]+_(?:LIBC[23]?|LIBMD)|"
    r"BOOST_ATOMIC_TARGET_[A-Z0-9_]+|"
    r"(?:C|CXX)_FLAG_[A-Z0-9_]+|"
    r"(?:AVX2|FAST_MATH|STACK_PROTECTOR|STACK_PROTECTOR_DISABLED|VLA)_SUPPORTED|"
    r"COMPILER_HAS_[A-Z0-9_]+|"
    r"LINKER_SUPPORTS_[A-Z0-9_]+|"
    r"CAN_PRESEED"
    r")$"
)

# Reject any variable that looks like a path/location setting rather than a feature probe, and xz's
# TUKLIB_*_FOUND: it skips the search that also sets TUKLIB_*_DEFINITIONS, which isn't kept.
DENIED_SUFFIX = re.compile(
    r"_(?:PATH|DIR|DIRS|LIBRARY|LIBRARIES|INCLUDE_DIR|INCLUDE_DIRS|EXECUTABLE|PROGRAM|FOUND|DEFINITIONS)$"
)

ALLOWED_TYPES = {"INTERNAL", "BOOL"}
ALLOWED_VALUE = re.compile(r"^(?:|0|1|ON|OFF|TRUE|FALSE|[0-9]{1,3})$")
CACHE_LINE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*):([A-Z]+)=(.*)$")


def extract_probes(cache_text: str) -> list[tuple[str, str]]:
    probes: dict[str, str] = {}
    internal: dict[str, str] = {}
    for raw_line in cache_text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith(("#", "//")):
            continue
        match = CACHE_LINE.match(line)
        if not match:
            continue
        name, cache_type, value = match.groups()
        if cache_type not in ALLOWED_TYPES:
            continue
        if cache_type == "INTERNAL":
            internal[name] = value
        if not ALLOWED_NAME.match(name):
            continue
        if DENIED_SUFFIX.search(name):
            continue
        if not ALLOWED_VALUE.match(value):
            continue
        probes.setdefault(name, value)
    # check_type_size(type NAME) looks nothing up once it finds HAVE_NAME, so NAME, the size, has to
    # be there too.
    for name in [name for name in probes if name.startswith("HAVE_")]:
        size = name.removeprefix("HAVE_")
        if size not in internal:
            continue
        if ALLOWED_VALUE.match(internal[size]):
            probes[size] = internal[size]
        else:
            del probes[name]
    return sorted(probes.items())


def render_preload(probes: list[tuple[str, str]]) -> str:
    lines = ["# Auto-generated CMake feature-probe cache for CI; do not edit."]
    for name, value in probes:
        lines.append(f'set({name} "{value}" CACHE INTERNAL "Cached CI feature probe")')
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache_file", type=pathlib.Path, help="Input CMakeCache.txt")
    parser.add_argument("output_file", type=pathlib.Path, help="Output preload .cmake file")
    args = parser.parse_args(argv)

    text = args.cache_file.read_text(encoding="utf-8", errors="replace")
    probes = extract_probes(text)
    args.output_file.parent.mkdir(parents=True, exist_ok=True)
    args.output_file.write_text(render_preload(probes), encoding="utf-8")
    print(f"Wrote {len(probes)} cached CMake feature probes to {args.output_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
