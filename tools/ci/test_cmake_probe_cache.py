#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

import pathlib
import tempfile
import unittest

import cmake_probe_cache


SAMPLE_CACHE = """
// This is the CMakeCache file.
# Comment line
CMAKE_C_COMPILER:FILEPATH=/usr/bin/gcc
CMAKE_BUILD_TYPE:STRING=Release
HAVE_STDINT_H:INTERNAL=1
HAVE_SYS_TYPES_H:INTERNAL=1
HAVE_UNISTD_H:INTERNAL=
SIZEOF_INT:INTERNAL=4
HAVE_SIZEOF_INT:INTERNAL=TRUE
SDL_CPU_X64:INTERNAL=1
SDL_CPU_ARM64:INTERNAL=
TUKLIB_CPUCORES_SCHED_GETAFFINITY:INTERNAL=1
BOOST_FILESYSTEM_HAS_STATX:INTERNAL=
HAVE_MY_CUSTOM_DIR:INTERNAL=1
HAVE_STRANGE_VALUE:INTERNAL=/usr/include/foo.h
ENABLE_QT:BOOL=ON
LICHII_TESTS:BOOL=OFF
Qt6_DIR:PATH=/home/runner/Qt
WORDS_BIGENDIAN:INTERNAL=0
"""


# Results that a Windows configure looked up again on every run.
SLOW_WINDOWS_PROBES = {
    "ARCHIVE_CRYPTO_SHA512_LIBC3": "FALSE",
    "ARCHIVE_CRYPTO_MD5_LIBMD": "FALSE",
    "AVX2_SUPPORTED": "1",
    "BOOST_ATOMIC_TARGET_X86": "1",
    "CAN_PRESEED": "",
    "COMPILER_HAS_DEPRECATED_ATTR": "1",
    "CXX_FLAG_WSHADOW": "1",
    "C_FLAG_WSHADOW": "1",
    "HAS_GETADDRINFO": "",
    "LINKER_SUPPORTS_WL_NO_UNDEFINED": "",
    "VLA_SUPPORTED": "1",
}


class CMakeProbeCacheTest(unittest.TestCase):
    def test_extracts_the_slow_windows_probes(self) -> None:
        cache = "\n".join(f"{name}:INTERNAL={value}" for name, value in SLOW_WINDOWS_PROBES.items())
        self.assertEqual(dict(cmake_probe_cache.extract_probes(cache)), SLOW_WINDOWS_PROBES)

    def test_leaves_out_what_an_installed_package_decides(self) -> None:
        cache = "USE_PULSE:INTERNAL=1\nARCHIVE_CRYPTO_MD5_OPENSSL:INTERNAL=TRUE\n"
        self.assertEqual(cmake_probe_cache.extract_probes(cache), [])

    def test_extracts_only_safe_feature_probes(self) -> None:
        probes = dict(cmake_probe_cache.extract_probes(SAMPLE_CACHE))
        self.assertEqual(
            probes,
            {
                "BOOST_FILESYSTEM_HAS_STATX": "",
                "HAVE_SIZEOF_INT": "TRUE",
                "HAVE_STDINT_H": "1",
                "HAVE_SYS_TYPES_H": "1",
                "HAVE_UNISTD_H": "",
                "SDL_CPU_ARM64": "",
                "SDL_CPU_X64": "1",
                "SIZEOF_INT": "4",
                "TUKLIB_CPUCORES_SCHED_GETAFFINITY": "1",
                "WORDS_BIGENDIAN": "0",
            },
        )

    def test_rejects_paths_and_build_options(self) -> None:
        probes = dict(cmake_probe_cache.extract_probes(SAMPLE_CACHE))
        for forbidden in (
            "CMAKE_C_COMPILER",
            "CMAKE_BUILD_TYPE",
            "HAVE_MY_CUSTOM_DIR",
            "HAVE_STRANGE_VALUE",
            "ENABLE_QT",
            "LICHII_TESTS",
            "Qt6_DIR",
        ):
            self.assertNotIn(forbidden, probes)

    def test_keeps_a_type_size_with_its_check(self) -> None:
        cache = ("HAVE_HAS_SOCKLEN_T:INTERNAL=TRUE\nHAS_SOCKLEN_T:INTERNAL=4\n"
                 "HAVE_SIZE_T:INTERNAL=TRUE\nSIZE_T:INTERNAL=SIZE_T_KEYS\n")
        self.assertEqual(dict(cmake_probe_cache.extract_probes(cache)),
                         {"HAVE_HAS_SOCKLEN_T": "TRUE", "HAS_SOCKLEN_T": "4"})

    def test_leaves_out_a_result_without_its_definitions(self) -> None:
        cache = ("TUKLIB_PHYSMEM_FOUND:INTERNAL=1\nTUKLIB_PHYSMEM_SYSCONF:INTERNAL=1\n"
                 "TUKLIB_PHYSMEM_DEFINITIONS:INTERNAL=TUKLIB_PHYSMEM_SYSCONF\n")
        self.assertEqual(cmake_probe_cache.extract_probes(cache), [("TUKLIB_PHYSMEM_SYSCONF", "1")])

    def test_main_writes_valid_preload_script(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = pathlib.Path(tmp)
            cache_file = root / "CMakeCache.txt"
            out_file = root / "probes.cmake"
            cache_file.write_text(SAMPLE_CACHE, encoding="utf-8")
            rc = cmake_probe_cache.main([str(cache_file), str(out_file)])
            self.assertEqual(rc, 0)
            content = out_file.read_text(encoding="utf-8")
            self.assertIn('set(HAVE_STDINT_H "1" CACHE INTERNAL "Cached CI feature probe")', content)
            self.assertIn('set(SIZEOF_INT "4" CACHE INTERNAL "Cached CI feature probe")', content)
            self.assertNotIn("CMAKE_C_COMPILER", content)


if __name__ == "__main__":
    unittest.main()
