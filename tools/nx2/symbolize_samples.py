#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later
"""Names the functions in a Linux EDEN_NX2_SAMPLE report taken with a stripped build.

    python3 -I tools/nx2/symbolize_samples.py <report> <symbols>...

<report> is EDEN_NX2_SAMPLE_OUT; its .folded file is done too. <symbols> are the files or folders
of the build's `symbols-linux-*` artifact. A file is used for a module only when its build id is
the one in the report. Writes <report>.named and <report>.named.folded.
"""

import argparse
import bisect
import collections
import pathlib
import re
import shutil
import struct
import subprocess
import sys

SHT_SYMTAB, SHT_NOTE, SHT_DYNSYM = 2, 7, 11
STT_FUNC, STT_GNU_IFUNC = 2, 10
OFFSET = re.compile(r"(?<![^\s;])([^\s;]+)\+(0x[0-9a-f]+)(?![^\s;])")


class Elf:
    """The build id and function symbols of a 64-bit little-endian ELF file."""

    def __init__(self, data):
        if data[:6] != b"\x7fELF\x02\x01":
            raise ValueError("not a 64-bit ELF file")
        self.data = data
        offset, = struct.unpack_from("<Q", data, 0x28)
        size, count = struct.unpack_from("<HH", data, 0x3A)
        # type, offset, size, link of each section
        self.sections = []
        for index in range(count):
            header = struct.unpack_from("<IIQQQQIIQQ", data, offset + index * size)
            self.sections.append((header[1], header[4], header[5], header[6]))
        self.build_id = self._build_id()

    def _build_id(self):
        for kind, offset, size, _ in self.sections:
            at, end = offset, offset + size
            while kind == SHT_NOTE and at + 12 <= end:
                name_size, desc_size, note = struct.unpack_from("<III", self.data, at)
                desc = at + 12 + (name_size + 3 & ~3)
                if note == 3 and self.data[at + 12:at + 16] == b"GNU\0":
                    return self.data[desc:desc + desc_size].hex()
                at = desc + (desc_size + 3 & ~3)
        return ""

    def functions(self):
        """Sorted (start, end, mangled name)."""
        for wanted in (SHT_SYMTAB, SHT_DYNSYM):
            found = []
            for kind, offset, size, link in self.sections:
                if kind != wanted:
                    continue
                strings = self.sections[link][1]
                for name, info, _, _, value, length in struct.iter_unpack(
                        "<IBBHQQ", self.data[offset:offset + size // 24 * 24]):
                    if info & 15 in (STT_FUNC, STT_GNU_IFUNC) and value and length:
                        end = self.data.index(b"\0", strings + name)
                        found.append((value, value + length,
                                      self.data[strings + name:end].decode("utf-8", "replace")))
            if found:
                return sorted(found)
        return []


def demangle(names):
    tool = next(filter(None, map(shutil.which, ("c++filt", "llvm-cxxfilt"))), None)
    if tool is None or not names:
        if names:
            print("no c++filt or llvm-cxxfilt: names stay mangled", file=sys.stderr)
        return names
    output = subprocess.run([tool], input="\n".join(names) + "\n", capture_output=True, text=True,
                            check=True).stdout.splitlines()
    return output if len(output) == len(names) else names


def modules_of(report):
    """{module name: build id} from the end of the report."""
    lines = report.splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith("=== modules")), None)
    if start is None:
        raise SystemExit("the report lists no modules: it isn't from the Linux sampler")
    return dict(line.rsplit(" ", 1) for line in lines[start + 1:] if " " in line)


def symbol_files(paths):
    """{build id: Elf}, preferring files with a full symbol table."""
    files = {}
    for path in paths:
        for file in sorted(path.rglob("*")) if path.is_dir() else [path]:
            if not file.is_file():
                continue
            with file.open("rb") as opened:
                if opened.read(4) != b"\x7fELF":
                    continue
            try:
                elf = Elf(file.read_bytes())
            except (ValueError, struct.error):
                continue
            full = any(section[0] == SHT_SYMTAB for section in elf.sections)
            if elf.build_id and (full or elf.build_id not in files):
                files[elf.build_id] = elf
    return files


class Names:
    def __init__(self, modules, files, texts):
        self.found = {}
        wanted = collections.defaultdict(set)
        for text in texts:
            for module, offset in OFFSET.findall(text):
                wanted[module].add(int(offset, 16))
        for module, offsets in wanted.items():
            elf = files.get(modules.get(module))
            if elf is None:
                continue
            functions = elf.functions()
            starts = [function[0] for function in functions]
            hits = {}
            for offset in offsets:
                index = bisect.bisect_right(starts, offset) - 1
                if index >= 0 and offset < functions[index][1]:
                    hits[offset] = functions[index][2]
            ordered = sorted(set(hits.values()))
            # The same cut as the sampler's own names.
            plain = {name: full[:160] for name, full in zip(ordered, demangle(ordered))}
            for offset, name in hits.items():
                self.found[module, offset] = plain[name]
        self.missing = sorted(module for module in wanted
                              if module in modules and modules[module] not in files)

    def replace(self, text):
        return OFFSET.sub(
            lambda match: self.found.get((match[1], int(match[2], 16)), match[0]), text)


def name_report(report, names):
    result = []
    for line in report.splitlines():
        # "  12 module+0x1234 name": the offset is the exact instruction, for a line lookup.
        instruction = re.match(r"( *\d+ [^\s;]+\+0x[0-9a-f]+ )(.*)", line)
        if instruction:
            result.append(instruction[1] + names.replace(instruction[2]))
        else:
            result.append(names.replace(line))
    return "\n".join(result) + "\n"


def name_folded(folded, names):
    """Renamed stacks; those that became the same are added up."""
    counts = collections.Counter()
    for line in folded.splitlines():
        stack, count = line.rsplit(" ", 1)
        counts[";".join(names.replace(frame) for frame in stack.split(";"))] += int(count)
    return "".join(f"{stack} {count}\n" for stack, count in sorted(counts.items()))


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("report", type=pathlib.Path)
    parser.add_argument("symbols", type=pathlib.Path, nargs="+")
    args = parser.parse_args()
    report = args.report.read_text(encoding="utf-8", errors="replace")
    folded_path = pathlib.Path(f"{args.report}.folded")
    folded = folded_path.read_text(encoding="utf-8", errors="replace") if folded_path.exists() else ""
    modules = modules_of(report)
    names = Names(modules, symbol_files(args.symbols), [report, folded])
    for module in names.missing:
        print(f"no symbols for {module} (build id {modules[module]})", file=sys.stderr)
    if not names.found:
        raise SystemExit("nothing named: these aren't the symbols of the build in the report")
    pathlib.Path(f"{args.report}.named").write_text(name_report(report, names), encoding="utf-8")
    pathlib.Path(f"{args.report}.named.folded").write_text(name_folded(folded, names),
                                                           encoding="utf-8")
    print(f"{len(names.found)} addresses named in {args.report}.named and .named.folded")


if __name__ == "__main__":
    main()
