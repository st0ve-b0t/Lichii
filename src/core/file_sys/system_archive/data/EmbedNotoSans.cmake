# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

# Writes the font FONT as the source file OUT, which defines NotoSans<SCRIPT>() of noto_sans_cjk.h.
# The bytes go in as 64-bit little-endian words: compilers take those much faster than single bytes.

file(READ "${FONT}" data HEX)
string(LENGTH "${data}" digits)
math(EXPR size "${digits} / 2")
math(EXPR rest "${digits} % 16")
if (rest)
    math(EXPR padding "16 - ${rest}")
    string(REPEAT "0" ${padding} zeros)
    string(APPEND data "${zeros}")
endif()
set(byte "([0-9a-f][0-9a-f])")
string(REGEX REPLACE "${byte}${byte}${byte}${byte}${byte}${byte}${byte}${byte}"
    "0x\\8\\7\\6\\5\\4\\3\\2\\1,\n" data "${data}")

file(WRITE "${OUT}" "#include \"core/file_sys/system_archive/data/noto_sans_cjk.h\"

namespace FileSys::SystemArchive::SharedFontData {

static constexpr u64 DATA[] = {
${data}};

std::span<const u8> NotoSans${SCRIPT}() {
    return {reinterpret_cast<const u8*>(DATA), ${size}};
}

} // namespace FileSys::SystemArchive::SharedFontData
")
