// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <span>

#include "common/common_types.h"

// The noto_sans_*.ttf files made by tools/nx2/make_shared_fonts.py. Android builds embed them, others
// read them from the fonts folder of the installation. Empty if the file is missing.
namespace FileSys::SystemArchive::SharedFontData {

/// Only the characters FONT_STANDARD lacks, to be merged into it.
std::span<const u8> NotoSansJP();
std::span<const u8> NotoSansSC();
std::span<const u8> NotoSansTC();
std::span<const u8> NotoSansKR();

} // namespace FileSys::SystemArchive::SharedFontData
