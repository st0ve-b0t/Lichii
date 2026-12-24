#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later
"""Make the Japanese, Chinese and Korean characters of the built-in shared fonts.

Usage: make_shared_fonts.py [src/core/file_sys/system_archive/data]

Without firmware, games get these in place of the console's shared fonts. The Regular weight of
Noto Sans JP, SC, TC and KR is cut down to the characters of the script's legacy character set and
converted to TrueType outlines, the only kind the SDK's font engine loads. Hinting and layout tables
are left out: games size the engine's work memory for the console's own fonts.

All the built-in fonts together have to stay under 0x10ac658 bytes, what the console's own take on
firmware 2.2 (the font tests check it), so curves may be off by TOLERANCE units of 1000 to save space.

noto_sans_jp.ttf holds only what font_standard.cpp lacks, at its 2048 units per em: the standard font
is the two merged when it is made, so its Latin text and button icons stay as they are.

Based on ScarletNX's tools/subset_fonts.py (https://github.com/scarletnx/ScarletNX, GPL-3.0-or-later)
and the character sets of nxnative's dm/tools/make_shared_fonts.py
(https://github.com/seedds/nxnative, MIT). Needs fontTools and network access; the build does not
run it.
"""
import hashlib
import re
import sys
import urllib.request
from io import BytesIO
from pathlib import Path

from fontTools.fontBuilder import FontBuilder
from fontTools.pens.boundsPen import ControlBoundsPen
from fontTools.pens.cu2quPen import Cu2QuPen
from fontTools.pens.transformPen import TransformPen
from fontTools.pens.ttGlyphPen import TTGlyphPen
from fontTools.ttLib import TTFont

SOURCE = ('https://raw.githubusercontent.com/notofonts/noto-cjk/'
          'f8d157532fbfaeda587e826d4cd5b21a49186f7c/Sans/SubsetOTF/{0}/NotoSans{0}-Regular.otf')
SHA256 = {
    'jp': 'dff723ba59d57d136764a04b9b2d03205544f7cd785a711442d6d2d085ac5073',
    'sc': 'faa6c9df652116dde789d351359f3d7e5d2285a2b2a1f04a2d7244df706d5ea9',
    'tc': '5bab0cb3c1cf89dde07c4a95a4054b195afbcfe784d69d75c340780712237537',
    'kr': '69975a0ac8472717870aefeab0a4d52739308d90856b9955313b2ad5e0148d68',
}
TOLERANCE = 2
CREATED = 3850070400  # 2026-01-01, in seconds since 1904, so that the files come out the same


def span(*ranges):
    return {c for first, last in ranges for c in range(first, last + 1)}


def legacy(codec):
    """Every character the two-byte codes of a legacy character set decode to."""
    found = set()
    for lead in range(0x81, 0xff):
        for trail in range(0x40, 0xff):
            try:
                text = bytes([lead, trail]).decode(codec)
            except UnicodeDecodeError:
                continue
            if len(text) == 1 and not 0xe000 <= ord(text) <= 0xf8ff:
                found.add(ord(text))
    return found


# Latin, Greek, Cyrillic, punctuation, kana and full-width forms, so that every type can draw mixed text.
COMMON = span((0x20, 0x7e), (0xa0, 0x24f), (0x370, 0x4ff), (0x1ea0, 0x1eff), (0x2000, 0x206f),
              (0x20a0, 0x20cf), (0x2100, 0x214f), (0x2190, 0x21ff), (0x3000, 0x30ff), (0xff00, 0xffef))
FONTS = {
    'jp': ('Lichii Shared Japanese', COMMON | span((0x2200, 0x27bf), (0x31f0, 0x31ff)) | legacy('cp932')),
    'sc': ('Lichii Shared Simplified Chinese', COMMON | legacy('gbk')),
    'tc': ('Lichii Shared Traditional Chinese', COMMON | legacy('big5')),
    'kr': ('Lichii Shared Korean', COMMON | span((0x3130, 0x318f), (0xac00, 0xd7a3)) | legacy('euc_kr')),
}


def standard_font(data_dir):
    text = (data_dir / 'font_standard.cpp').read_text()
    body = text[text.index('{{') + 2:text.index('}};')]
    return TTFont(BytesIO(bytes(int(b, 16) for b in re.findall(r'0x([0-9a-fA-F]{2})', body))))


def download(script):
    data = urllib.request.urlopen(SOURCE.format(script.upper())).read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256[script]:
        sys.exit(f'{script}: unexpected source font {digest}')
    return TTFont(BytesIO(data))


def make(source, family, characters, units_per_em, box=None):
    cmap = source.getBestCmap()
    outlines = source.getGlyphSet()
    scale = units_per_em / source['head'].unitsPerEm
    order, mapping, glyphs, advances = ['.notdef'], {}, {}, {}

    def fits(source_name):
        pen = ControlBoundsPen(None)
        outlines[source_name].draw(TransformPen(pen, (scale, 0, 0, scale, 0, 0)))
        if not box or not pen.bounds:
            return True
        return all(low <= value <= high for value, low, high in zip(pen.bounds, box[:2] * 2, box[2:] * 2))

    def add(name, source_name):
        pen = TTGlyphPen(None)
        quadratic = Cu2QuPen(pen, TOLERANCE * scale, reverse_direction=True)
        outlines[source_name].draw(TransformPen(quadratic, (scale, 0, 0, scale, 0, 0)))
        glyphs[name] = pen.glyph(dropImpliedOnCurves=True)
        advances[name] = round(outlines[source_name].width * scale)

    add('.notdef', '.notdef')
    names = {}
    for character in sorted(characters & cmap.keys()):
        source_name = cmap[character]
        if not fits(source_name):
            continue
        if source_name not in names:
            names[source_name] = f'g{len(order)}'
            order.append(names[source_name])
            add(names[source_name], source_name)
        mapping[character] = names[source_name]

    font = FontBuilder(units_per_em, isTTF=True)
    font.font.recalcTimestamp = False
    font.updateHead(created=CREATED, modified=CREATED, fontRevision=1.0)
    font.setupGlyphOrder(order)
    font.setupCharacterMap(mapping)
    font.setupGlyf(glyphs)
    glyf = font.font['glyf']
    font.setupHorizontalMetrics({name: (advances[name], getattr(glyf[name], 'xMin', 0)) for name in order})
    # The console's fonts have the same line: 0.88 em up, 0.12 em down, no gap.
    ascent, descent = round(0.88 * units_per_em), -round(0.12 * units_per_em)
    font.setupHorizontalHeader(ascent=ascent, descent=descent, lineGap=0)
    font.setupOS2(sTypoAscender=ascent, sTypoDescender=descent, sTypoLineGap=0,
                  usWinAscent=round(1.16 * units_per_em), usWinDescent=round(0.288 * units_per_em),
                  usWeightClass=400, fsType=0)
    font.setupPost(keepGlyphNames=False)
    font.setupNameTable({
        'copyright': source['name'].getDebugName(0),
        'familyName': family,
        'styleName': 'Regular',
        'uniqueFontIdentifier': f'{family} 1.0',
        'fullName': family,
        'version': 'Version 1.0; from ' + source['name'].getDebugName(5),
        'psName': family.replace(' ', ''),
        'licenseDescription': source['name'].getDebugName(13),
        'licenseInfoURL': source['name'].getDebugName(14),
    }, mac=False)
    out = BytesIO()
    font.save(out)
    return out.getvalue(), len(mapping)


def main(data_dir):
    standard = standard_font(data_dir)
    total = 0
    for script, (family, characters) in FONTS.items():
        units_per_em, box = 1000, None
        if script == 'jp':
            characters = characters - standard.getBestCmap().keys()
            head = standard['head']
            units_per_em = head.unitsPerEm
            box = (head.xMin, head.yMin, head.xMax, head.yMax)  # the merged font keeps it
        data, count = make(download(script), family, characters, units_per_em, box)
        (data_dir / f'noto_sans_{script}.ttf').write_bytes(data)
        total += len(data)
        print(f'noto_sans_{script}.ttf: {count} characters, {len(data)} bytes')
    print(f'total {total:#x} bytes')


if __name__ == '__main__':
    main(Path(sys.argv[1] if len(sys.argv) > 1 else 'src/core/file_sys/system_archive/data'))
