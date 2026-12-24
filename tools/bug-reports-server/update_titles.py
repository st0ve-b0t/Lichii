#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Rebuilds titles.tsv, the list of game names the dashboard shows. Run it when new games are out, and read the diff.

    python3 -I update_titles.py [--cache DIRECTORY]

It downloads about 850 MB. --cache keeps the downloads, so a second run is quick. The server never downloads anything.

The first source that names a game wins:
1. titles_manual.tsv
2. The English shops in blawar/titledb (MIT)
3. The games list of seedds/nxnative (MIT), which has Switch 2 games that titledb misses
4. Wikidata (CC0)
5. The other shops in blawar/titledb, with the name in their own language
"""

import argparse
import csv
import io
import json
import pathlib
import re
import urllib.parse
import urllib.request

HERE = pathlib.Path(__file__).resolve().parent
TITLEDB = "https://raw.githubusercontent.com/blawar/titledb/master/"
NXNATIVE = "https://raw.githubusercontent.com/seedds/nxnative/HEAD/"
ENGLISH = ["US.en", "GB.en", "AU.en", "NZ.en"]
OTHERS = ["DE.de", "FR.fr", "ES.es", "JP.ja", "HK.zh", "KR.ko", "CN.zh"]
QUERY = """SELECT ?id ?name WHERE { ?game wdt:P11072 ?id ; rdfs:label ?name . FILTER(LANG(?name) = "en") } ORDER BY ?id ?name"""
WIKIDATA = "https://query.wikidata.org/sparql?" + urllib.parse.urlencode({"query": QUERY})

EDITION = " – Nintendo Switch 2 Edition"
IN_SHOP = re.compile(r"[\s:–—-]*\bNintendo Switch 2 Edition\b")
# An application's low 13 bits are zero. Its updates and DLC differ from it only there.
LOW_BITS = 0x1FFF

HEADER = """\
# Made by update_titles.py. Don't edit it: put corrections in titles_manual.tsv.
# One application per line: its ID, a tab, its name.
#
# Names come from blawar/titledb and seedds/nxnative, under the licence below, and from Wikidata (CC0).
#
"""


def download(url, name, cache):
    path = cache and cache / name
    if path and path.exists():
        return path.read_bytes()
    request = urllib.request.Request(url, headers={"User-Agent": "lichii-titles (https://github.com/zortos293/lichii)", "Accept": "text/csv, */*"})
    with urllib.request.urlopen(request, timeout=300) as answer:
        data = answer.read()
    if path:
        path.write_bytes(data)
    return data


def tidy(name):
    name = re.sub(r"[™®©℠\u200b-\u200f\u202a-\u202e\u2060-\u2069\ufeff]", "", name).replace("’", "'")
    return " ".join(name.split())


def application(text):
    """The ID as a number when it is a game's, else None. DLC and updates are left out: the server finds their game."""
    if not re.fullmatch(r"0[14][0-9A-Fa-f]{14}", text or ""):
        return None
    number = int(text, 16)
    return None if number & LOW_BITS else number


def switch2(number):
    return number & 0x00FFFFFFFFFFFFFF | 0x04 << 56


def read_shop(data):
    """Names of one shop. A game can be sold more than once, also in bundles and special editions, so the oldest product
    names it, or a shorter name that one starts with. A Switch 2 Edition is sold under the ID of the Switch 1 game and
    runs with that ID starting with 04."""
    found = {}
    for product in json.loads(data).values():
        number, name = application(product.get("id")), tidy(product.get("name") or "")
        if number is None or not name:
            continue
        age = (product.get("releaseDate") or 99999999, product.get("nsuId") or 0)
        edition = IN_SHOP.search(name)
        if edition:
            game = name[:edition.start()]
            found.setdefault(switch2(number), []).append((0, age, game + EDITION + name[edition.end():]))
            found.setdefault(number, []).append((1, age, game))
        else:
            found.setdefault(number, []).append((0, age, name))
    titles = {}
    for number, products in found.items():
        oldest = min(products)[2]
        titles[number] = min((name for _, _, name in products if name and f"{oldest} ".startswith(f"{name} ")), key=len, default=oldest)
    return {number: name for number, name in titles.items() if name}


def read_nxnative(data):
    found = {}
    for name, text in re.findall(r"^\| \[(.+?)\]\(([0-9A-F]{16})/README\.md\)", data.decode(), re.M):
        number = int(text, 16)
        if text.startswith("04"):
            number &= ~LOW_BITS
        elif application(text) is None:
            continue
        name = re.sub(r" \(Switch 2\)$", "", tidy(name))
        found[number] = IN_SHOP.sub(EDITION, name)
    return found


def read_wikidata(data):
    found = {}
    for row in csv.DictReader(io.StringIO(data.decode())):
        number, name = application(row["id"].strip()), tidy(row["name"])
        if number is not None and name:
            found.setdefault(number, name)
    return found


def read_list(path):
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    return {int(number, 16): name for number, name in (line.split("\t") for line in lines if line and not line.startswith("#"))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", type=pathlib.Path)
    cache = parser.parse_args().cache
    if cache:
        cache.mkdir(parents=True, exist_ok=True)

    def shops(names):
        return [(name, read_shop(download(f"{TITLEDB}{name}.json", f"{name}.json", cache))) for name in names]

    sources = [("titles_manual.tsv", read_list(HERE / "titles_manual.tsv")), *shops(ENGLISH),
               ("nxnative", read_nxnative(download(NXNATIVE + "dm/games/README.md", "nxnative.md", cache))),
               ("Wikidata", read_wikidata(download(WIKIDATA, "wikidata.csv", cache))), *shops(OTHERS)]
    titles = {}
    for source, names in sources:
        new = {number: name for number, name in names.items() if number not in titles}
        if not names:
            raise SystemExit(f"{source} has no names. Its format may have changed.")
        titles |= new
        print(f"{source}: {len(new)} of {len(names)} names used")

    licences = "\n".join(download(url, name, cache).decode().strip() for url, name in (
        (TITLEDB + "LICENSE", "titledb-licence"), (NXNATIVE + "LICENSE", "nxnative-licence")))
    holders = re.findall(r"^Copyright .+$", licences, re.M)
    terms = licences[licences.index("Permission is hereby granted"):].split("MIT License")[0].strip()
    notice = "\n".join(["MIT License", "", *holders, "", terms])
    path = HERE / "titles.tsv"
    old = read_list(path)
    with path.open("w", encoding="utf-8", newline="\n") as out:
        out.write(HEADER + "".join(f"# {line}".rstrip() + "\n" for line in notice.splitlines()) + "\n")
        out.writelines(f"{number:016X}\t{name}\n" for number, name in sorted(titles.items()))
    print(f"{len(titles)} names. {len(titles.keys() - old.keys())} new, {len(old.keys() - titles.keys())} gone, "
          f"{sum(old[number] != titles[number] for number in old.keys() & titles.keys())} changed")


if __name__ == "__main__":
    main()
