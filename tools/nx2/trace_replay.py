#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later
"""Replays GPU traces (docs/nx2/gpu-trace.md) and compares their frames.

  trace_replay.py replay --cli <eden-cli> <trace> --out <dir>
  trace_replay.py compare --base <eden-cli> --head <eden-cli> <trace> --out <dir>
  trace_replay.py check --cli <eden-cli> --corpus tests/gpu_traces/corpus.json [--traces <dir>]
  trace_replay.py bench --cli <eden-cli or AppImage> <trace> --out <dir> --variant <name>:A=1,B=0
  trace_replay.py same --cli <eden-cli or AppImage> <trace> --out <dir> --variant <name>:A=1,B=0

compare replays one trace on two builds and writes <out>/index.html with the frames side by
side and, per frame, the hashes, the largest channel difference, the mean difference and PSNR.
check replays every corpus trace it can find and compares the frame hashes with the expected
ones for the replaying device class; it exits 1 on a mismatch.
bench times a trace recorded in guest order with and without switches (environment variables;
EDEN_NX2_ may be left out), in turns and in new processes, until the rounds or the minutes are
over, and prints how the frame time and the threads' times differ. same replays a trace with and
without the switches, drained and with the CPU running ahead, and compares the frames with each other
and with the picture the game showed; it exits 1 if anything differs or failed, 3 if a switch did
nothing. Neither needs a player.
"""

import argparse
import hashlib
import html
import json
import math
import os
import shutil
import struct
import statistics
import subprocess
import sys
import tempfile
import time
import zlib
from pathlib import Path


def replay(cli, trace, out, extra=(), environment=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    command = [str(cli), "--replay", str(trace), "--out", str(out), *extra]
    env = {**os.environ, **environment} if environment else None
    result = subprocess.run(command, capture_output=True, text=True, errors="replace", env=env)
    if result.returncode != 0:
        tail = "\n".join(result.stderr.splitlines()[-20:])
        raise RuntimeError(f"{' '.join(command)} failed ({result.returncode}):\n{tail}")
    return json.loads((out / "frames.json").read_text())


def device_class(renderer):
    """The expected-hash key for a replay's renderer string."""
    name = renderer.lower()
    if "llvmpipe" in name or "lavapipe" in name:
        return "lavapipe"
    return name.split()[0] if name else "unknown"


def read_png(path):
    """Decodes an 8-bit RGBA or RGB PNG (what eden-cli writes) to (width, height, rgba bytes)."""
    data = Path(path).read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"{path} is not a PNG")
    offset = 8
    idat = b""
    width = height = channels = 0
    while offset < len(data):
        length, kind = struct.unpack(">I4s", data[offset:offset + 8])
        body = data[offset + 8:offset + 8 + length]
        offset += 12 + length
        if kind == b"IHDR":
            width, height, depth, color, _, _, interlace = struct.unpack(">IIBBBBB", body)
            if depth != 8 or color not in (2, 6) or interlace != 0:
                raise ValueError(f"{path}: only 8-bit RGB(A), non-interlaced PNGs are read")
            channels = 4 if color == 6 else 3
        elif kind == b"IDAT":
            idat += body
        elif kind == b"IEND":
            break
    raw = zlib.decompress(idat)
    stride = width * channels
    rows = []
    previous = bytearray(stride)
    position = 0
    for _ in range(height):
        kind = raw[position]
        line = bytearray(raw[position + 1:position + 1 + stride])
        position += 1 + stride
        for i in range(stride):
            left = line[i - channels] if i >= channels else 0
            up = previous[i]
            corner = previous[i - channels] if i >= channels else 0
            if kind == 1:
                line[i] = (line[i] + left) & 0xFF
            elif kind == 2:
                line[i] = (line[i] + up) & 0xFF
            elif kind == 3:
                line[i] = (line[i] + ((left + up) >> 1)) & 0xFF
            elif kind == 4:
                p = left + up - corner
                pa, pb, pc = abs(p - left), abs(p - up), abs(p - corner)
                predictor = left if pa <= pb and pa <= pc else up if pb <= pc else corner
                line[i] = (line[i] + predictor) & 0xFF
        rows.append(bytes(line))
        previous = line
    pixels = b"".join(rows)
    if channels == 3:
        pixels = b"".join(pixels[i:i + 3] + b"\xff" for i in range(0, len(pixels), 3))
    return width, height, pixels


def difference(a, b):
    """Largest channel difference, mean difference and PSNR (inf when equal) of two images."""
    if a[0] != b[0] or a[1] != b[1]:
        return {"size_differs": True}
    largest = 0
    total = 0
    squares = 0
    for x, y in zip(a[2], b[2]):
        d = abs(x - y)
        largest = max(largest, d)
        total += d
        squares += d * d
    count = len(a[2]) or 1
    mse = squares / count
    psnr = math.inf if mse == 0 else 10 * math.log10(255 * 255 / mse)
    return {"max": largest, "mean": total / count, "psnr": psnr}


def compare_runs(base_dir, base, head_dir, head, detailed=math.inf):
    """One row per frame. How much they differ (seconds a frame) for the first `detailed` that do,
    saying so when that is limited."""
    rows = []
    base_frames = {frame["index"]: frame for frame in base["frames"]}
    head_frames = {frame["index"]: frame for frame in head["frames"]}
    for index in sorted(set(base_frames) | set(head_frames)):
        row = {"index": index, "base": base_frames.get(index), "head": head_frames.get(index)}
        if row["base"] and row["head"]:
            row["equal"] = row["base"]["hash"] == row["head"]["hash"]
            if not row["equal"] and detailed > 0:
                detailed -= 1
                if detailed != math.inf:
                    print(f"  frame {index} differs, measuring by how much ...", flush=True)
                row["difference"] = difference(read_png(Path(base_dir) / row["base"]["file"]),
                                               read_png(Path(head_dir) / row["head"]["file"]))
        else:
            row["equal"] = False
        rows.append(row)
    return rows


def write_html(out, rows, base_label, head_label):
    lines = ["<!doctype html><meta charset=utf-8><title>GPU trace comparison</title>",
             "<style>body{font:14px sans-serif}td{padding:4px;vertical-align:top}"
             "img{max-width:640px;image-rendering:pixelated}.bad{background:#fdd}</style>",
             f"<p>base: {html.escape(base_label)}<br>head: {html.escape(head_label)}</p><table>"]
    for row in rows:
        cls = "" if row["equal"] else " class=bad"
        cells = []
        for side in ("base", "head"):
            frame = row[side]
            cells.append(f"<td><img src='{side}/{frame['file']}'><br>{frame['hash']}</td>"
                         if frame else "<td>missing</td>")
        note = "identical" if row["equal"] else html.escape(json.dumps(row.get("difference", {})))
        lines.append(f"<tr{cls}><td>{row['index']}</td>{''.join(cells)}<td>{note}</td></tr>")
    lines.append("</table>")
    (Path(out) / "index.html").write_text("\n".join(lines))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for block in iter(lambda: file.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def check(cli, corpus_path, traces_dir, out, require):
    corpus = json.loads(Path(corpus_path).read_text())
    failures = 0
    for entry in corpus["traces"]:
        trace_id = entry["id"]
        work = Path(out) / trace_id
        work.mkdir(parents=True, exist_ok=True)
        if entry.get("source") == "generated":
            trace = work / "trace.lxtrace"
            generator = entry.get("generator", "--gpu-trace-sample")
            subprocess.run([str(cli), generator, str(trace)], check=True)
        else:
            trace = Path(traces_dir or ".") / entry["file"]
            if not trace.exists():
                print(f"{trace_id}: skipped, {trace} is not here")
                failures += 1 if require else 0
                continue
            if entry.get("sha256") and sha256(trace) != entry["sha256"]:
                print(f"{trace_id}: FAIL, {trace} does not match the corpus sha256")
                failures += 1
                continue
        start = entry.get("roundtrip_from")
        extra = [] if start is None else ["--record", str(work / "recorded.lxtrace"),
                                          "--record-from", str(start)]
        environment = entry.get("environment")
        arguments = entry.get("arguments", [])
        result = replay(cli, trace, work / "frames", [*extra, *arguments], environment)
        device = device_class(result.get("renderer", ""))
        if start is not None:
            again = replay(cli, work / "recorded.lxtrace", work / "recorded", arguments,
                           environment)
            tail = [frame["hash"] for frame in result["frames"]][start:]
            if [frame["hash"] for frame in again["frames"]] != tail:
                print(f"{trace_id}: FAIL, the trace recorded from present {start} replays to "
                      f"other frames")
                failures += 1
                continue
            print(f"{trace_id}: recorded from present {start}, {len(tail)} frames replay the same")
        expected = entry.get("expected", {}).get(device)
        hashes = [frame["hash"] for frame in result["frames"]]
        if expected is None:
            print(f"{trace_id}: no expected frames for {device}; got {json.dumps(hashes)}")
            continue
        if hashes != expected:
            print(f"{trace_id}: FAIL on {device}")
            for index, (got, want) in enumerate(zip(hashes, expected)):
                if got != want:
                    print(f"  frame {index}: {got}, expected {want}")
            if len(hashes) != len(expected):
                print(f"  {len(hashes)} frames, expected {len(expected)}")
            failures += 1
        else:
            print(f"{trace_id}: {len(hashes)} frames match on {device}")
    return failures


BASELINE = "off"
# The threads whose time bench lists first.
GPU_THREADS = ("GPU", "GPUBack", "GPURender", "VulkanWorker")


def find_cli(path, out):
    """eden-cli itself, or the one inside an AppImage, unpacked to <out>/app once."""
    path = Path(path).resolve()
    if path.suffix != ".AppImage":
        return path
    app = Path(out).resolve() / "app"
    stamp = app / "from.txt"
    source = f"{path} {path.stat().st_size} {path.stat().st_mtime_ns}"
    if not stamp.exists() or stamp.read_text() != source:
        shutil.rmtree(app, ignore_errors=True)
        app.mkdir(parents=True)
        path.chmod(path.stat().st_mode | 0o100)
        subprocess.run([str(path), "--appimage-extract"], cwd=app, check=True,
                       stdout=subprocess.DEVNULL)
        stamp.write_text(source)
    return app / "squashfs-root" / "usr" / "bin" / "eden-cli"


def parse_variant(text):
    """<name>:A=1,B=0 (or A=1,B=0, named after itself) to (name, environment)."""
    name, colon, switches = text.partition(":")
    if not colon:
        switches = name
    environment = {}
    for switch in filter(None, switches.split(",")):
        key, equals, value = switch.partition("=")
        if not key.startswith(("EDEN_", "RADV_", "MESA_")):
            key = "EDEN_NX2_" + key
        environment[key] = value if equals else "1"
    if not environment or name == BASELINE:
        raise argparse.ArgumentTypeError(f"{text!r} is not <name>:<switch>=<value>,...")
    return name, environment


def own_environment(out, switches):
    """This environment without its switches, with data folders of the bench's own: neither the
    player's settings nor their caches and logs are touched."""
    home = Path(out).resolve() / "home"
    environment = {key: value for key, value in os.environ.items() if not key.startswith("EDEN_")}
    for key, folder in (("XDG_DATA_HOME", "data"), ("XDG_CONFIG_HOME", "config"),
                        ("XDG_CACHE_HOME", "cache")):
        (home / folder).mkdir(parents=True, exist_ok=True)
        environment[key] = str(home / folder)
    environment.update(switches)
    return environment


def run_cli(command, environment, seconds):
    """Runs it with exactly this environment, in the data folder: a "user" folder in the current
    one would be taken for a portable installation. Returns whether it worked and its last lines."""
    try:
        result = subprocess.run(command, capture_output=True, text=True, errors="replace",
                                env=environment, timeout=seconds,
                                cwd=environment.get("XDG_DATA_HOME"))
    except subprocess.TimeoutExpired:
        return False, f"no end after {seconds} s"
    return result.returncode == 0, "\n".join(result.stderr.splitlines()[-5:])


def unknown_switches(cli, variants):
    """The EDEN_ switches of the variants whose names are nowhere in the program: typing errors."""
    program = Path(cli).read_bytes()
    return sorted({key for _, switches in variants for key in switches
                   if key.startswith("EDEN_") and key.encode() not in program})


def acted(switches, counted):
    """Whether a variant's switches did something, from a replay's own counts: True, False, or None
    if none of them is counted. Also says so in words."""
    counts = {key: counted.get(key) for key, value in switches.items() if value != "0"}
    words = ", ".join(f"{key.removeprefix('EDEN_NX2_')} "
                      f"{'not counted' if count is None else f'acted {count} times'}"
                      for key, count in counts.items())
    known = [count for count in counts.values() if count is not None]
    return (any(known) if known else None), words or "nothing switched on"


def run_time(bench):
    """One launch's frame time: the mean without the slowest and fastest twentieth."""
    ms = sorted(bench["frame_ms"])
    cut = len(ms) // 20
    return statistics.fmean(ms[cut:len(ms) - cut])


# 97.5% quantiles of Student's t for 1 to 30 degrees of freedom.
T_975 = (12.71, 4.30, 3.18, 2.78, 2.57, 2.45, 2.36, 2.31, 2.26, 2.23, 2.20, 2.18, 2.16, 2.14, 2.13,
         2.12, 2.11, 2.10, 2.09, 2.09, 2.08, 2.07, 2.07, 2.06, 2.06, 2.06, 2.05, 2.05, 2.05, 2.04)


def interval(differences):
    """Mean and half width of the 95% interval of paired differences (inf with fewer than two)."""
    mean = statistics.fmean(differences)
    count = len(differences)
    if count < 2:
        return mean, math.inf
    t = T_975[count - 2] if count - 2 < len(T_975) else 1.96
    return mean, t * statistics.stdev(differences) / math.sqrt(count)


# Farther than this from the game's own frame time, a replay doesn't wait where the game does.
LIKE_THE_GAME = 0.15
CANNOT_JUDGE = """A replay can't judge: where threads run (pinning, the game's own threads aren't there), how they
fight for cores with the game, and anything about the way to the screen (presentation, vsync,
frame pacing). Confirm a gain in the game."""


def bench_report(rounds, variants, game_ms=0.0):
    """The table of bench. `rounds` holds per round a dict of the bench results by variant name;
    each variant is compared with the baseline of its own round. `game_ms` is the game's own frame
    time, 0 if unknown."""
    lines = []
    baseline = [run_time(each[BASELINE]) for each in rounds if BASELINE in each]
    if not baseline:
        return "no baseline run worked"
    off = statistics.fmean(baseline)
    if game_ms <= 0:
        lines.append("WARNING: the game's own frame time is unknown (--game-ms), so nothing says "
                     "whether the frame times below are the game's. Count only the threads' times.")
    elif abs(off / game_ms - 1) > LIKE_THE_GAME:
        lines.append(f"WARNING: a frame took {game_ms:.2f} ms in the game and takes {off:.2f} ms here "
                     f"({off / game_ms - 1:+.0%}). This replay doesn't wait like the game: DON'T use "
                     f"FASTER and SLOWER below, only the threads' times on a core.")
    else:
        lines.append(f"A frame took {game_ms:.2f} ms in the game and takes {off:.2f} ms here "
                     f"({off / game_ms - 1:+.0%}): close enough to compare.")
    lines.append(f"{BASELINE}: {statistics.fmean(baseline):.3f} ms a frame, {len(baseline)} runs, "
                 f"from {min(baseline):.3f} to {max(baseline):.3f}")
    for name, switches in variants:
        pairs = [each for each in rounds if BASELINE in each and name in each]
        if not pairs:
            lines.append(f"{name}: no run worked")
            continue
        mean, half = interval([run_time(each[name]) - run_time(each[BASELINE]) for each in pairs])
        verdict = "not clear"
        if mean + half < 0:
            verdict = "FASTER"
        elif mean - half > 0:
            verdict = "SLOWER"
        lines.append(f"{name}: {mean:+.3f} ms a frame ({mean - half:+.3f} to {mean + half:+.3f}, "
                     f"{len(pairs)} pairs): {verdict}")
        did, words = acted(switches, pairs[-1][name].get("switches", {}))
        if did is False:
            lines.append(f"    IT DID NOTHING in this scene: {words}")
        else:
            lines.append(f"    {words}")
        threads = {thread for each in pairs for side in (name, BASELINE)
                   for thread in each[side].get("threads", {})}
        rows = []
        for thread in threads:
            def cpu(side, each, thread=thread):
                return each[side].get("threads", {}).get(thread, {}).get("cpu_ms", 0.0)
            change, spread = interval([cpu(name, each) - cpu(BASELINE, each) for each in pairs])
            before = statistics.fmean(cpu(BASELINE, each) for each in pairs)
            if thread in GPU_THREADS or (abs(change) > spread and abs(change) >= 0.05):
                order = GPU_THREADS.index(thread) if thread in GPU_THREADS else len(GPU_THREADS)
                rows.append((order, thread, before, change, spread))
        for _, thread, before, change, spread in sorted(rows):
            lines.append(f"    {thread}: {before:.2f} ms on a core, {change:+.3f} "
                         f"(+/- {spread:.3f})")
    lines.append(CANNOT_JUDGE)
    return "\n".join(lines)


def prepare(args):
    """The program to run, or None after saying why not."""
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cli = find_cli(args.cli, out)
    unknown = unknown_switches(cli, args.variant)
    if unknown:
        print(f"FAILED: this build has no {', '.join(unknown)}")
        return None
    return cli


def bench(args):
    out = Path(args.out)
    cli = prepare(args)
    if cli is None:
        return 1
    variants = [(BASELINE, {}), *args.variant]
    rounds = []
    end = time.monotonic() + args.minutes * 60 if args.minutes else math.inf
    failures = 0
    game_ms = args.game_ms

    def report():
        text = bench_report(rounds, args.variant, game_ms)
        for name, content in (("bench.txt", text + "\n"), ("bench.json", json.dumps(rounds))):
            part = out / (name + ".part")
            part.write_text(content)
            part.replace(out / name)
        return text

    interrupted = False
    try:
        # The first launch builds the pipelines for the caches and isn't counted.
        for number in range(args.rounds + 1):
            if rounds and time.monotonic() > end:
                break
            results = {}
            if number != 0:
                rounds.append(results)
            turn = number % len(variants)
            for name, switches in variants[turn:] + variants[:turn]:
                if number == 0 and name != BASELINE:
                    continue
                work = out / "run"
                shutil.rmtree(work, ignore_errors=True)
                work.mkdir(parents=True)
                command = [str(cli), "--replay", str(Path(args.trace).resolve()), "--out", str(work),
                           "--bench", "--pace", args.pace, "--warmup", str(args.warmup), *args.extra]
                worked, tail = run_cli(command, own_environment(out, switches), args.timeout)
                summary = json.loads((work / "frames.json").read_text()) if worked else {}
                result = summary.get("bench", {})
                label = "caches" if number == 0 else f"round {number}"
                if "mean_ms" not in result:
                    failures += 1
                    print(f"{label} {name}: FAILED: {tail}", flush=True)
                    continue
                if result.get("timeouts"):
                    print(f"{label} {name}: FAILED: {result['timeouts']} waits of the guest were "
                          f"never met, not counted", flush=True)
                    failures += 1
                    continue
                print(f"{label} {name}: {run_time(result):.3f} ms a frame", flush=True)
                result["switches"] = summary.get("switches", {})
                game_ms = game_ms or summary.get("game_frame_ms", 0.0)
                results[name] = result
            if number == 0 and not results:
                return 1
            if rounds:
                report()
    except KeyboardInterrupt:
        interrupted = True
        print("\nstopped: this is what was measured until now")
    print(report())
    if failures:
        print(f"{failures} launches FAILED")
    worked = any(BASELINE in each and len(each) > 1 for each in rounds)
    return 1 if failures or not worked else 130 if interrupted else 0


def remove_pictures(folder):
    for picture in Path(folder).glob("*.png"):
        picture.unlink()


def check_game(result):
    """Compares the picture the emulator showed while it recorded with the replay's best frame.
    Returns whether they are the same scene."""
    game = result.get("game")
    if not game or "psnr" not in game:
        print("game: NOT CHECKED: the recording has no picture of the game within these frames")
        return False
    good = game["psnr"] >= 40
    exact = "exactly " if game["max"] == 0 else ""
    print(f"game: frame {game['frame']} of the replay is {exact}the picture the game showed at "
          f"{game['present']}" if good else
          f"game: FAILED: no frame of the replay looks like the picture the game showed at "
          f"{game['present']}, the closest is {game['frame']}",
          f"({game['psnr']:.1f} dB, 40 or more is good, 100 is equal)")
    return good


def same(args):
    out = Path(args.out)
    # For bench: the pace and the recording it was found for. Only a check that passed leaves one.
    usable = out / "pace.txt"
    usable.unlink(missing_ok=True)
    cli = prepare(args)
    if cli is None:
        return 1
    problems = []
    idle = []
    base = None

    def run(name, switches, pace):
        """Compares a replay's pictures with the first one's. None if it failed."""
        nonlocal base
        work = out / f"{pace}-{name}"
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        command = [str(cli), "--replay", str(Path(args.trace).resolve()), "--out", str(work),
                   "--pace", pace, "--frames", str(args.frames), *args.extra]
        print(f"{pace} {name}: replaying ...", flush=True)
        worked, tail = run_cli(command, own_environment(out, switches), args.timeout)
        result = json.loads((work / "frames.json").read_text()) if worked else {}
        if not result.get("frames"):
            print(f"{pace} {name}: FAILED: {tail if not worked else 'it has no frames'}")
            problems.append(f"{pace} {name}")
            return None
        if base is None:
            base = (work, result)
            print(f"{pace} {name}: {len(result['frames'])} frames")
            return result, []
        rows = compare_runs(base[0], base[1], work, result, detailed=3)
        bad = [row for row in rows if not row["equal"]]
        did, words = acted(switches, result.get("switches", {}))
        print(f"{pace} {name}: {len(rows)} frames, {len(bad)} differ" +
              (f" ({words})" if switches else "") +
              "".join(f"\n  frame {row['index']}: {row['difference']}"
                      for row in bad if "difference" in row), flush=True)
        if switches and did is False:
            print(f"  NOT TESTED: {name} did nothing in these frames")
            idle.append(f"{pace} {name}")
        if not args.keep:
            remove_pictures(work)
        return result, bad

    try:
        first = run(BASELINE, {}, "ordered")
        if first is None:
            return 1
        again = run(BASELINE + "-again", {}, "ordered")
        if again is None or again[1]:
            print("FAILED: two replays without switches differ, so nothing can be told")
            return 2
        if first[0].get("game_frame_ms"):
            print(f"game: a frame took {first[0]['game_frame_ms']:.2f} ms before the recording")
        paces = ["ordered"]
        if args.pace == "ordered":
            pass
        elif args.pace:
            paces.append(args.pace)
        else:
            like_the_game = check_game(first[0])
            if not like_the_game:
                problems.append("the game's picture")
            # As in bench the CPU runs ahead: the pictures must not change.
            for pace in ("guest", "strict"):
                overlapping = run(BASELINE, {}, pace)
                if overlapping is not None and not overlapping[1]:
                    paces.append(pace)
                    if like_the_game:
                        usable.write_text(f"{pace} {Path(args.trace).name}\n")
                        print(f"bench can use --pace {pace}")
                    break
            else:
                print("FAILED: the pictures change once the CPU runs ahead of the GPU: this "
                      "recording can't be timed")
                problems.append("overlapping replays")
        for pace in paces:
            for name, switches in args.variant:
                compared = run(name, switches, pace)
                if compared is not None and compared[1]:
                    problems.append(f"{pace} {name}")
    finally:
        if base is not None and not args.keep:
            remove_pictures(base[0])
    if idle:
        print("NOT TESTED, they did nothing: " + ", ".join(idle))
    print("FAILED: " + ", ".join(problems) if problems else
          "THE SAME, as far as tested" if idle else "ALL THE SAME")
    return 1 if problems else 3 if idle else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("replay")
    one.add_argument("--cli", required=True)
    one.add_argument("trace")
    one.add_argument("--out", required=True)
    two = commands.add_parser("compare")
    two.add_argument("--base", required=True)
    two.add_argument("--head", required=True)
    two.add_argument("trace")
    two.add_argument("--out", required=True)
    corpus = commands.add_parser("check")
    corpus.add_argument("--cli", required=True)
    corpus.add_argument("--corpus", required=True)
    corpus.add_argument("--traces", help="directory holding the corpus traces")
    corpus.add_argument("--out", help="work directory (default: a temporary one)")
    corpus.add_argument("--require", action="store_true",
                        help="fail when a corpus trace is missing instead of skipping it")
    for name in ("bench", "same"):
        switches = commands.add_parser(name)
        switches.add_argument("--cli", required=True, help="eden-cli, or an AppImage that holds it")
        switches.add_argument("trace")
        switches.add_argument("--out", required=True)
        switches.add_argument("--variant", action="append", default=[], type=parse_variant,
                              help="<name>:<switch>=<value>,... (may be given again)")
        switches.add_argument("--pace", default="guest" if name == "bench" else None,
                              help=None if name == "bench" else
                              "compare in ordered and this pace (default: guest, or strict if "
                              "guest changes the pictures)")
        switches.add_argument("--timeout", type=float, default=900, help="seconds for a launch")
        switches.add_argument("--extra", nargs=argparse.REMAINDER, default=[],
                              help="everything behind it goes to eden-cli")
        if name == "bench":
            switches.add_argument("--rounds", type=int, default=10)
            switches.add_argument("--minutes", type=float, default=0,
                                  help="no new round after this long")
            switches.add_argument("--warmup", type=int, default=60)
            switches.add_argument("--game-ms", type=float, default=0,
                                  help="the game's own frame time (default: from the recording)")
        else:
            switches.add_argument("--frames", type=int, default=60, help="0 for all")
            switches.add_argument("--keep", action="store_true",
                                  help="keep the pictures (they show the game)")
    args = parser.parse_args()

    if args.command == "bench":
        return bench(args)
    if args.command == "same":
        return same(args)
    if args.command == "replay":
        result = replay(args.cli, args.trace, args.out)
        for frame in result["frames"]:
            print(f"{frame['index']:4} {frame['hash']} {frame['ms']:8.1f} ms")
        return 0
    if args.command == "compare":
        out = Path(args.out)
        base = replay(args.base, args.trace, out / "base")
        head = replay(args.head, args.trace, out / "head")
        rows = compare_runs(out / "base", base, out / "head", head)
        write_html(out, rows, args.base, args.head)
        differing = [row["index"] for row in rows if not row["equal"]]
        print(f"{len(rows)} frames, {len(differing)} differ: {differing}; see {out / 'index.html'}")
        return 1 if differing else 0
    with tempfile.TemporaryDirectory() as temporary:
        failures = check(args.cli, args.corpus, args.traces, args.out or temporary, args.require)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
