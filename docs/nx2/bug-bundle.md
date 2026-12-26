# Bug-report bundle

A bug bundle is one zip that Lichii writes when the player presses the **Report a Bug** hotkey
(Ctrl+F12 by default) or picks **Help → Report a Bug**. It works while a game runs, is paused, is
stuck or loads, and with no game at all, for a game that never starts. The debug server's
`capture_bundle` method writes the same zip. Lichii takes the screenshot and starts the frame
capture the moment the player asks, then opens a panel with the screenshot and one optional line of
text while the game goes on. A build with a report server sends the zip (see [Sending](#sending));
others save it. The zip goes to `<log dir>/bug-reports/`, named

    lichii-bug-<build>-<program id>-<YYYYMMDD-HHMMSS>.zip

for example `lichii-bug-build-177-0400486024DEC000-20261113-201500.zip`. `<build>` is the release tag
(`build-177`) or, for a build without one, `dev-<short sha>`. The time is the player's local time.
The log gets a `Bug report written: <path>` line.

Each part is collected on its own thread with its own time limit, so one that hangs in a lock or in
the driver does not hold up the others. It is then listed in `bundle.json` under `incomplete`, with
what it had until then in the zip. A game that shows no frame for 15 s gets no frame capture.
A frame capture that holds fewer than 16 draws and dispatches at the next present goes on for up to
four presents that follow new draws, so it can hold the end of one frame and the whole next one. When
no draw comes for 3 s, as in a game that freezes, it ends with what it held at the last present.

The zip stays under a size limit. A saved one stays under 19 MiB, which fits Discord's 20 MB upload
limit for free accounts and GitHub's 25 MB attachment limit. One that is sent stays under 100 MiB,
or the server's own limit when that is lower. Optional parts that don't fit are left out and listed in `bundle.json` under `dropped`. A file too big for the room left does not keep the smaller files
behind it out. Sampled textures are ordered so a capped bundle keeps the inputs that matter: they
are grouped by the pass that sampled them, the groups are taken from the latest pass back, and one
image from every pass is kept before any pass gets a second. A bundle that fits only part of the set
then still carries a sample of each pass, and the passes it keeps in depth are the ones nearest the
present. Textures a compute dispatch sampled have no pass number and come first. The zip holds game
textures and shaders, so it goes privately to
the maintainers, never into a public channel or issue.

A bundle is not anonymous: it has a screenshot, logs, and the names of folders, game files and mods.
[bug-report-privacy.md](bug-report-privacy.md) tells players what a report holds, who sees it and how
to get it deleted. Lichii shows that page from the panel and from **Settings → Diagnostics**, so it
has to stay true when the bundle or the report server changes.
These are taken out of its text files, also from the logs and crash records of earlier sessions:

- the PC's user name, and the folder after `Users` or `home` in any path
- the Web Service and Multiplayer settings, and every setting that holds text the player or the PC
  chose, such as the console's name, paths, addresses and audio devices. `settings.txt` says only
  whether such a setting was changed
- the Lichii user name and the console's name anywhere in a log that lists them
- profile names and what was said in a multiplayer room
- `eden_crash.dmp`: it holds raw memory with user names, so `bundle.json` only says when it was written

If a late graphics pass is missing because the GPU readback reached its 1 GiB cap, set
`EDEN_NX2_FRAME_DUMP_FIRST_PASS` to a nonzero pass index before starting Lichii and capture once
with Ctrl+F12. For example, `220` retains graphics pass 220 and later, their sampled inputs and
the present source. Earlier passes still count, so the pass IDs do not renumber. This mode skips
compute and buffer readbacks, and records the guest texture header as `tic_raw` beside the
backing image's guest format and `native_tiling` flag. It also applies to direct frame dumps.
Remove the setting after the capture; `0` leaves the usual whole-frame mode in place.

Browse a bundle with `python3 -I tools/nx2/bundle_index.py <zip> [--out DIR]`. It unpacks the zip
(refusing absolute paths, `..`, symlinks, more than 20000 entries or more than 2 GiB), writes
`index.html` with the summary and a shaders table, and builds `frame/index.html` with
`frame_dump_index.py`.

## Sending

`LICHII_BUG_REPORT_URL` sets the report server when Lichii is built. It is empty by default: then
nothing is sent, and **Save** writes the zip. With a server, the panel has **Send**, and a link that
saves a smaller zip to share by hand. `release-binaries` sets it for every run started on
Lichii's `nx2`, published or not; other branches and forks keep it empty. An unpublished
build (`Test build 771`) sends its reports as channel `dev`, so the server doesn't take it for a release, and it
sends no [automatic reports](automatic-reports.md). `src/frontend_common/bug_report_upload.h` holds the client. The
server and the upload API are in `tools/bug-reports-server/`.

- Lichii asks the server for its size limit when the panel opens, and never sends anything of the
  report before the player presses **Send**.
- The upload runs on one low-priority thread, in the part size the server gives. A lost part is sent
  again. After a restart or a lost connection, Lichii asks which parts arrived and sends the rest. It
  waits 2 s after a failure, then longer up to 5 minutes, and gives up after a week.
- Each report has its own file in `<Lichii folder>/bug-reports/` with its random key, which is made for
  that report alone and never reused. The key is not in the zip, the log or the window. There is no
  install ID.
- The zip is deleted only after the server confirms the whole file. When it can't be sent, it stays in
  `<log dir>/bug-reports/`.
- **Cancel** stops the upload and asks the server to delete what it has.
- The server gives the report its ID, `LR-XXXX-XXXX`. It is safe to post. The last 50 are in
  **Settings → Diagnostics → Bug reports**, where the player can also delete them.
- Besides the zip, the server gets the description, the build, the OS, the game's title, ID and
  version, the GPU and driver, `state`, and the zip's size and SHA-256.

## What happened to a report

Lichii shows the player what happened to each sent report: received, in progress, should be fixed and in which build, not
fixed yet, closed, or an answer from the maintainers. `src/frontend_common/bug_report_outcome.h` turns the server's
answer into what the player reads, and `OutcomeWatch` in `bug_report_upload.h` asks for it.

- It asks about each report at most once a day, from 20 s after the start, and when the player opens the list. Each
  question has its own connection, in random order and about 40 s apart, so the questions don't show that the reports
  come from one PC. The page above tells the player so.
- **Still happens** opens the problem again on the server. Without a connection it is kept and sent later.
- After an update, a card says once per build which reported problems should be fixed now. In Big Picture it is a window.
  It never shows over a game. The update window names the reports that the update should fix.
- A server that doesn't tell what happened leaves every report at "Sent".

## Files

Parts are added in this order while they fit; those before the screenshot are small.

| Path | What |
|---|---|
| `bundle.json` | Manifest, schema below. Read this first. |
| `README.md` | Short guide for maintainers. |
| `system.json` | OS, CPU, RAM, and the Vulkan device: name, driver, API version, device-local memory, extensions and features. |
| `settings.txt` | Every setting as `[Category] name = value (default: x)`, with `(global: y)` before the default where this game overrides it. A setting left out for privacy reads `(changed, left out)` or `(unchanged)`; its default is the build's own value, never the player's. |
| `mods.json` | Update, DLC, mods and cheats the patch manager reports for the game, with enabled flags. |
| `mod_files.json` | The files of each enabled mod, schema below: names relative to the mod's folder and sizes, never their contents or the folder's place on the PC. Mods built into Lichii have no files and are not listed. `null` when the list wasn't finished in time. |
| `frame_times.json` | The last 10 s of guest presents: fps, percentiles, VSync buckets, stutters, every interval and the longest, with the graphics load and display wait, schema below. |
| `frame_history.json` | Up to the last 5 minutes: frames and the longest frame of each second, oldest first, and every frame over 50 ms with how long ago it was. |
| `activity.json` | What Lichii was doing, read without emulator locks: the last game frame, the loading screen's last step, the GPU queue (submitted and completed ticks, the last 64 submits), the GPU thread's command queue, `working_now` (every thread waiting for the GPU, building a pipeline, presenting or decoding video, and for how long), the last 128 and the slowest 32 pipeline builds, and a counter set for each audio stream and video decoder. |
| `memory.json` | RAM and commit of the process and the PC, and under `gpu` the heaps, budgets and memory types in use. |
| `refused_shaders.json` | While a game runs: the shaders Lichii could not translate since it started, schema below. Their draws and dispatches are skipped. It holds no shader code. |
| `events.txt` | What happened since Lichii started: boots, failed loads, pauses, changed settings and sleep, with times in UTC. |
| `threads-host.txt` | Every named thread (Windows) or every thread (Linux, macOS) of Lichii, looked at three times 0.5 s apart: CPU use and each different call stack. Frames are `module+0xoffset`; resolve them with `tools/nx2/symbolize.py` and the build, platform and build ID in `bundle.json` (see [symbols.md](symbols.md)). A list of the modules with their build IDs follows the stacks. On Linux, frames are return addresses found on the stack, so a few can be left over from earlier calls. |
| `threads-guest.txt` | Every guest thread: priority, core, state, what it waits for (condition variable or arbiter key, lock and its holder, kernel objects) and its call stack. See [What a guest thread waits for](#what-a-guest-thread-waits-for). |
| `stalls.txt` | Nightlies and test builds only: what every thread did during the last stalls. See [Stalls](#stalls). |
| `crashes/<time>.txt` | Earlier sessions that ended in a crash or a lost GPU, at most five: build, game, crash lines and the last 48 KiB of the log. Lichii makes them at its next start and keeps them in `<log dir>/crash-records/`. |
| `screenshot.png` | The presented frame, at most 1080 lines. |
| `frame/manifest.jsonl` | The frame dump manifest (`EDEN_NX2_FRAME_DUMP` with `_SAMPLED`, see [debugging-tools.md](debugging-tools.md)). Previews are JPEGs (`"png": null, "preview": "<name>.jpg"`) of at most 512 pixels a side; stats come from the full-precision data. `.raw.zst` files are not written (`"raw": null`). Sampled textures keep every level of their view, BCn and ASTC decoded for the preview (`"decoded"`). They take at most half the 1 GiB capture budget and none more than 64 MiB, so the passes after them still fit: a mip chain that does not fit loses its finest levels first (`"levels_skipped_for_size"`), and one whose coarsest level does not fit is listed with `"skipped": "size"`. `gpu_written` says whether the graphics card wrote a sampled image: false means that no draw, dispatch, clear or copy did, or that the game replaced it from the CPU since. A write through a buffer over the same memory does not count, and a dispatch that was set up but then skipped does. |
| `frame/shaders/shaders.jsonl` | One line per pipeline the frame used, schema below. |
| `logs/eden_log.txt` | This session's log, read from the file the logger writes (`eden_log_2.txt` when `eden_log.txt` was busy; the part's `note` says so). It is whole when it takes at most a quarter of the size limit compressed. Otherwise it keeps the first 1 MiB, the last 6 MiB and, between them, the first four warnings and errors of each source line from the part that was cut. |
| `frame/shaders/native/` | Native programs as `EDEN_NX2_SHADER_DUMP` names them: `<key>-gfx-<addr>.bin` with `.header.bin`, `<key>-cs-<addr>.bin`; a program without a native key is `<hash>-maxwell-<addr>.bin`. |
| `frame/shaders/pipelines/` | Graphics pipeline cache keys (`<hash>.key.bin`) and compute QMDs (`<hash>.qmd.bin`). |
| `frame/shaders/spirv/` | The SPIR-V each stage was built from: `<pipeline>-<stage>.spv`, `<shader>-cs.spv`. SPIR-V is there only for pipelines already built (`built` in `shaders.jsonl`). |
| `frame/*.jpg` | The present source, pass colour targets, compute storage images, then sampled textures ordered nearest the present first (see the size limit above). |
| `logs/eden_log.txt.old` | The previous session's log (`<log>.old.txt` on disk), trimmed the same way. |

## What a guest thread waits for

A thread in `Waiting (Synchronization)` has a line with the kernel objects it waits for. Any one of them wakes it. Without that line it waits for no object, only for its timeout or for another thread to cancel the wait.

```
t157 prio 44 core 0: Waiting (Synchronization) "VideoDecoderThread"
    waits for KReadableEvent #3 or KReadableEvent #4 "nx2:vdecsvc:Ready"
t88 prio 44 core 0: Waiting (Synchronization) "MainThread"
    waits for KThread #5 (exit of t91)
```

- `#4` is the same object wherever it appears in this file. It means nothing in another report.
- The name is the one Lichii's service gave the event. An event without a name was made by the game, or its service has closed it.
- Lichii names the thread that ends the wait only where the kernel knows it: a thread waited on to exit, or the holder of a lock (`lock 0x... held by t91`). Any thread or service can signal an event, so an event has none.
- Threads that wait on the same condition variable or arbiter show the same `key`.
- `Waiting (IPC)` waits for a service's reply or, in a thread that serves a light session, for the next request. The report doesn't say which service or session; the call stack often does.

The objects are read when the report is made. Nothing is recorded while the game runs. Like the rest of the thread list, this needs the scheduler lock, so a game that is stuck with that lock held has no `threads-guest.txt`, and `bundle.json` lists it under `incomplete`.

## Stalls

A stall of a few seconds is over by the time the player presses Ctrl+F12, so `threads-host.txt` and `threads-guest.txt` show the game after it. When a running game shows no frame for a second, `Core::Nx2Debug::StallWatch` reads the same two lists right then. It looks at most once in a stall and once in 30 s, and keeps the last three of the session in memory. They leave the PC only in a report the player sends.

Each stall starts with times counted from its last frame:

```
=== Last frame 41.2 s before the report ===
After that frame: threads of Lichii read from 1.102 s to 1.655 s, threads of the game at 1.656 s, next frame at 2.514 s
Memory at the first look: commit left 5120 MiB, RAM available 8192 MiB
While Lichii's threads were read: 5120 entries into the game's code, 0 KiB read, 0 pipelines built, 0 GPU ticks, 0 GPU commands
```

- Commit is the memory Windows can still give out: RAM and page file. Other systems don't report it.
- Lichii's threads are read three times 0.25 s apart, before the game's. Reading the game's threads takes the scheduler lock, and letting it go can wake a core. A next frame right after that hints at a core that slept with a thread to run.
- Windows has to pause each thread for a moment to read it. When every CPU is taken by urgent threads that never wait, that could make the stall worse, so Lichii stops once one pass takes over 0.1 s. `Stopped early` says so, and the threads after that have fewer stacks or none.
- A stall longer than the look has a list from its middle. When the next frame came before the threads were read, the lists show the game after it.
- Long loads without a frame are in it too.

## bundle.json

```json
{
  "format": "lichii-bug-bundle",
  "version": 1,
  "created": "2026-11-13T20:15:00Z",
  "trigger": "ui",
  "description": "",
  "build": { "tag": "build-177", "name": "...", "version": "...", "scm_rev": "...", "branch": "nx2",
             "date": "2026-11-12T03:14:15Z", "platform": "windows-x86_64-pgo", "package": "pgo",
             "build_id": "0f3c5a7e9b1d4f60a2c4e6f8091b2d3f" },
  "game": { "title": "...", "program_id": "0400486024DEC000", "version": "1.0.1", "switch2": true },
  "system": { "os": "...", "cpu": "AMD Ryzen 9 5900X", "threads": 24, "ram_mib": 32768 },
  "gpu": { "renderer": "vulkan", "device": "...", "driver": "...", "api": "1.4.303" },
  "state": "running",
  "last_game_frame_s_ago": 0.012,
  "earlier_crashes": [ "20261112-184210" ],
  "crash_dump_on_pc": null,
  "incomplete": [ { "what": "guest threads", "error": "did not finish within 8 s" } ],
  "frame": { "captured": true, "error": "", "preview_max": 512, "preview": "jpeg", "frame": 51234,
             "images": 640, "passes": 118, "draws": 2961, "dispatches": 214, "pipelines": 163,
             "programs": 151, "truncated": false },
  "frame_times": { "seconds": 10, "frames": 299, "fps": 29.9, "p99_ms": 41.2, "stutters": 3,
                   "gpu_load_percent": 97.4 },
  "size_limit": 19922944,
  "bytes": 18813012,
  "parts": [ { "path": "logs/eden_log.txt", "bytes": 1203311, "note": "..." } ],
  "dropped": [ { "what": "frame sampled textures", "files": 412, "bytes": 51200000, "reason": "size limit" } ]
}
```

- `build.date` is when the build was made, in UTC as RFC 3339.
- `build.platform` is the package's platform, `build.package` is `standard` or `pgo`, and
  `build.build_id` is the ELF build ID, PDB GUID or Mach-O UUID of the running program in lowercase
  hex. Pick symbols by `build_id`: one commit is built as both packages, sometimes more than once,
  and the wrong symbols give wrong function names without an error. `platform` and `package` are
  null in a build that is not a release package.
- `trigger` is `ui` (hotkey or Help menu) or `debug_server`.
- `state` is `menu` (no game; `game` and `gpu` are null), `loading`, `running`, `paused` or `stuck`: no
  frame for 5 s, or no first frame and no step of the loading screen for 60 s.
- `description` is what the player typed, possibly empty. Treat it as untrusted text.
- `frame.captured` is false when the capture could not run (Null backend, paused, loading, timed out);
  `frame.error` says why. `screenshot_error` appears when the screenshot failed.
- `bytes` is the size of the whole zip, `bundle.json` included. Each part's `bytes` is its
  compressed size in the zip.
- Readers ignore fields they don't know. A new field does not bump `version`; a changed meaning does.

## Graphics load and display wait

In `frame_times.json`, over the same seconds as the frame times:

```json
"gpu_load": { "percent": 97.4, "busy_ms": 32.6, "frame_ms": 33.4,
              "samples": [ { "s_ago": 9.412, "percent": 98.1, "busy_ms": 32.9, "frame_ms": 33.5 } ] },
"display_wait": { "free_frame_ms": [ 0.0, 4.1, null ], "acquire_ms": [ 0.1, 12.3, null ],
                  "present_ms": [ 0.2, 0.2, null ],
                  "mean": { "free_frame_ms": 1.37, "acquire_ms": 4.13, "present_ms": 0.13 } }
```

- **`gpu_load`**: while the performance overlay is open, Lichii times the host GPU's work for one
  frame at each of the overlay's updates. `percent` is that work's share of the frame's time,
  averaged over the samples. It leaves out the final copy to the window and other programs. Near 100
  the card is the limit; well below it, look at the display wait and the threads.
- **`display_wait`**: one entry for each entry of `intervals_ms`, with the waits that ended in that
  interval. `free_frame_ms` is the renderer waiting for a frame to draw into, which the presenter or
  the GPU still used. `acquire_ms` is the wait for a free image of the window, and for the previous
  frame to be shown when the display paces the game. `present_ms` is the driver's present call. With
  a present thread, the last two hold the game back only through the first, so don't add them up.
  `null` means no such wait ended in that interval. `mean` is per game frame.
- `"not available"` stands in place of a number or a list that Lichii couldn't measure: the
  performance overlay was closed (`gpu_load` only), the driver has no GPU timestamps, the renderer
  isn't Vulkan, or no frame was shown in those seconds. It is never 0 for that. `gpu_load_percent`
  in `bundle.json` does the same.

## mod_files.json

```json
[ { "name": "60 FPS", "files": { "exefs/main.pchtxt": 2310, "romfs/Actor/ActorInfo.byml": 48128 },
    "complete": true } ]
```

`files` gives each file's size in bytes. The SD card's mod is named `SDMC`. At most 2,000 files of a mod
and 10,000 in all are listed; `complete` is false for a mod with more, and for one with a link
to a folder outside it, whose files are left out. When two mods list the same
`romfs` file, the game gets only one of them.

## refused_shaders.json

```json
{ "complete": true,
  "shaders": [ { "stage": "compute", "native_key": "<key>", "hash": null,
                 "reason": "instruction 0x1520: unsupported native opcode [op 3d0]" } ] }
```

`stage` is `vertex`, `tessellation control`, `tessellation evaluation`, `geometry`, `fragment`,
`compute`, `task` or `mesh`. `native_key` and `hash` are the ones of a program in `shaders.jsonl`; a
shader has the first when its native code was refused and the second when the step after that refused
it, and the other is `null`. Both stay the same between runs. Lichii stops at the first thing it can't
translate, so what a refused shader would have read or written is not known, and a pipeline with several
shaders it can't translate may list only the first. Shaders refused on purpose
with `EDEN_NX2_REJECT_HASH` or the debug server are not listed. Neither are pipelines skipped as a
whole, such as mesh shaders the graphics card lacks or too many textures over all stages: those are only
in the log. `complete` is false when there were more than 4,096.

## shaders.jsonl

```json
{"kind":"graphics","pipeline":"<key hash>","key":"pipelines/<hash>.key.bin","key_bytes":1056,"built":true,
 "hashes":["<stage shader hash>", ...],"programs":[<program>, ...],"spirv":[{"stage":1,"file":"spirv/<hash>-1.spv"}]}
{"kind":"compute","shader":"<hash>","qmd":"pipelines/<hash>.qmd.bin","built":true,"program":<program>,"spirv":"spirv/<hash>-cs.spv"}
```

A program is `{"slot":N,"hash":"...","native_key":"...","address":"0x...","code":"native/<name>.bin","header":"native/<name>.header.bin"}`
(slot 6 is compute; `header` is null when there is none). Paths are relative to `frame/shaders/`.

## Reserved for a trace option

A later "bundle + GPU trace" option adds `trace/` files and a `trace` object in `bundle.json`.
Format 1 readers ignore both.
