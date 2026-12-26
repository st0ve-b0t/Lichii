# GPU traces

A GPU trace (`.lxtrace`) holds what the emulated GPU consumed over a window, in the order it consumed it, after a snapshot of the GPU state at the window's start. It records guest inputs (command words, guest memory, engine registers, maps and presents), never host Vulkan calls, so a replay runs the shader translation, the caches and the Vulkan backend of the build that replays it.

Traces can contain game code, shaders, textures, buffers and personal information. Do not publish
game-derived traces or add them to the repository. Ask a maintainer for handling instructions
before sharing the minimum necessary material, and share only what you have permission to
disclose. A private transfer does not by itself establish permission to redistribute game data.
Use synthetic traces for public examples and tests.
Never commit a game's trace, attach one to an issue or put one into a CI artifact or cache. Write it
to a folder of your own outside any source tree. A trace holds GPU-visible memory and renderer
settings only (no keys, no account data that the GPU can't see, no text settings such as paths).

## Replay

```sh
eden-cli --replay <trace> --out <dir> [--frames N] [--device N]
```

The replay needs no game, no window and no keys. It brings up the GPU on a bare `Core::System` (`System::InitializeForGpuReplay`: kernel, Host1x and the GPU, no process, audio or services), restores the snapshot and feeds the records through the GPU in order. It writes per present:

- `frame-NNNN.png`: the composited frame at the size of its largest layer (crop rectangle), through the renderer's screenshot path.
- `frames.json`: per frame its file, size, XXH3-128 hash of the RGBA bytes and the wall time since the previous frame, plus the program id and the device that replayed it.

The window is a `VK_EXT_headless_surface` surface (`WindowSystemType::Headless`), so any Vulkan driver with that extension works, Mesa's lavapipe included.

`eden-cli --gpu-trace-sample <trace>` writes a synthetic trace that needs no game: one Switch 2 channel whose four frames are two CPU-written images and two sets of 3D engine clears (whole and scissored). The unit tests read it back (`[gpu_trace]`).

`eden-cli --gpu-trace-sample-draws <trace>` writes one that exercises the 3D draw path: four frames of 300 overlapping quads each (a third of them indexed) drawn by a minimal Switch 2 vertex and pixel program pair, with a constant buffer update before every draw, scissor, blend, color mask and viewport changes, and clears between them.

`eden-cli --gpu-trace-sample-mesh <trace>` writes the draws trace with a mesh program (no task program) drawing half of the quads. Its frames are the draws trace's. `--setting mesh_shaders=2` replays it on the compute fallback, as the corpus does. With native mesh shaders the mesh quads are missing on lavapipe (Mesa 25, not looked into).

`eden-cli --gpu-trace-sample-uploads <trace>` writes the same draws with new vertex and index data written before every eighth of a frame, so the buffer cache uploads between draws.

`eden-cli --gpu-trace-sample-readback <trace>` writes six frames whose main draw needs an image read back from the host GPU while its render target is set up. That submits in the middle of the draw. The vertices it reads are replaced right after it.

## Timing a replay

A trace recorded in guest order (below) can stand in for the game in performance work: the same
frames in every run, with nobody playing.

```sh
eden-cli --replay <trace> --out <dir> --bench [--warmup 60] [--pace guest] [--in-flight 2]
```

It draws no pictures and drains nothing. One thread stands in for all guest threads: it stores what
the game's CPU wrote through the guest page table (so the caches hear of it as in the game), queues
the command lists and requests the presents, in the order in which the guest did. `frames.json` gets
a `bench` object: the time between composited presents behind the warm-up (`frame_ms`, `mean_ms`,
`p50_ms`, `p95_ms`), per thread name the time on a core and the time ready without one in ms a frame
(Linux), what the guest's thread waited for (`guest_ms`) and `timeouts`, which must be 0. The GPU
threads poll while they wait, so their time on a core is not all work: `EDEN_NX2_GPU_PROFILE` and
`EDEN_NX2_CRITICAL_PATH` work in a replay and tell the two apart in the log.

`--pace` says when the guest's thread does things:

| Pace | It waits for |
|---|---|
| `ordered` | Everything: writes and presents wait until the GPU threads are done. The default without `--bench`, the one to compare pictures with. |
| `free` | The present `--in-flight` before the next one. Upper bound; may write too early. |
| `guest` | Also the syncpoints that guest threads waited for, and it reads back what they read. The default with `--bench`, for a trace that isn't in guest order `free`. |
| `timed` | Also as long after each wait as the guest took. Recording slows the guest down, so this is too slow. |
| `strict` | Also until the GPU is as far as it was when recorded. Never writes too early, but the GPU has less queued than in the game. |

`guest` can still store too early where the game learned in another way that the GPU was done, such
as by polling a semaphore or its copy of a syncpoint. Check a trace once: `--pace guest` without
`--bench` writes the pictures of a replay that overlaps like that, and they must be those of
`--pace ordered`. If they differ, use `--in-flight 1` or `strict`.

A replay takes over the renderer settings that a trace holds (not the device).
`--setting <name>=<value>` changes one. Pipelines are built before the draw that needs them, so the
first launch is slow; the driver's cache helps the next ones. `--renderer null` leaves out the
Vulkan backend and with it the GPU split: it times the parsing alone and lacks everything the GPU
computes, so games whose command lists come from the GPU take other paths.

To compare switches, on the machine that has the trace:

```sh
python3 tools/nx2/trace_replay.py bench --cli <eden-cli or AppImage> <trace> --out <dir> \
    --minutes 60 --variant valve:ACQUIRE_VALVE=3 --variant both:A=1,B=1
python3 tools/nx2/trace_replay.py same --cli <eden-cli or AppImage> <trace> --out <dir> --variant ...
```

Run `same` first. It replays the trace drained (`ordered`) without switches twice and with each set,
then once more with the CPU running ahead (`guest`, or `strict` if that changes pictures; `pace.txt`
in its folder says which `bench` can use for which trace, once the check passed), and compares every frame. It also checks the recording
itself: a trace in guest order made by the file trigger holds one picture the game showed, and one of
the replayed frames must look like it. The switches that `EDEN_NX2_AB_CYCLE` knows count what they did
(`switches` in `frames.json`), and one that did nothing is reported as not tested. Pictures are deleted
unless `--keep` is given.

`bench` first compares its frame time without switches with the game's, which the recorder measured
over 200 presents before it began (`game_frame_ms`). More than 15% apart, the replay doesn't wait where
the game does, and only the threads' times count. It launches the replay with and without each set of environment switches in turns, compares
within each round and prints the difference in ms a frame with its 95% interval, for the frame and
for the GPU threads. The results are written after each launch's round, also when it is stopped. Both
use data folders of their own under `<dir>/home`.

`eden-cli --gpu-trace-sample-game <trace> [frames] [draws] [mesh|textures]` writes a synthetic trace in guest order
(three buffers in turns, syncpoint waits and present fences) to try all this without a game.

What a timed replay doesn't tell: how the game itself reacts (it renders the recorded frames however
long they take), what guest CPU work costs or how it fights with the GPU threads for cores, and what
waits between several guest threads do, since one thread stands in for all. Confirm a gain in the
game.

## Recording

A recording starts at the GPU thread's next command boundary where no channel waits on a semaphore, and ends after a number of presents (180 by default: 3 s at 60 fps). Start it with:

- the debug server: `trace_record` `{seconds?, presents?, path?}` (default 3 s, into the dump directory), `trace_stop`, `trace_status`;
- or `EDEN_NX2_GPU_TRACE=<dir>`: touching `<dir>/record.now` starts `<dir>/trace-<time>.lxtrace` (`EDEN_NX2_GPU_TRACE_PRESENTS=<n>` sets the length).

What happens (`video_core/gpu_trace/recorder.cpp`):

With `EDEN_NX2_GPU_TRACE_GUEST_ORDER=1` the file trigger records in guest order: commands where the
guest queued them instead of where the GPU thread took them, each behind what the CPU wrote before
that, with the guest's syncpoint waits and its reads of GPU-written memory. Such a trace can be
timed; it replays for pictures like any other. `EDEN_NX2_GPU_TRACE_MAX_MB` ends a recording at a file
size (8192 by default), and so does a disk with less than 2 GiB free; during the snapshot either means
that it failed. The log says `GPU trace: DONE, wrote ...` or `GPU trace: FAILED: ...`. The file is
called `*.lxtrace.part` until it is complete, and deleted if it can't be.

Record a replay in guest order (`--record-guest-order`) in another pace than `ordered`, whose writes run
on the GPU thread behind commands queued later, and only from a trace whose presents have fences:
`--gpu-trace-sample-draws` and `-mesh` have none, so in any pace but `ordered` their presents may show
a frame before it is drawn.

1. **Snapshot.** The GPU split drains and the 3D and compute engines take their state back from its front. Then the recorder writes every GPU address space and its mappings, from a map log each address space keeps, and the engine and global state. GPU-written data in the caches is flushed to guest memory, and every guest page the mappings reach is copied (zero pages skipped, identical pages stored once).
2. **CPU writes.** For the window, the recorder holds a cached-page reference on every page it copied, so each guest CPU write to them takes the rasterizer write path, where it is noted after the store. Before each later GPU command, the 32-bit words written since the previous command are recorded with their current content, so GPU results next to them stay the replay's own. Recording needs the JIT CPU backend: NCE notes a write when it faults, before the store lands, so a recording under NCE fails to start. CPU-heavy scenes run slower while recording.
3. **Commands.** Each command list is recorded when the GPU thread takes it: its GPFIFO entries, the words copied at submit and the entries still deferred. GPU memory maps are recorded when they happen, with the SMMU mapping and content of any new pages.
4. **Presents.** A composite request is recorded at the GPU tick that runs it, in order with the commands.

`eden-cli --replay <trace> --out <dir> --record <new trace> --record-from <present>` records a replay from a present on. Replaying the new trace must give the same frames as the original from that present: that round trip checks the recorder, the snapshot and the restore against each other.

A channel that starts submitting after the snapshot ends the recording before its first submit, and a GPU shutdown ends it at once; both traces replay up to that point. Not recorded yet: SMMU unmaps (the replay keeps the stale mapping), sparse backing changes, the order in which suspended channels resume, and Switch 2 semaphore region changes after the snapshot. There is no Qt hotkey yet: use the debug server or the file trigger.

## File format

A 64-byte header (magic `LXGTRACE`, format version, header size), then one zstd stream of records: a 16-byte header (`type`, `size`) and `size` payload bytes. `video_core/gpu_trace/trace_file.h` defines every record. In order:

1. `Config`: JSON with the program id, whether it is a Switch 2 title, the memory layout and the output size.
2. Maps: `AddressSpace` (a GMMU with its page geometry), `GmmuMap`, `SmmuMap` (device pages to physical pages, so aliasing survives).
3. `Channel` per GPU channel, then `State` records: engine registers, the pusher's method state, the Switch 2 macro RAM, QMD scheduler state, syncpoints and semaphore regions (`gpu_trace/state.h`).
4. `Memory`: physical ranges and their content. Content is a `Blob` stored once and named by its XXH3-128 hash, so identical pages cost nothing after the first.
5. `SnapshotEnd`, then the stream: `Memory` (a CPU write the GPU sees from that point on), `Submit` (GPFIFO entries, prefetch words, submit-time word copies), map changes, `Present` (the layers and fences of a composite request) and `Resume`.
6. `End`.

Format 3 stores CPU writes in `Writes` records (word ranges, then the words) without looking for
equal ones: the compressor matches up to 128 MiB back, which covers the frames before. A blob is only
named on its side of `SnapshotEnd`, so a replay doesn't keep the snapshot twice. A trace in guest
order (`guest_order` in the config) also has `GuestMark` (the time, how many submits the GPU threads
were done with and the syncpoints that moved), `GuestWait` and `GuestRead`.

Physical addresses are offsets into guest memory (`Core::DeviceMemory`). The replay maps them through a process page table whose addresses are those offsets.

## Lavapipe

Lavapipe creates the device (every required feature, extension and limit is there). Its gaps:

| Gap | What the replay does |
|---|---|
| Subgroups are 8 wide and can't be forced to 32 | The guest warp size is requested only where the device's subgroup size range includes 32. Warp operations (SHFL, VOTE, ballot) then run on 8 lanes and give other results than a GPU: frames that use them differ. |
| No depth bounds test | The existing fallback skips the test. |
| No ASTC | The existing CPU decode. |
| MSAA 1x and 4x only | 2x and 8x targets fail to create. |
| CPU rasterizer | Correct, slow: a trace replays at a few frames a second. |

Frames match bit for bit only between runs of the same build on the same driver. Across drivers they differ by precision, so expected frames are kept per device class.

## What a trace can't hold

- Guest CPU timing. A bug that comes from the order between the CPU and the GPU thread replays in the recorded order and may not reproduce.
- Content that never reaches guest memory: resolution-scaled images and MSAA targets that can't be downloaded. Record at 1x for exact traces.
- Driver bugs: those need the same driver to replay.
