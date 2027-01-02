# Sampling profiler

`EDEN_NX2_SAMPLE` records where chosen threads are about 1000 times a second and writes which
functions they spend their time in. Windows and Linux x86-64. Nothing runs unless it is set.

| Variable | Meaning |
|---|---|
| `EDEN_NX2_SAMPLE` | Thread names, comma separated. `CPUCore_*` matches by prefix. |
| `EDEN_NX2_SAMPLE_START` | Seconds after the game boots to start at (default 60) |
| `EDEN_NX2_SAMPLE_SECONDS` | How long to sample (default 30) |
| `EDEN_NX2_SAMPLE_OUT` | Report file (default `nx2_samples.txt`); its stacks go to `<file>.folded` |

The graphics threads are `GPU` (the front, which reads the game's commands), `GPUBack` (prepares
draws), `GPURender` (records draws, with the render thread setting on) and `VulkanWorker` (builds
and submits command buffers). Linux keeps 15 characters of a name; longer names are cut to match,
so `VulkanPresentWait` and `VulkanPresentWatch` are the same there.

On SteamOS, in Desktop Mode, from the folder with the AppImage:

```sh
EDEN_NX2_SAMPLE=GPU,GPUBack,GPURender,VulkanWorker EDEN_NX2_SAMPLE_START=120 \
  EDEN_NX2_SAMPLE_OUT="$HOME/lichii-samples.txt" ./lichii-*linux-x86_64-pgo.AppImage
```

Be at the spot to measure before the start time, and stay until the terminal prints `nx2 sampler:
report written to ...`. Leave `EDEN_NX2_GPU_PROFILE` unset, as its timers show up in the samples, and
read the frame rate from a run without the sampler. The report holds function, thread and library
names, no game data.

## Reading it

The first lines give each thread's share on the CPU and waiting. `running` and `ready but not
running` come from the kernel's scheduler: a large `ready` time means the thread lacked a core, and
those samples count as on CPU. A thread that polls in a loop is on the CPU too; look for the wait's
function name.

On Linux each thread then has two parts, `"GPURender"` for its work and `"GPURender" (waiting)` for
where it sleeps, each with its own percentages. The folded file has the same split in its first
frame. Time in a system call counts under the library function that made it, such as `ioctl`.
`(jit)` is generated guest code, where a stack ends. `walks cut short` counts stacks whose outer
part is missing: more than a few percent means the inclusive table can't be trusted. A thread on
a fiber (`CPUCore_*`) can have all of its stacks counted there: a fiber may have no outermost frame.

## Names for a release build

Released Linux programs are stripped, so their reports show `lichii+0x1234560`: the module and where
the function starts. The functions are already told apart and counted. `tools/nx2/symbolize.py`
([symbols.md](symbols.md)) names them, and gives each hot instruction its source line:

```sh
tools/nx2/symbolize.py build-740 -p linux-x86_64-pgo --samples lichii-samples.txt
```

It writes `lichii-samples.txt.named` and `.named.folded`, and refuses symbols whose build ID isn't
the one in the report. A name is the function left after inlining. System libraries (glibc, the
Vulkan driver) keep offsets for functions they don't export.

## How it works on Linux

A running thread gets a signal (SIGPROF, or a free real-time signal if something else handles it).
Its handler copies the registers and up to 64 KB of stack and returns; it takes no locks and
allocates nothing. The sampler thread unwinds the copy with the modules' `.eh_frame` data, so no
thread is ever held and no build flag is needed. A sleeping thread gets no signal: its stack is
read from outside through `/proc/self/task/<tid>/syscall`. Up to 64 times a report, once for each
place it sleeps, a thread is signalled in its sleep to learn its frame pointer, and a timed wait
then ends early, as it may at any time.
