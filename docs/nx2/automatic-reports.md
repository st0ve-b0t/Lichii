# Automatic reports

A small anonymized report that Lichii sends by itself when a game crashes, the graphics driver fails or runs out of memory, or a game doesn't start. It is off until the player says yes. The Ctrl+F12 report is something else: see [bug-bundle.md](bug-bundle.md).

## What is reported

| What happened | How Lichii knows | Windows | Linux | macOS |
|---|---|---|---|---|
| Crash | The crash handler | Yes | Yes, with glibc | No |
| The graphics driver lost the device | `Device::ReportLoss` | Yes | Yes | Yes |
| Out of graphics memory | An uncaught `vk::Exception` about memory | Yes | Yes, with glibc | No |
| The game didn't start, also because of an exception (`System::TryLoad`) | `MainWindow::LoadROM` | Yes | Yes | Yes |

A lost device has the code `queries_missing` when no driver call returned the loss: the GPU passed the work that writes occlusion queries, but their results were still missing 1 s later (`SamplesQueryBank::Sync`).

A missing key and a bad game file are not reported. Freezes are only measured for now: see [Freezes](#freezes).

Players who said yes before reports had these see a notice once, `AutomaticReportsNotice` or the same text on the card. It waits while a game runs. Until they close it, `BugReports::Sendable` leaves the numbers out (`automatic_reports_numbers_told`).

Only published builds report (`BugReports::CanReportAutomatically`): the addresses of another build can't be read.

### Memory and graphics numbers

A report has these when they are known (`Common::MemoryNumbers`):

- **PC memory, RAM and page file together:** the limit, what is left, and what Lichii uses, with the game's memory. On macOS it is only RAM, because macOS makes swap as it needs it.
- **Graphics memory:** what is used and what Lichii may use, as the renderer last read them from the driver. Not known without `VK_EXT_memory_budget`.
- **The refused request:** its size, and whether it was PC or graphics memory. On an integrated graphics chip it counts as PC memory. The size of an ordinary `new` or `malloc` that failed isn't known.
- **Graphics that don't start:** the name of the `VkResult` and the number of graphics cards.

A crash reads them while it writes its record. A failed start gives its memory back before it is reported, so `NoteRefused` keeps the numbers of the moment of the refusal. When Windows refuses the game's own memory, the size stays for a later crash in the same game.

## How it goes

1. `Common::CrashRecord` keeps one line about the session in memory: the report without its failure.
2. A failing process writes that line and the failure to `bug-reports/crashes/crash-<process>.txt`. It allocates nothing and takes no lock of Lichii's. On Linux it is written from a signal handler, which is installed at every start and before the CPU backends install theirs, on Windows by `Common::Windows::InstallCrashHandler`.
3. The next start turns each record into a report (`BugReports::ReadCrashRecord`) and shows a card, one at a time, that gives the player 8 seconds to stop it. If Lichii closes before that, the record stays for the next start.
4. The record is deleted, and the report goes through the queue that also sends Ctrl+F12 reports to `POST /v1/auto-reports` ([UPLOAD-API.md](../../tools/bug-reports-server/UPLOAD-API.md)). When the first try fails, the card says that the report is saved for later. The queue goes on trying, also at the next start.

A failed launch leaves no record: its card appears when the player closes the error message. If Lichii closes within the 8 seconds, it isn't reported.

The same failure in the same build and game is sent once a day. Deleting its report allows it again. A no in Settings deletes the records and drops what is still waiting.

## Keeping it anonymous

`src/frontend_common/automatic_report.cpp` builds the report from a fixed list of fields, and the server refuses any other.

- Never add a field or a setting that holds text a player, a folder or another program could have written. Names of modules, threads and Linux systems come from fixed lists. Anything else becomes `other`.
- There is no ID of the player or the install. Each report has a new random key, and a date without a time.
- The PC's memory size is rounded to the sizes PCs are sold with, the limit with the page file to 1 GiB and the available graphics memory to 128 MiB. These can stay the same on a PC, so exact ones would tell its reports from others.
- A new field also needs [bug-report-privacy.md](bug-report-privacy.md), the question in `src/lichii/automatic_reports_dialog.cpp` and `tools/bug-reports-server/automatic.go`.

The `[privacy]` tests put a fake name in every setting that holds text and in every fact about the PC, and fail if it is in a report.

## Freezes

`Core::Nx2Debug::FreezeWatch` (`src/core/debugger/nx2_freeze_watch.cpp`) notices a game that stops. **Nothing about a freeze is sent.** The watch only writes to the log what it would have reported, so that the logs of nightlies show how often it is wrong. It runs in nightlies and test builds, not in stable ones (`BugReports::WatchesForFreezes`).

A thread reads the counters of `Common::Nx2Activity` once a second, without any lock of the emulator's.

| Kind | Nothing moves | Something moves |
|---|---|---|
| `freeze`: no new frame from the game | 20 s | 120 s |
| `no_first_frame`: none since the last loading step | 60 s | 180 s |
| `ui_freeze`: Lichii's window doesn't react | 15 s | |

What can move: guest cores that run the game's code, bytes the game reads, GPU ticks and GPU commands.

These start the wait again:

- A step of the loading screen, a finished pipeline, or one that builds for less than 5 minutes.
- A pause, a full-screen applet that waits for the player, a frame capture, or a hidden window.
- A reading that comes over 6 s late, since the PC slept.

The log lines start with `Freeze check:`

- `would report` says what stopped and for how long, what still moved and what the driver was asked for. The stacks of all threads follow, twice in 5 s. A stack that is the same both times belongs to a thread that is stuck. The stacks come at most twice in a session.
- `then it went on by itself` after it means that the report would have been wrong.
- `then the game was paused or closed` after it means that the player gave up.
- `then it went on` alone is a wait of over 5 s that was not long enough. These show how much room the limits leave.

The player sees a card once in a session: the game looks stuck, with a button for the Ctrl+F12 report. It is replaced when the game goes on.

Not told apart yet: a debugger that holds the game, and a game that shows a still picture without presenting it again. Android has no watch.

## Trying it

Configure with `-DLICHII_BUG_REPORT_URL=http://127.0.0.1:8770 -DLICHII_BUILD_TAG=build-999` and run `tools/bug-reports-server`. `build/bin/crash_helper <folder> segv` crashes on purpose and leaves its record in the folder.
