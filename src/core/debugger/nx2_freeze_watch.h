// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <functional>
#include <optional>
#include <stop_token>
#include <thread>
#include <vector>

#include "common/common_types.h"
#include "common/nx2_activity.h"

/// Notices when a game stops, for automatic reports (docs/nx2/automatic-reports.md). For now it
/// only writes to the log what it would have reported, to measure how often it is wrong.
namespace Core::Nx2Debug {

enum class FreezeKind {
    /// The game showed frames and stopped
    Freeze,
    /// The game showed none since the last loading step
    NoFirstFrame,
    /// Lichii's window doesn't react
    UiFreeze,
};

/// What the watch reads once a second.
struct FreezeReading {
    s64 now_ns{};
    s64 session_start_ns{};
    Common::Nx2Activity::Phase phase{};
    bool picture_held{};
    /// 0 for none yet
    s64 last_present_ns{};
    s64 last_load_step_ns{};
    /// The oldest pipeline build that runs now, 0 for none
    s64 build_since_ns{};
    s64 ui_beat_ns{};
    /// Whether a core is in the game's code
    bool in_guest_code{};
    Common::Nx2Activity::Movement movement;
};

struct FreezeEvent {
    enum class What {
        /// Long enough to report it
        Began,
        /// It went on by itself. Without a Began before it, only a long wait.
        Recovered,
        /// The player paused or closed the game first
        Ended,
    };
    What what{};
    FreezeKind kind{};
    s64 waited_ns{};
    /// The longest time in it in which nothing moved at all
    s64 still_ns{};
    /// Whether a Began came before
    bool reported{};
    /// What moved since the wait began
    Common::Nx2Activity::Movement moved;
};

/// Decides from the readings, without a clock or a thread of its own.
class FreezeDetector {
public:
    [[nodiscard]] std::vector<FreezeEvent> Update(const FreezeReading& reading);

private:
    /// A wait for a sign of life
    struct Wait {
        s64 since_ns{};
        s64 longest_still_ns{};
        bool reported{};
    };

    void Restart(const FreezeReading& reading);
    void UpdatePicture(const FreezeReading& reading, std::vector<FreezeEvent>& events);
    void UpdateUi(const FreezeReading& reading, std::vector<FreezeEvent>& events);

    std::optional<FreezeReading> last;
    Wait picture;
    Wait ui;
    s64 moved_ns{};
    Common::Nx2Activity::Movement at_start;
};

/// The thread that reads and logs. It takes none of the emulator's locks.
class FreezeWatch {
public:
    struct Notice {
        FreezeEvent event;
        /// Tells the sessions apart
        s64 session_start_ns{};
    };
    /// notify runs on the watch's thread.
    explicit FreezeWatch(std::function<void(const Notice&)> notify);
    ~FreezeWatch();

    /// The UI thread calls it about once a second.
    void Beat() noexcept;

private:
    void Run(std::stop_token stop);

    std::function<void(const Notice&)> notify;
    std::atomic<s64> ui_beat_ns;
    std::jthread thread;
};

} // namespace Core::Nx2Debug
