// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <functional>
#include <utility>

#include <QObject>
#include <QTimer>

/// Asks before a window closes. The window ignores the close event, and closes again once the
/// answer is yes.
///
/// The question waits until closeEvent has returned. While closeEvent runs, Qt accepts every
/// further close of that window without asking it, and then quits: a dialog shown from closeEvent
/// let a second close (the taskbar, the end of the session) end the program with a game running.
class CloseConfirmation final : public QObject {
public:
    /// Does nothing while an earlier question is still open.
    void Start(std::function<bool()> ask, std::function<void()> close) {
        if (pending) {
            return;
        }
        pending = true;
        QTimer::singleShot(0, this, [this, asks = std::move(ask), closes = std::move(close)] {
            const bool accepted = asks();
            pending = false;
            if (accepted) {
                closes();
            }
        });
    }

private:
    bool pending = false;
};
