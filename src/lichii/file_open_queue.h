// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <functional>
#include <utility>

#include <QFileOpenEvent>
#include <QObject>
#include <QString>
#include <QStringList>
#include <QTimer>

/// Opens the files the system hands over as events. macOS sends one for a double-click in the
/// Finder, Open With and a drop on the Dock icon, instead of passing the file as an argument.
/// Installed on the application, it keeps files that come before the main window or while the
/// window is busy, and opens them one at a time.
class FileOpenQueue final : public QObject {
public:
    using Ready = std::function<bool()>;
    using Open = std::function<void(const QString&)>;

    FileOpenQueue() {
        retry.setInterval(100);
        connect(&retry, &QTimer::timeout, this, [this] { OpenNext(); });
    }

    void SetTarget(Ready ready_, Open open_) {
        ready = std::move(ready_);
        open = std::move(open_);
        if (!files.isEmpty()) {
            retry.start();
        }
    }

protected:
    bool eventFilter(QObject* object, QEvent* event) override {
        if (event->type() == QEvent::FileOpen) {
            if (const QString file = static_cast<QFileOpenEvent*>(event)->file(); !file.isEmpty()) {
                files.push_back(file);
                if (open) {
                    retry.start();
                }
                return true;
            }
        }
        return QObject::eventFilter(object, event);
    }

private:
    void OpenNext() {
        // Opening a file can run dialogs, whose event loops call this again.
        if (opening || !ready()) {
            return;
        }
        opening = true;
        open(files.takeFirst());
        opening = false;
        if (files.isEmpty()) {
            retry.stop();
        }
    }

    QTimer retry;
    QStringList files;
    Ready ready;
    Open open;
    bool opening = false;
};
