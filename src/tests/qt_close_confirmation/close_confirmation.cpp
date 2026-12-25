// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <cstddef>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <source_location>

#include <QApplication>
#include <QCloseEvent>
#include <QDialog>
#include <QPointer>
#include <QTimer>
#include <QWidget>
#include <QWindow>

#include "lichii/close_confirmation.h"

namespace {

void Check(bool condition, std::source_location location = std::source_location::current()) {
    if (!condition) {
        std::cerr << "Close confirmation test failed at line " << location.line() << '\n';
        std::exit(1);
    }
}

/// Closes as MainWindow does while a game runs.
class Window final : public QWidget {
public:
    QPointer<QDialog> card;
    int asked = 0;

protected:
    void closeEvent(QCloseEvent* event) override {
        if (confirmed) {
            return;
        }
        event->ignore();
        question.Start(
            [this] {
                ++asked;
                QDialog dialog(this);
                card = &dialog;
                return dialog.exec() == QDialog::Accepted;
            },
            [this] {
                confirmed = true;
                close();
            });
    }

private:
    CloseConfirmation question;
    bool confirmed = false;
};

/// What Qt sends the window for a close from the taskbar or the window manager.
void CloseFromSystem(QWidget& window) {
    QCloseEvent event;
    QCoreApplication::sendEvent(window.windowHandle(), &event);
}

} // namespace

int main(int argc, char** argv) {
    QApplication app(argc, argv);
    Window window;
    window.show();

    const auto card_open = [&] { return window.card && window.card->isVisible(); };
    // One step per tick. A step can't wait itself: the card's event loop runs on top of it.
    const std::array<std::function<void()>, 7> steps{
        // The window's own close button, then the taskbar while the card is open.
        [&] { window.close(); },
        [&] {
            Check(card_open());
            CloseFromSystem(window);
        },
        // The answer is no: the window stays, and the next close asks again.
        [&] {
            Check(window.isVisible() && window.windowHandle()->handle() != nullptr);
            Check(card_open() && window.asked == 1);
            window.card->reject();
        },
        [&] {
            Check(window.isVisible() && !window.card);
            CloseFromSystem(window);
        },
        // The end of the session closes the card, not the program.
        [&] {
            Check(card_open() && window.asked == 2);
            QCoreApplication::quit();
        },
        [&] {
            Check(window.isVisible() && !window.card);
            window.close();
        },
        [&] {
            Check(card_open() && window.asked == 3);
            window.card->accept();
        },
    };
    std::size_t step = 0;
    const std::function<void()> tick = [&] {
        Check(step < steps.size());
        QTimer::singleShot(100, &app, tick);
        steps[step++]();
    };
    tick();

    const int result = app.exec();
    // Qt also quits when it lets a close pass without an answer.
    Check(step == steps.size() && result == 0 && !window.isVisible());
}
