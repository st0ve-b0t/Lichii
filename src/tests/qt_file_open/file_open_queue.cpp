// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <source_location>

#include <QFileOpenEvent>
#include <QGuiApplication>
#include <QStringList>
#include <QTest>

#include "lichii/file_open_queue.h"

namespace {

void Check(bool condition, std::source_location location = std::source_location::current()) {
    if (!condition) {
        std::cerr << "File open queue test failed at line " << location.line() << '\n';
        std::exit(1);
    }
}

void Send(const QString& file) {
    QFileOpenEvent event{file};
    QCoreApplication::sendEvent(qApp, &event);
}

} // namespace

int main(int argc, char** argv) {
    QGuiApplication app{argc, argv};
    FileOpenQueue queue;
    app.installEventFilter(&queue);

    const QString first = QStringLiteral("/games/first.nsp");
    const QString second = QStringLiteral("/games/second.xci");
    const QString third = QStringLiteral("/games/third.nsp");

    // A launch from the Finder: the file comes before the main window.
    Send(first);
    QTest::qWait(250);

    QStringList opened;
    bool ready = false;
    int depth = 0;
    int deepest = 0;
    queue.SetTarget([&] { return ready; },
                    [&](const QString& file) {
                        deepest = std::max(deepest, ++depth);
                        opened.push_back(file);
                        // A dialog's event loop, with another file coming in.
                        if (file == second) {
                            Send(third);
                            QTest::qWait(250);
                        }
                        --depth;
                    });
    QTest::qWait(250);
    Check(opened.isEmpty());

    ready = true;
    Check(QTest::qWaitFor([&] { return opened.size() == 1; }));
    Check(opened == QStringList{first});

    Send(second);
    Check(opened.size() == 1);
    Check(QTest::qWaitFor([&] { return opened.size() == 3 && depth == 0; }));
    Check((opened == QStringList{first, second, third}));
    Check(deepest == 1);

    QTest::qWait(250);
    Check(opened.size() == 3);
    return 0;
}
