// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <QDir>
#include <QTemporaryDir>
#include <QTest>

#include "qt_common/abstract/frontend.h"
#include "qt_common/qt_common.h"
#include "qt_common/util/mod.h"

namespace {
QStringList messages;
QString typed_name;
} // namespace

// What the mod installer needs from the app: its window and its dialogs.
namespace QtCommon {
QWidget* rootObject = nullptr;
}

namespace QtCommon::Frontend {

StandardButton ShowMessage(Icon, const QString&, const QString& text, StandardButtons, QObject*) {
    messages << text;
    return StandardButton::Ok;
}

int Choice(const QString&, const QString&, const QStringList&) {
    return 0;
}

const QString GetTextInput(const QString&, const QString&, const QString&) {
    return typed_name;
}

} // namespace QtCommon::Frontend

class ModInstallErrorTest : public QObject {
    Q_OBJECT

private slots:
    void init();
    void aNameThatCannotBeAFolderIsReported_data();
    void aNameThatCannotBeAFolderIsReported();
    void aNewNameLeavesThePlayersFoldersAlone_data();
    void aNewNameLeavesThePlayersFoldersAlone();
    void aMissingTemporaryFolderIsReported();
};

void ModInstallErrorTest::init() {
    messages.clear();
    typed_name.clear();
}

void ModInstallErrorTest::aNameThatCannotBeAFolderIsReported_data() {
    QTest::addColumn<QString>("name");
    QTest::newRow("slash") << QStringLiteral("Textures 1/2");
    QTest::newRow("backslash") << QStringLiteral("Textures 1\\2");
    QTest::newRow("this folder") << QStringLiteral(".");
    QTest::newRow("parent folder") << QStringLiteral("..");
}

void ModInstallErrorTest::aNameThatCannotBeAFolderIsReported() {
    QFETCH(QString, name);
    QTemporaryDir temp;
    QVERIFY(temp.isValid());
    const QString romfs = temp.filePath(QStringLiteral("Mods/Textures/romfs"));
    QVERIFY(QDir{}.mkpath(romfs));

    typed_name = name;
    QString install_name;
    QCOMPARE(QtCommon::Mod::GetModFolders(temp.filePath(QStringLiteral("Mods/Textures")), {},
                                          install_name),
             QStringList{});
    QCOMPARE(install_name, QString{});
    QCOMPARE(messages.size(), 1);
    QVERIFY(QDir{romfs}.exists());
}

void ModInstallErrorTest::aNewNameLeavesThePlayersFoldersAlone_data() {
    QTest::addColumn<QString>("folder");
    QTest::addColumn<QString>("name");
    QTest::newRow("as typed") << QStringLiteral("Textures") << QStringLiteral("Better Textures");
    QTest::newRow("with spaces around it")
        << QStringLiteral("Textures") << QStringLiteral(" Better Textures ");
    QTest::newRow("folder with other letters")
        << QStringLiteral("T\u00e9xtures \u30e2\u30c3\u30c9") << QStringLiteral("Better Textures");
}

void ModInstallErrorTest::aNewNameLeavesThePlayersFoldersAlone() {
    QFETCH(QString, folder);
    QFETCH(QString, name);
    QTemporaryDir temp;
    QVERIFY(temp.isValid());
    const QString picked = temp.filePath(folder);
    const QString neighbour = temp.filePath(QStringLiteral("Better Textures"));
    QVERIFY(QDir{}.mkpath(picked + QStringLiteral("/romfs")));
    QVERIFY(QDir{}.mkpath(neighbour + QStringLiteral("/holiday photos")));

    typed_name = name;
    QString install_name;
    const QStringList mods = QtCommon::Mod::GetModFolders(picked, {}, install_name);
    QVERIFY(QDir{neighbour + QStringLiteral("/holiday photos")}.exists());
    QVERIFY(QDir{picked + QStringLiteral("/romfs")}.exists());
    QCOMPARE(mods.size(), 1);
    QCOMPARE(QDir{mods.front()}, QDir{picked});
    QCOMPARE(install_name, QStringLiteral("Better Textures"));
    QCOMPARE(messages, QStringList{});
}

void ModInstallErrorTest::aMissingTemporaryFolderIsReported() {
#ifdef _WIN32
    constexpr const char* variable = "TMP";
#else
    constexpr const char* variable = "TMPDIR";
#endif
    QTemporaryDir temp;
    QVERIFY(temp.isValid());
    const QByteArray previous = qgetenv(variable);
    qputenv(variable,
            QDir::toNativeSeparators(temp.filePath(QStringLiteral("missing"))).toLocal8Bit());
    const QString extracted =
        QtCommon::Mod::ExtractMod(temp.filePath(QStringLiteral("mod.zip")));
    if (previous.isEmpty()) {
        qunsetenv(variable);
    } else {
        qputenv(variable, previous);
    }
    QCOMPARE(extracted, QString{});
    QCOMPARE(messages.size(), 1);
}

QTEST_APPLESS_MAIN(ModInstallErrorTest)
#include "mod_install_errors.moc"
