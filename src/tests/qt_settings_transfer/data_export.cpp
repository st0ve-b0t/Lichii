// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <QDir>
#include <QFile>
#include <QTemporaryDir>
#include <QTest>
#include "qt_common/util/compress.h"

class DataExportTest : public QObject {
    Q_OBJECT

private slots:
    void KeepsEarlierExportWithoutAFolder() {
        QTemporaryDir directory;
        QVERIFY(directory.isValid());
        const QString archive = directory.filePath(QStringLiteral("backup.zip"));
        const QByteArray earlier{"an earlier export"};
        QFile file(archive);
        QVERIFY(file.open(QIODevice::WriteOnly));
        QCOMPARE(file.write(earlier), earlier.size());
        file.close();

        const auto export_folder = [&](const QString& folder) {
            return QtCommon::Compress::compressDir(archive, folder, QtCommon::Compress::Options(),
                                                   [](std::size_t, std::size_t) { return true; });
        };
        QVERIFY(!export_folder(directory.filePath(QStringLiteral("missing"))));
        QVERIFY(file.open(QIODevice::ReadOnly));
        QCOMPARE(file.readAll(), earlier);
        file.close();

        const QString folder = directory.filePath(QStringLiteral("save"));
        QVERIFY(QDir().mkpath(folder));
        QVERIFY(export_folder(folder));
        QVERIFY(file.open(QIODevice::ReadOnly));
        QVERIFY(file.readAll() != earlier);
    }
};

QTEST_GUILESS_MAIN(DataExportTest)
#include "data_export.moc"
