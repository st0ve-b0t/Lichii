// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <cstdint>
#include <filesystem>
#include <string>
#include <system_error>
#include <vector>

#include <QDir>
#include <QDirIterator>
#include <QFile>
#include <QTemporaryDir>
#include <QTest>
#include <zlib.h>

#include "common/fs/path_util.h"
#include "frontend_common/data_manager.h"
#include "frontend_common/mod_manager.h"
#include "qt_common/abstract/frontend.h"
#include "qt_common/qt_common.h"
#include "qt_common/util/compress.h"
#include "qt_common/util/mod.h"

namespace {

struct Entry {
    std::string name;
    std::string data;
    uint32_t mode; // unix st_mode, e.g. 0100644 file, 0120777 symlink
};

void Put16(std::string& out, uint16_t value) {
    out.push_back(static_cast<char>(value & 0xFF));
    out.push_back(static_cast<char>(value >> 8));
}

void Put32(std::string& out, uint32_t value) {
    Put16(out, static_cast<uint16_t>(value & 0xFFFF));
    Put16(out, static_cast<uint16_t>(value >> 16));
}

// A minimal zip of stored entries with unix modes in the external attributes, which is how a
// symlink entry is marked.
std::string MakeZip(const std::vector<Entry>& entries) {
    std::string out;
    std::string central;
    for (const Entry& entry : entries) {
        const uint32_t offset = static_cast<uint32_t>(out.size());
        const uint32_t crc =
            static_cast<uint32_t>(crc32(0, reinterpret_cast<const Bytef*>(entry.data.data()),
                                        static_cast<uInt>(entry.data.size())));
        const uint32_t size = static_cast<uint32_t>(entry.data.size());
        Put32(out, 0x04034b50);
        Put16(out, 20);
        Put16(out, 0);
        Put16(out, 0);
        Put16(out, 0);
        Put16(out, 0x21);
        Put32(out, crc);
        Put32(out, size);
        Put32(out, size);
        Put16(out, static_cast<uint16_t>(entry.name.size()));
        Put16(out, 0);
        out += entry.name;
        out += entry.data;

        Put32(central, 0x02014b50);
        Put16(central, 0x031E);
        Put16(central, 20);
        Put16(central, 0);
        Put16(central, 0);
        Put16(central, 0);
        Put16(central, 0x21);
        Put32(central, crc);
        Put32(central, size);
        Put32(central, size);
        Put16(central, static_cast<uint16_t>(entry.name.size()));
        Put16(central, 0);
        Put16(central, 0);
        Put16(central, 0);
        Put16(central, 0);
        Put32(central, entry.mode << 16);
        Put32(central, offset);
        central += entry.name;
    }
    const uint32_t central_offset = static_cast<uint32_t>(out.size());
    out += central;
    Put32(out, 0x06054b50);
    Put16(out, 0);
    Put16(out, 0);
    Put16(out, static_cast<uint16_t>(entries.size()));
    Put16(out, static_cast<uint16_t>(entries.size()));
    Put32(out, static_cast<uint32_t>(central.size()));
    Put32(out, central_offset);
    Put16(out, 0);
    return out;
}

bool WriteZip(const QString& path, const std::vector<Entry>& entries) {
    QFile file{path};
    if (!file.open(QIODevice::WriteOnly)) {
        return false;
    }
    const std::string bytes = MakeZip(entries);
    return file.write(bytes.data(), static_cast<qint64>(bytes.size())) ==
           static_cast<qint64>(bytes.size());
}

constexpr uint32_t RegularFile = 0100644;
constexpr uint32_t Symlink = 0120777;
constexpr uint32_t Folder = 0040755;
constexpr uint32_t ReadOnlyFolder = 0040555;

// QFile::link makes a shortcut file on Windows, so symlink entries mean nothing there.
#ifdef _WIN32
#define SKIP_WITHOUT_SYMLINKS() QSKIP("symlink entries are not extracted on Windows")
#else
#define SKIP_WITHOUT_SYMLINKS() static_cast<void>(0)
#endif

} // namespace

class ZipExtractTest : public QObject {
    Q_OBJECT

private slots:
    void extractsAnOrdinaryArchive();
    void extractsNestedFilesWithAndWithoutFolderEntries_data();
    void extractsNestedFilesWithAndWithoutFolderEntries();
    void symlinkOutsideThenFileDoesNotWriteOutside();
    void absoluteSymlinkThenFileDoesNotWriteOutside();
    void symlinkChainDoesNotOverwriteAFileOutside();
    void symlinkWithDotDotAfterANameIsRejected();
    void symlinkInsideTheFolderIsKept();
    void symlinksToLaterEntriesAreKept();
    void symlinkToAnExistingLinkOutsideIsRejected_data();
    void symlinkToAnExistingLinkOutsideIsRejected();
    void refusedArchiveLeavesNothingBehind();
    void entryOutsideTheFolderRefusesTheArchive_data();
    void entryOutsideTheFolderRefusesTheArchive();
    void entryForTheFolderItselfIsFine();
    void readOnlyFoldersAreExtractedAndCleanedUp();
    void danglingLinkIsReadAsWritten();
    void refusedArchiveKeepsWhatWasThereBefore();
    void refusedImportKeepsTheOldSaves();
    void modUpdateReplacesTheInstalledMod_data();
    void modUpdateReplacesTheInstalledMod();
    void refusedModIsNotCalledEmpty();
};

namespace {

QStringList messages;
QString typed_name;

QtCommon::QtProgressCallback Always() {
    return [](std::size_t, std::size_t) { return true; };
}

bool WriteFile(const QString& path, const QByteArray& data) {
    QFile file{path};
    return QDir{}.mkpath(QFileInfo{path}.path()) && file.open(QIODevice::WriteOnly) &&
           file.write(data) == data.size();
}

QByteArray ReadFile(const QString& path) {
    QFile file{path};
    return file.open(QIODevice::ReadOnly) ? file.readAll() : QByteArray("<missing>");
}

QStringList Tree(const QString& root) {
    QStringList result;
    QDirIterator it{root, QDir::AllEntries | QDir::Hidden | QDir::System | QDir::NoDotAndDotDot,
                    QDirIterator::Subdirectories};
    while (it.hasNext()) {
        result << QDir{root}.relativeFilePath(it.next());
    }
    result.sort();
    return result;
}

/// Points one of Lichii's folders at `path` for a test.
class ScopedEdenPath {
public:
    ScopedEdenPath(Common::FS::EdenPath which_, const QString& path)
        : which{which_}, previous{Common::FS::GetEdenPath(which_)} {
        QDir{}.mkpath(path);
        Common::FS::SetEdenPath(which, std::filesystem::path{path.toStdU16String()});
    }
    ~ScopedEdenPath() {
        std::error_code ec;
        std::filesystem::create_directories(previous, ec);
        Common::FS::SetEdenPath(which, previous);
    }

private:
    Common::FS::EdenPath which;
    std::filesystem::path previous;
};

/// Mods are unpacked in the system's temporary folder.
class ScopedTemporaryFolder {
public:
    explicit ScopedTemporaryFolder(const QString& path) : previous{qgetenv(Variable)} {
        QDir{}.mkpath(path);
        qputenv(Variable, QDir::toNativeSeparators(path).toLocal8Bit());
    }
    ~ScopedTemporaryFolder() {
        if (previous.isEmpty()) {
            qunsetenv(Variable);
        } else {
            qputenv(Variable, previous);
        }
    }

private:
#ifdef _WIN32
    static constexpr const char* Variable = "TMP";
#else
    static constexpr const char* Variable = "TMPDIR";
#endif
    QByteArray previous;
};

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

const QString GetTextInput(const QString&, const QString&, const QString& suggested) {
    return typed_name.isEmpty() ? suggested : typed_name;
}

} // namespace QtCommon::Frontend

void ZipExtractTest::extractsAnOrdinaryArchive() {
    QTemporaryDir temp;
    QVERIFY(temp.isValid());
    const QString zip = temp.filePath(QStringLiteral("a.zip"));
    QVERIFY(WriteZip(zip, {{"dir/file.txt", "hello", RegularFile}}));
    const QString out = temp.filePath(QStringLiteral("extract"));
    const QStringList result = QtCommon::Compress::extractDir(zip, out, Always());
    QCOMPARE(result.size(), 1);
    QFile file{out + QStringLiteral("/dir/file.txt")};
    QVERIFY(file.open(QIODevice::ReadOnly));
    QCOMPARE(file.readAll(), QByteArray("hello"));
}

void ZipExtractTest::symlinkOutsideThenFileDoesNotWriteOutside() {
    SKIP_WITHOUT_SYMLINKS();
    QTemporaryDir temp;
    QVERIFY(temp.isValid());
    QVERIFY(QDir{}.mkpath(temp.filePath(QStringLiteral("outside"))));
    const QString zip = temp.filePath(QStringLiteral("evil.zip"));
    // "link" points at the folder next to the extraction folder, then a file is written under it.
    QVERIFY(WriteZip(zip, {{"link", "../outside", Symlink},
                           {"link/evil.txt", "owned", RegularFile}}));
    const QString out = temp.filePath(QStringLiteral("extract"));
    const QStringList result = QtCommon::Compress::extractDir(zip, out, Always());
    QVERIFY(result.isEmpty());
    QVERIFY(!QFile::exists(temp.filePath(QStringLiteral("outside/evil.txt"))));
}

void ZipExtractTest::absoluteSymlinkThenFileDoesNotWriteOutside() {
    SKIP_WITHOUT_SYMLINKS();
    QTemporaryDir temp;
    QTemporaryDir target;
    QVERIFY(temp.isValid() && target.isValid());
    const QString zip = temp.filePath(QStringLiteral("evil.zip"));
    QVERIFY(WriteZip(zip, {{"abs", target.path().toStdString(), Symlink},
                           {"abs/evil.txt", "owned", RegularFile}}));
    const QString out = temp.filePath(QStringLiteral("extract"));
    const QStringList result = QtCommon::Compress::extractDir(zip, out, Always());
    QVERIFY(result.isEmpty());
    QVERIFY(!QFile::exists(target.filePath(QStringLiteral("evil.txt"))));
}

void ZipExtractTest::symlinkChainDoesNotOverwriteAFileOutside() {
    SKIP_WITHOUT_SYMLINKS();
    QTemporaryDir temp;
    QVERIFY(temp.isValid());
    const QString victim = temp.filePath(QStringLiteral("victim"));
    {
        QFile file{victim};
        QVERIFY(file.open(QIODevice::WriteOnly));
        file.write("original");
    }
    const QString zip = temp.filePath(QStringLiteral("evil.zip"));
    // "x" points at the extraction folder itself. "x/l" then looks like it stays inside
    // ("<folder>/x/../victim") but really sits in the folder and points one level above it.
    // Writing a regular file named "l" would follow that link onto the file outside.
    QVERIFY(WriteZip(zip, {{"x", ".", Symlink},
                           {"x/l", "../victim", Symlink},
                           {"l", "owned", RegularFile}}));
    const QString out = temp.filePath(QStringLiteral("extract"));
    const QStringList result = QtCommon::Compress::extractDir(zip, out, Always());
    QVERIFY(result.isEmpty());
    QFile file{victim};
    QVERIFY(file.open(QIODevice::ReadOnly));
    QCOMPARE(file.readAll(), QByteArray("original"));
}

void ZipExtractTest::symlinkWithDotDotAfterANameIsRejected() {
    SKIP_WITHOUT_SYMLINKS();
    QTemporaryDir temp;
    QVERIFY(temp.isValid());
    const QString zip = temp.filePath(QStringLiteral("evil.zip"));
    QVERIFY(WriteZip(zip, {{"d/file.txt", "data", RegularFile}, {"alias", "d/../d", Symlink}}));
    const QString out = temp.filePath(QStringLiteral("extract"));
    const QStringList result = QtCommon::Compress::extractDir(zip, out, Always());
    QVERIFY(result.isEmpty());
}

void ZipExtractTest::symlinkInsideTheFolderIsKept() {
    SKIP_WITHOUT_SYMLINKS();
    QTemporaryDir temp;
    QVERIFY(temp.isValid());
    const QString zip = temp.filePath(QStringLiteral("ok.zip"));
    QVERIFY(WriteZip(zip, {{"real/file.txt", "data", RegularFile}, {"alias", "real", Symlink}}));
    const QString out = temp.filePath(QStringLiteral("extract"));
    const QStringList result = QtCommon::Compress::extractDir(zip, out, Always());
    QCOMPARE(result.size(), 2);
    QVERIFY(QFileInfo{out + QStringLiteral("/alias")}.isSymLink());
}

void ZipExtractTest::extractsNestedFilesWithAndWithoutFolderEntries_data() {
    QTest::addColumn<bool>("folder_entries");
    QTest::newRow("with folder entries") << true;
    QTest::newRow("without folder entries") << false;
}

void ZipExtractTest::extractsNestedFilesWithAndWithoutFolderEntries() {
    QFETCH(bool, folder_entries);
    QTemporaryDir temp;
    QVERIFY(temp.isValid());
    std::vector<Entry> entries;
    if (folder_entries) {
        entries = {{"a/", "", Folder}, {"a/b/", "", Folder}, {"a/b/c/", "", Folder}};
    }
    entries.push_back({"a/b/c/deep.txt", "deep", RegularFile});
    entries.push_back({"a/top.txt", "top", RegularFile});
    const QString zip = temp.filePath(QStringLiteral("a.zip"));
    QVERIFY(WriteZip(zip, entries));
    const QString out = temp.filePath(QStringLiteral("extract"));
    const QStringList result = QtCommon::Compress::extractDir(zip, out, Always());
    QCOMPARE(result.size(), static_cast<qsizetype>(entries.size()));
    QCOMPARE(ReadFile(out + QStringLiteral("/a/b/c/deep.txt")), QByteArray("deep"));
    QCOMPARE(ReadFile(out + QStringLiteral("/a/top.txt")), QByteArray("top"));
}

void ZipExtractTest::symlinksToLaterEntriesAreKept() {
    SKIP_WITHOUT_SYMLINKS();
    QTemporaryDir temp;
    QVERIFY(temp.isValid());
    const QString zip = temp.filePath(QStringLiteral("framework.zip"));
    // A macOS framework, with its links ahead of what they lead to.
    QVERIFY(WriteZip(zip, {{"F/Lib", "Versions/Current/Lib", Symlink},
                           {"F/Versions/Current", "A", Symlink},
                           {"F/Versions/A/Lib", "code", RegularFile}}));
    const QString out = temp.filePath(QStringLiteral("extract"));
    QCOMPARE(QtCommon::Compress::extractDir(zip, out, Always()).size(), 3);
    QCOMPARE(ReadFile(out + QStringLiteral("/F/Lib")), QByteArray("code"));
}

void ZipExtractTest::symlinkToAnExistingLinkOutsideIsRejected_data() {
    QTest::addColumn<bool>("outside_exists");
    QTest::newRow("to a folder") << true;
    QTest::newRow("to nothing yet") << false;
}

void ZipExtractTest::symlinkToAnExistingLinkOutsideIsRejected() {
    SKIP_WITHOUT_SYMLINKS();
    QFETCH(bool, outside_exists);
    QTemporaryDir temp;
    QVERIFY(temp.isValid());
    const QString out = temp.filePath(QStringLiteral("extract"));
    QVERIFY(QDir{}.mkpath(out));
    if (outside_exists) {
        QVERIFY(QDir{}.mkpath(temp.filePath(QStringLiteral("outside"))));
    }
    QVERIFY(QFile::link(QStringLiteral("../outside"), out + QStringLiteral("/bridge")));
    const QString zip = temp.filePath(QStringLiteral("evil.zip"));
    QVERIFY(WriteZip(zip, {{"alias", "bridge/x", Symlink}}));
    QVERIFY(QtCommon::Compress::extractDir(zip, out, Always()).isEmpty());
    QCOMPARE(Tree(out), QStringList{QStringLiteral("bridge")});
}

void ZipExtractTest::refusedArchiveLeavesNothingBehind() {
    SKIP_WITHOUT_SYMLINKS();
    QTemporaryDir temp;
    QVERIFY(temp.isValid());
    const QString zip = temp.filePath(QStringLiteral("evil.zip"));
    QVERIFY(WriteZip(zip, {{"dir/", "", Folder},
                           {"dir/file.txt", "data", RegularFile},
                           {"made/on/the/way.txt", "data", RegularFile},
                           {"alias", "dir", Symlink},
                           {"link", "/", Symlink}}));
    const QString out = temp.filePath(QStringLiteral("extract"));
    QVERIFY(QtCommon::Compress::extractDir(zip, out, Always()).isEmpty());
    QCOMPARE(Tree(temp.path()), QStringList{QStringLiteral("evil.zip")});
}

void ZipExtractTest::entryOutsideTheFolderRefusesTheArchive_data() {
    QTest::addColumn<QString>("name");
    QTest::newRow("parent") << QStringLiteral("../outside.txt");
    QTest::newRow("parent after a name") << QStringLiteral("dir/../../outside.txt");
    QTest::newRow("sibling with the same start") << QStringLiteral("../extract2/outside.txt");
}

void ZipExtractTest::entryOutsideTheFolderRefusesTheArchive() {
    QFETCH(QString, name);
    QTemporaryDir temp;
    QVERIFY(temp.isValid());
    const QString zip = temp.filePath(QStringLiteral("evil.zip"));
    QVERIFY(WriteZip(zip, {{"dir/file.txt", "data", RegularFile},
                           {name.toStdString(), "data", RegularFile}}));
    const QString out = temp.filePath(QStringLiteral("extract"));
    QVERIFY(QtCommon::Compress::extractDir(zip, out, Always()).isEmpty());
    QCOMPARE(Tree(temp.path()), QStringList{QStringLiteral("evil.zip")});
}

void ZipExtractTest::entryForTheFolderItselfIsFine() {
    QTemporaryDir temp;
    QVERIFY(temp.isValid());
    const QString zip = temp.filePath(QStringLiteral("a.zip"));
    QVERIFY(WriteZip(zip, {{"./", "", Folder}, {"./file.txt", "data", RegularFile}}));
    const QString out = temp.filePath(QStringLiteral("extract"));
    QCOMPARE(QtCommon::Compress::extractDir(zip, out, Always()).size(), 1);
    QCOMPARE(ReadFile(out + QStringLiteral("/file.txt")), QByteArray("data"));
}

void ZipExtractTest::readOnlyFoldersAreExtractedAndCleanedUp() {
    SKIP_WITHOUT_SYMLINKS();
    QTemporaryDir temp;
    QVERIFY(temp.isValid());
    std::vector<Entry> entries{{"late/file.txt", "data", RegularFile},
                               {"late/", "", ReadOnlyFolder},
                               {"dir/", "", ReadOnlyFolder},
                               {"dir/file.txt", "data", RegularFile}};
    const QString zip = temp.filePath(QStringLiteral("a.zip"));
    const QString out = temp.filePath(QStringLiteral("extract"));
    QVERIFY(WriteZip(zip, entries));
    QCOMPARE(QtCommon::Compress::extractDir(zip, out, Always()).size(), 4);
    QCOMPARE(ReadFile(out + QStringLiteral("/dir/file.txt")), QByteArray("data"));
    QVERIFY(QDir{out}.removeRecursively());

    entries.push_back({"link", "/", Symlink});
    QVERIFY(WriteZip(zip, entries));
    QVERIFY(QtCommon::Compress::extractDir(zip, out, Always()).isEmpty());
    QCOMPARE(Tree(temp.path()), QStringList{QStringLiteral("a.zip")});
}

void ZipExtractTest::danglingLinkIsReadAsWritten() {
    SKIP_WITHOUT_SYMLINKS();
    QTemporaryDir temp;
    QVERIFY(temp.isValid());
    const QString out = temp.filePath(QStringLiteral("extract"));
    QVERIFY(QDir{}.mkpath(out));
    QVERIFY(QFile::link(QStringLiteral("."), out + QStringLiteral("/x")));
    QVERIFY(QFile::link(QStringLiteral("x/../outside"), out + QStringLiteral("/bridge")));
    const QString zip = temp.filePath(QStringLiteral("evil.zip"));
    QVERIFY(WriteZip(zip, {{"alias", "bridge", Symlink}}));
    QVERIFY(QtCommon::Compress::extractDir(zip, out, Always()).isEmpty());
}

void ZipExtractTest::refusedArchiveKeepsWhatWasThereBefore() {
    SKIP_WITHOUT_SYMLINKS();
    QTemporaryDir temp;
    QVERIFY(temp.isValid());
    const QString out = temp.filePath(QStringLiteral("extract"));
    QVERIFY(QDir{}.mkpath(out + QStringLiteral("/empty")));
    QVERIFY(WriteFile(out + QStringLiteral("/dir/mine.txt"), "mine"));
    QVERIFY(WriteFile(out + QStringLiteral("/dir/both.txt"), "mine"));
    const QStringList before = Tree(out);
    const QString zip = temp.filePath(QStringLiteral("evil.zip"));
    QVERIFY(WriteZip(zip, {{"empty/", "", Folder},
                           {"dir/", "", Folder},
                           {"dir/both.txt", "new", RegularFile},
                           {"dir/new.txt", "new", RegularFile},
                           {"link", "/", Symlink}}));
    QVERIFY(QtCommon::Compress::extractDir(zip, out, Always()).isEmpty());
    QCOMPARE(Tree(out), before);
    QCOMPARE(ReadFile(out + QStringLiteral("/dir/mine.txt")), QByteArray("mine"));
}

void ZipExtractTest::refusedImportKeepsTheOldSaves() {
    SKIP_WITHOUT_SYMLINKS();
    using namespace FrontendCommon::DataManager;
    QTemporaryDir temp;
    QVERIFY(temp.isValid());
    const ScopedEdenPath saves{Common::FS::EdenPath::SaveDir,
                               temp.filePath(QStringLiteral("save"))};
    const QString target =
        QString::fromStdU16String(GetDataDir(DataDir::Saves, "user").u16string());
    QVERIFY(WriteFile(target + QStringLiteral("/game/slot.dat"), "old save"));
    const QString zip = temp.filePath(QStringLiteral("saves.zip"));
    const auto import = [&zip] {
        return AtomicReplaceDataDir(
            DataDir::Saves, "user", [&zip](const std::filesystem::path& staging) {
                return !QtCommon::Compress::extractDir(
                            zip, QString::fromStdU16String(staging.u16string()), Always())
                            .isEmpty();
            });
    };

    QVERIFY(WriteZip(zip, {{"game/", "", Folder},
                           {"game/slot.dat", "new save", RegularFile},
                           {"link", "/", Symlink}}));
    QVERIFY(!import());
    QCOMPARE(ReadFile(target + QStringLiteral("/game/slot.dat")), QByteArray("old save"));
    QCOMPARE(Tree(QFileInfo{target}.path()),
             (QStringList{QStringLiteral("user"), QStringLiteral("user/game"),
                          QStringLiteral("user/game/slot.dat")}));

    QVERIFY(WriteZip(zip, {{"game/slot.dat", "new save", RegularFile}}));
    QVERIFY(import());
    QCOMPARE(ReadFile(target + QStringLiteral("/game/slot.dat")), QByteArray("new save"));
}

void ZipExtractTest::modUpdateReplacesTheInstalledMod_data() {
    QTest::addColumn<QString>("name");
    QTest::newRow("suggested name") << QString{};
    QTest::newRow("typed name") << QStringLiteral("Better Textures");
}

void ZipExtractTest::modUpdateReplacesTheInstalledMod() {
    QFETCH(QString, name);
    QTemporaryDir temp;
    QVERIFY(temp.isValid());
    const ScopedEdenPath load{Common::FS::EdenPath::LoadDir,
                              temp.filePath(QStringLiteral("load"))};
    const ScopedTemporaryFolder temporary{temp.filePath(QStringLiteral("tmp"))};
    // The app makes the game's folder when it lists the add-ons.
    const QString installed = temp.filePath(QStringLiteral("load/0100000000001000/"));
    QVERIFY(QDir{}.mkpath(installed));
    typed_name = name;
    messages.clear();
    const QString zip = temp.filePath(QStringLiteral("mod.zip"));
    for (const char* const version : {"v1", "v2"}) {
        QVERIFY(WriteZip(zip, {{"romfs/", "", ReadOnlyFolder},
                               {"romfs/data/text.txt", version, RegularFile}}));
        const QString extracted = QtCommon::Mod::ExtractMod(zip);
        QVERIFY2(!extracted.isEmpty(), qPrintable(messages.join(QLatin1Char(' '))));
        QString install_name;
        const QStringList mods =
            QtCommon::Mod::GetModFolders(extracted, QStringLiteral("mod"), install_name);
        QCOMPARE(mods.size(), 1);
        QCOMPARE(FrontendCommon::InstallMod(mods.front().toStdString(), 0x0100000000001000,
                                            install_name.toStdString()),
                 FrontendCommon::Success);
        QCOMPARE(ReadFile(installed + install_name +
                          QStringLiteral("/romfs/data/text.txt")),
                 QByteArray(version));
    }
    QCOMPARE(messages, QStringList{});
}

void ZipExtractTest::refusedModIsNotCalledEmpty() {
    SKIP_WITHOUT_SYMLINKS();
    QTemporaryDir temp;
    QVERIFY(temp.isValid());
    const ScopedTemporaryFolder temporary{temp.filePath(QStringLiteral("tmp"))};
    messages.clear();
    const QString zip = temp.filePath(QStringLiteral("evil.zip"));
    QVERIFY(WriteZip(zip, {{"romfs/text.txt", "data", RegularFile}, {"link", "/", Symlink}}));
    QVERIFY(QtCommon::Mod::ExtractMod(zip).isEmpty());
    QCOMPARE(messages.size(), 1);
    QVERIFY2(!messages.front().contains(QStringLiteral("is empty")), qPrintable(messages.front()));
}

QTEST_APPLESS_MAIN(ZipExtractTest)
#include "zip_extract.moc"
