// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "compress.h"
#include "quazipfileinfo.h"

#include <filesystem>
#include <system_error>
#include <utility>
#include <vector>

#include <QDirIterator>
#include <quazipfile.h>

/** This is a modified version of JlCompress **/
namespace QtCommon::Compress {

bool compressDir(QString fileCompressed, QString dir, const Options& options,
                 QtCommon::QtProgressCallback callback) {
    // Opening the zip replaces an earlier one, so check that there is something to put in it first.
    if (!QDir(dir).exists()) {
        return false;
    }

    // Create zip
    QuaZip zip(fileCompressed);
    QDir().mkpath(QFileInfo(fileCompressed).absolutePath());
    if (!zip.open(QuaZip::mdCreate)) {
        QFile::remove(fileCompressed);
        return false;
    }

    // See how big the overall fs structure is
    // good approx. of total progress
    // TODO(crueter): QDirListing impl... or fs::recursive_dir_iterator
    QDirIterator iter(dir, QDir::NoDotAndDotDot | QDir::Hidden | QDir::Files,
                      QDirIterator::Subdirectories);

    std::size_t total = 0;
    while (iter.hasNext()) {
        total += iter.nextFileInfo().size();
    }

    std::size_t progress = 0;
    callback(total, progress);

    // Add the files and subdirectories
    if (!compressSubDir(&zip, dir, dir, options, total, progress, callback)) {
        QFile::remove(fileCompressed);
        return false;
    }

    // Close zip
    zip.close();
    if (zip.getZipError() != 0) {
        QFile::remove(fileCompressed);
        return false;
    }

    return true;
}

bool compressSubDir(QuaZip* zip, QString dir, QString origDir, const Options& options,
                    std::size_t total, std::size_t& progress, QtProgressCallback callback) {
    // zip: object where to add the file
    // dir: current real directory
    // origDir: original real directory
    // (path(dir)-path(origDir)) = path inside the zip object

    if (!zip)
        return false;
    if (zip->getMode() != QuaZip::mdCreate && zip->getMode() != QuaZip::mdAppend &&
        zip->getMode() != QuaZip::mdAdd)
        return false;

    QDir directory(dir);
    if (!directory.exists())
        return false;

    QDir origDirectory(origDir);
    if (dir != origDir) {
        QuaZipFile dirZipFile(zip);
        std::unique_ptr<QuaZipNewInfo> qzni;
        qzni = std::make_unique<QuaZipNewInfo>(
            origDirectory.relativeFilePath(dir) + QLatin1String("/"), dir);
        if (!dirZipFile.open(QIODevice::WriteOnly, *qzni, nullptr, 0, 0)) {
            return false;
        }
        dirZipFile.close();
    }

    // For each subfolder
    QFileInfoList subfiles =
        directory.entryInfoList(QDir::AllDirs | QDir::NoDotAndDotDot | QDir::Hidden | QDir::Dirs);
    for (const auto& file : std::as_const(subfiles)) {
        if (!compressSubDir(zip, file.absoluteFilePath(), origDir, options, total, progress,
                            callback)) {
            return false;
        }
    }

    // For each file in directory
    QFileInfoList files = directory.entryInfoList(QDir::Hidden | QDir::Files);
    for (const auto& file : std::as_const(files)) {
        // If it's not a file or it's the compressed file being created
        if (!file.isFile() || file.absoluteFilePath() == zip->getZipName())
            continue;

        // Create relative name for the compressed file
        QString filename = origDirectory.relativeFilePath(file.absoluteFilePath());

        // Compress the file
        if (!compressFile(zip, file.absoluteFilePath(), filename, options, total, progress,
                          callback)) {
            return false;
        }
    }

    return true;
}

bool compressFile(QuaZip* zip, QString fileName, QString fileDest, const Options& options,
                  std::size_t total, std::size_t& progress, QtCommon::QtProgressCallback callback) {
    // zip: object where to add the file
    // fileName: real file name
    // fileDest: file name inside the zip object

    if (!zip)
        return false;
    if (zip->getMode() != QuaZip::mdCreate && zip->getMode() != QuaZip::mdAppend &&
        zip->getMode() != QuaZip::mdAdd)
        return false;

    QuaZipFile outFile(zip);
    if (options.getDateTime().isNull()) {
        if (!outFile.open(QIODevice::WriteOnly, QuaZipNewInfo(fileDest, fileName), nullptr, 0,
                          options.getCompressionMethod(), options.getCompressionLevel()))
            return false;
    } else {
        if (!outFile.open(QIODevice::WriteOnly, QuaZipNewInfo(fileDest, fileName), nullptr, 0,
                          options.getCompressionMethod(), options.getCompressionLevel()))
            return false;
    }

    QFileInfo input(fileName);
    if (quazip_is_symlink(input)) {
        // Not sure if we should use any specialized codecs here.
        // After all, a symlink IS just a byte array. And
        // this is mostly for Linux, where UTF-8 is ubiquitous these days.
        QString path = quazip_symlink_target(input);
        QString relativePath = input.dir().relativeFilePath(path);
        outFile.write(QFile::encodeName(relativePath));
    } else {
        QFile inFile;
        inFile.setFileName(fileName);
        if (!inFile.open(QIODevice::ReadOnly)) {
            return false;
        }
        if (!copyData(inFile, outFile, total, progress, callback) ||
            outFile.getZipError() != UNZ_OK) {
            return false;
        }
        inFile.close();
    }

    outFile.close();
    return outFile.getZipError() == UNZ_OK;
}

bool copyData(QIODevice& inFile, QIODevice& outFile, std::size_t total, std::size_t& progress,
              QtProgressCallback callback) {
    while (!inFile.atEnd()) {
        char buf[4096];
        qint64 readLen = inFile.read(buf, 4096);
        if (readLen <= 0)
            return false;
        if (outFile.write(buf, readLen) != readLen)
            return false;

        progress += readLen;
        if (!callback(total, progress)) {
            return false;
        }
    }
    return true;
}

QStringList extractDir(QString fileCompressed, QString dir, QtCommon::QtProgressCallback callback) {
    // Open zip
    QuaZip zip(fileCompressed);
    return extractDir(zip, dir, callback);
}

namespace {

// A symlink in an archive is only kept when it points inside the extraction folder, and a file is
// only written when the folder that will hold it really is inside it too. Otherwise an entry could
// link to a folder outside and a later entry would write through it.

bool IsInside(const QString& path, const QString& root) {
    // Only the root of a file system or a drive ends with a slash.
    return path == root ||
           path.startsWith(root.endsWith(QLatin1Char('/')) ? root : root + QLatin1Char('/'));
}

/// "dir/../x" depends on what "dir" really is; only allow ".." at the start of a link's target.
bool HasParentAfterName(const QString& target) {
    bool seen_name = false;
    for (const QString& part : target.split(QLatin1Char('/'), Qt::SkipEmptyParts)) {
        if (part == QLatin1String("..")) {
            if (seen_name) {
                return true;
            }
        } else if (part != QLatin1String(".")) {
            seen_name = true;
        }
    }
    return false;
}

/// The path without symlinks, or an empty string if it is not inside the extraction root. What does
/// not exist yet is appended to its nearest existing parent. A link to something that does not
/// exist yet is followed, as an archive can hold a link before what it leads to.
QString RealPathInside(QString path, const QString& root_canonical) {
    constexpr int MaxLinks = 40;
    QString missing;
    for (int links = 0; links <= MaxLinks;) {
        const QFileInfo info(path);
        if (info.exists()) {
            const QString canonical = info.canonicalFilePath();
            return IsInside(canonical, root_canonical)
                       ? QDir::cleanPath(canonical + QLatin1Char('/') + missing)
                       : QString();
        }
        if (info.isSymLink()) {
            // Read the target as it is written: symLinkTarget() cleans "dir/../x" up to "x".
            std::error_code ec;
            const auto raw =
                std::filesystem::read_symlink(std::filesystem::path{path.toStdU16String()}, ec);
            const QString target = QString::fromStdU16String(raw.generic_u16string());
            if (ec || HasParentAfterName(target)) {
                return QString();
            }
            // It counts from the folder the link is really in.
            const QDir parent(QFileInfo(info.path()).canonicalFilePath());
            path = QDir::cleanPath(parent.absoluteFilePath(target));
            ++links;
            continue;
        }
        if (info.path() == path) {
            return QString();
        }
        missing = info.fileName() + QLatin1Char('/') + missing;
        path = info.path();
    }
    return QString();
}

bool SymlinkTargetInside(const QString& resolved_parent, const QString& target,
                         const QString& root_canonical) {
    if (target.isEmpty() || QDir::isAbsolutePath(target) || HasParentAfterName(target)) {
        return false;
    }
    const QString resolved = QDir::cleanPath(resolved_parent + QLatin1Char('/') + target);
    return !RealPathInside(resolved, root_canonical).isEmpty();
}

/// Adds the folders missing above `path`, outermost first, then `path` if it is missing.
void NoteMissing(const QString& path, QStringList& created) {
    QStringList missing;
    for (QString cur = path;; cur = QFileInfo(cur).path()) {
        const QFileInfo info(cur);
        if (info.exists() || info.isSymLink() || info.path() == cur) {
            break;
        }
        missing.prepend(cur);
    }
    created += missing;
}

/// Removes what an extraction made, the contents of a folder before the folder.
void RemoveCreated(const QStringList& created) {
    for (auto it = created.crbegin(); it != created.crend(); ++it) {
        const QFileInfo info(*it);
        if (info.isDir() && !info.isSymLink()) {
            QDir().rmdir(*it);
        } else {
            QFile::remove(*it);
        }
    }
}

} // namespace

QStringList extractDir(QuaZip& zip, const QString& dir, QtCommon::QtProgressCallback callback) {
    if (!zip.open(QuaZip::mdUnzip)) {
        return QStringList();
    }
    QString cleanDir = QDir::cleanPath(dir);
    QDir directory(cleanDir);
    QString absCleanDir = directory.absolutePath();
    if (!absCleanDir.endsWith(QLatin1Char('/'))) // It only ends with / if it's the FS root.
        absCleanDir += QLatin1Char('/');
    QStringList extracted;
    if (!zip.goToFirstFile()) {
        return QStringList();
    }

    std::size_t total = 0;
    for (const QuaZipFileInfo64& info : zip.getFileInfoList64()) {
        total += info.uncompressedSize;
    }

    std::size_t progress = 0;
    callback(total, progress);

    QStringList created;
    const QString rootPath = QDir::cleanPath(absCleanDir);
    NoteMissing(rootPath, created);
    QDir().mkpath(absCleanDir);
    const QString rootCanonical = QDir(absCleanDir).canonicalPath();
    if (rootCanonical.isEmpty()) {
        RemoveCreated(created);
        return QStringList();
    }

    // Set at the end: a read-only folder would keep its own files from being written or removed.
    std::vector<std::pair<QString, QFile::Permissions>> folderPermissions;
    const auto extractEntry = [&](const QString& absFilePath, const QString& absCleanPath) {
        const QString resolvedParent =
            RealPathInside(QFileInfo(absCleanPath).path(), rootCanonical);
        // Also refuse to write over an existing symlink: opening it would follow it.
        if (resolvedParent.isEmpty() || QFileInfo(absCleanPath).isSymLink()) {
            return false;
        }
        QuaZipFileInfo64 entryInfo;
        if (zip.getCurrentFileInfo(&entryInfo) && entryInfo.isSymbolicLink()) {
            QuaZipFile linkFile(&zip);
            if (!linkFile.open(QIODevice::ReadOnly) || entryInfo.uncompressedSize > 4096 ||
                !SymlinkTargetInside(resolvedParent, QFile::decodeName(linkFile.readAll()),
                                     rootCanonical)) {
                return false;
            }
        }
        NoteMissing(absCleanPath, created);
        if (!extractFile(&zip, QLatin1String(""), absFilePath, total, progress, callback)) {
            return false;
        }
        if (absFilePath.endsWith(QLatin1Char('/')) && entryInfo.getPermissions() != 0) {
            folderPermissions.emplace_back(absCleanPath, entryInfo.getPermissions());
        }
        return true;
    };

    do {
        const QString name = zip.getCurrentFileName();
        const QString absCleanPath = QDir::cleanPath(directory.absoluteFilePath(name));
        if (absCleanPath == rootPath) {
            continue;
        }
        // A folder's entry ends with a slash, which cleanPath drops.
        const QString absFilePath =
            name.endsWith(QLatin1Char('/')) ? absCleanPath + QLatin1Char('/') : absCleanPath;
        if (!absCleanPath.startsWith(absCleanDir) || !extractEntry(absFilePath, absCleanPath)) {
            RemoveCreated(created);
            return QStringList();
        }
        extracted.append(absFilePath);
    } while (zip.goToNextFile());

    // Close zip
    zip.close();
    if (zip.getZipError() != 0) {
        RemoveCreated(created);
        return QStringList();
    }

    // The owner keeps access, or the folder could not be copied or deleted afterwards.
    for (const auto& [path, permissions] : folderPermissions) {
        QFile(path).setPermissions(permissions | QFile::ReadOwner | QFile::WriteOwner |
                                   QFile::ExeOwner);
    }

    return extracted;
}

bool extractFile(QuaZip* zip, QString fileName, QString fileDest, std::size_t total,
                 std::size_t& progress, QtCommon::QtProgressCallback callback) {
    // zip: object where to add the file
    // filename: real file name
    // fileincompress: file name of the compressed file

    if (!zip)
        return false;
    if (zip->getMode() != QuaZip::mdUnzip)
        return false;

    if (!fileName.isEmpty())
        zip->setCurrentFile(fileName);
    QuaZipFile inFile(zip);
    if (!inFile.open(QIODevice::ReadOnly) || inFile.getZipError() != UNZ_OK)
        return false;

    // Check existence of resulting file
    QDir curDir;
    if (fileDest.endsWith(QLatin1String("/"))) {
        if (!curDir.mkpath(fileDest)) {
            return false;
        }
    } else {
        if (!curDir.mkpath(QFileInfo(fileDest).absolutePath())) {
            return false;
        }
    }

    QuaZipFileInfo64 info;
    if (!zip->getCurrentFileInfo(&info))
        return false;

    QFile::Permissions srcPerm = info.getPermissions();
    if (fileDest.endsWith(QLatin1String("/")) && QFileInfo(fileDest).isDir()) {
        return true;
    }

    if (info.isSymbolicLink()) {
        QString target = QFile::decodeName(inFile.readAll());
        return QFile::link(target, fileDest);
    }

    // Open resulting file
    QFile outFile;
    outFile.setFileName(fileDest);
    if (!outFile.open(QIODevice::WriteOnly))
        return false;

    // Copy data
    if (!copyData(inFile, outFile, total, progress, callback) || inFile.getZipError() != UNZ_OK) {
        return false;
    }
    outFile.close();

    // Close file
    inFile.close();
    if (inFile.getZipError() != UNZ_OK) {
        return false;
    }

    if (srcPerm != 0) {
        outFile.setPermissions(srcPerm);
    }
    return true;
}

} // namespace QtCommon::Compress
