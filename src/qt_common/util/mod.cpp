// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <filesystem>
#include <system_error>
#include <QCoreApplication>
#include "common/fs/fs_util.h"
#include "frontend_common/mod_manager.h"
#include "compress.h"
#include "mod.h"
#include "qt_common/abstract/frontend.h"

namespace QtCommon::Mod {

namespace {
// lupdate and the language files have this file's tr() calls under "QtCommon::Mod":
// translate them there.
QString tr(const char* text) {
    return QCoreApplication::translate("QtCommon::Mod", text);
}
} // namespace
static QStringList GetModFoldersImpl(const QString& root, const QString& fallbackName,
                                     QString& install_name) {
    namespace fs = std::filesystem;

    const auto std_root = root.toStdString();

    auto paths = FrontendCommon::GetModFolder(std_root);

    // multi mod zip
    if (paths.size() > 1) {
        // We just have to assume it's properly formed here.
        // If not, you're out of luck.
        QStringList qpaths;
        for (const fs::path& path : paths) {
            qpaths << QString::fromStdU16String(path.u16string());
        }

        return qpaths;
    }
    // either frontend didn't detect any romfs/exefs, or is a single-mod zip
    else {
        fs::path std_path;
        if (!paths.empty())
            std_path = paths[0];

        QString default_name;

        // If this is an atmosphere-packed mod, the default name will end up as the game's title ID.
        // So in this case ignore it and use the zip name instead
        if (!paths.empty() && std_path.u16string().find(u"atmosphere") == std::u16string::npos)
            default_name = QString::fromStdU16String(std_path.filename().u16string());
        else if (!fallbackName.isEmpty())
            default_name = fallbackName;
        else
            default_name = root.split(QLatin1Char('/')).last();

        const QString name =
            QtCommon::Frontend::GetTextInput(tr("Mod Name"), tr("What should this mod be called?"),
                                             default_name)
                .trimmed();

        if (name.isEmpty())
            return {};

        // The name becomes the name of a folder, here and where the mod is installed.
        if (!FrontendCommon::IsModName(name.toStdString())) {
            QtCommon::Frontend::Critical(
                tr("Mod Name"),
                tr("A mod's name becomes the name of its folder, so it cannot be . or .., contain "
                   "/ or \\, or, on Windows, contain : or end with a period."));
            return {};
        }
        install_name = name;

        // if std_path is empty, frontend_common could not determine mod type and/or name.
        // so we have to prompt the user and set up the structure ourselves
        if (paths.empty()) {
            // TODO: Carboxyl impl.
            const QStringList choices = {
                tr("RomFS"),
                tr("ExeFS/Patch"),
                tr("Cheat"),
            };

            int choice = QtCommon::Frontend::Choice(
                tr("Mod Type"),
                tr("Could not detect mod type automatically. Please manually "
                   "specify the type of mod you downloaded.\n\nMost mods are RomFS mods, but "
                   "patches "
                   "(.pchtxt) are typically ExeFS mods."),
                choices);

            std::string to_make;

            switch (choice) {
            case 0:
                to_make = "romfs";
                break;
            case 1:
                to_make = "exefs";
                break;
            case 2:
                to_make = "cheats";
                break;
            default:
                return {};
            }

            // now make a temp directory...
            const auto mod_dir = fs::temp_directory_path() / "eden" / "mod" / name.toStdU16String();
            const auto tmp = mod_dir / to_make;
            std::error_code ec;
            fs::remove_all(mod_dir, ec);
            if (!fs::create_directories(tmp, ec)) {
                LOG_ERROR(Frontend, "Failed to create temporary directory {}",
                          Common::FS::PathToUTF8String(tmp));
                return {};
            }

            std_path = mod_dir;

            // ... and copy everything from the root to the temp dir
            for (const auto& entry : fs::directory_iterator(fs::path{root.toStdU16String()})) {
                const auto target = tmp / entry.path().filename();

                fs::copy(entry.path(), target,
                         fs::copy_options::recursive | fs::copy_options::overwrite_existing);
            }
        }

        return {QString::fromStdU16String(std_path.u16string())};
    }
}

// The folder scan copies and renames on disk, and any failure there threw the exception out
// of a Qt slot. Report it like the other mod install failures instead.
QStringList GetModFolders(const QString& root, const QString& fallbackName, QString& install_name) {
    try {
        return GetModFoldersImpl(root, fallbackName, install_name);
    } catch (const std::filesystem::filesystem_error& exception) {
        QtCommon::Frontend::Critical(tr("Mod Install Failed"),
                                     tr("Could not read the mod folder.\n%1")
                                         .arg(QString::fromLocal8Bit(exception.what())));
        return {};
    }
}

// TODO(crueter): Make this a common extract_to_tmp func
static const QString ExtractModImpl(const QString& path) {
    namespace fs = std::filesystem;
    fs::path tmp{fs::temp_directory_path() / "eden" / "unzip_mod"};
    std::error_code ec;
    fs::remove_all(tmp, ec);
    if (!fs::create_directories(tmp, ec)) {
        QtCommon::Frontend::Critical(tr("Mod Extract Failed"),
                                    tr("Failed to create temporary directory %1")
                                        .arg(QString::fromStdString(tmp.string())));
        return QString();
    }

    QString qCacheDir = QString::fromStdString(tmp.string());

    // The in-tree extractor refuses symlinks and writes that leave the target folder.
    QStringList result = Compress::extractDir(
        path, qCacheDir, [](std::size_t, std::size_t) { return true; });
    if (result.isEmpty()) {
        QtCommon::Frontend::Critical(tr("Mod Extract Failed"),
                                     tr("Could not unpack %1.\nIt may be empty or damaged, or "
                                        "contain links that lead outside its folder.")
                                         .arg(path));
        return QString();
    }

    return qCacheDir;
}

const QString ExtractMod(const QString& path) {
    try {
        return ExtractModImpl(path);
    } catch (const std::filesystem::filesystem_error& exception) {
        QtCommon::Frontend::Critical(tr("Mod Extract Failed"),
                                     tr("Could not unpack the mod archive.\n%1")
                                         .arg(QString::fromLocal8Bit(exception.what())));
        return QString();
    }
}

} // namespace QtCommon::Mod
