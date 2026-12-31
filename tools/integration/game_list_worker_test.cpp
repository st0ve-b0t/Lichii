// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// A cold scan adds each game's row, and its path for HOME, as soon as it is read, and says the
// content provider is complete before the last row, so a game can start while the rest are read.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <iostream>
#include <map>
#include <memory>
#include <mutex>
#include <source_location>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include <QApplication>
#include <QDir>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QFile>
#include <QPainter>
#include <QTemporaryDir>
#include <QThread>
#include <QThreadPool>
#include <QTimer>
#include <QtEndian>

#include <fmt/format.h>
#include <zstd.h>

#include "common/fs/path_util.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/file_sys/fssystem/fssystem_nca_header.h"
#include "core/file_sys/nca_metadata.h"
#include "core/file_sys/patch_manager.h"
#include "core/file_sys/registered_cache.h"
#include "core/file_sys/romfs.h"
#include "core/file_sys/submission_package.h"
#include "core/file_sys/vfs/vfs_real.h"
#include "core/file_sys/vfs/vfs_vector.h"
#include "core/hle/service/acc/profile_manager.h"
#include "core/hle/service/filesystem/filesystem.h"
#include "frontend_common/play_time_manager.h"
#include "qt_common/abstract/file_picker.h"
#include "qt_common/abstract/frontend.h"
#include "qt_common/abstract/progress.h"
#include "qt_common/config/uisettings.h"
#include "qt_common/game_list/game_list_p.h"
#include "qt_common/game_list/model.h"
#include "qt_common/qt_common.h"
#include "qt_common/util/content.h"
#include "qt_common/util/game.h"

#if !defined(QT_STATICPLUGIN) || defined(__APPLE__)
#define VMA_IMPLEMENTATION
#include "video_core/vulkan_common/vma.h"
#endif

#undef CreateFile
#undef DeleteFile
#undef CreateDirectory

namespace {

using namespace FileSys;
using Files = std::vector<std::pair<std::string, std::vector<u8>>>;

void Check(bool condition, std::source_location location = std::source_location::current()) {
    if (!condition) {
        std::cerr << "Game-list worker regression failed at line " << location.line() << '\n';
        std::exit(1);
    }
}

template <typename T>
void Put(std::vector<u8>& out, std::size_t offset, const T& value) {
    if (out.size() < offset + sizeof(T)) {
        out.resize(offset + sizeof(T));
    }
    std::memcpy(out.data() + offset, &value, sizeof(T));
}

std::vector<u8> MakePfs0(const Files& files) {
    std::string strtab;
    for (const auto& file : files) {
        strtab += file.first;
        strtab += '\0';
    }
    std::vector<u8> out;
    Put(out, 0, Common::MakeMagic('P', 'F', 'S', '0'));
    Put(out, 4, static_cast<u32>(files.size()));
    Put(out, 8, static_cast<u32>(strtab.size()));
    out.resize(0x10 + files.size() * 0x18);
    u64 offset = 0;
    u32 name = 0;
    for (std::size_t i = 0; i < files.size(); ++i) {
        Put(out, 0x10 + i * 0x18, offset);
        Put(out, 0x10 + i * 0x18 + 8, static_cast<u64>(files[i].second.size()));
        Put(out, 0x10 + i * 0x18 + 0x10, name);
        offset += files[i].second.size();
        name += static_cast<u32>(files[i].first.size() + 1);
    }
    out.insert(out.end(), strtab.begin(), strtab.end());
    for (const auto& file : files) {
        out.insert(out.end(), file.second.begin(), file.second.end());
    }
    return out;
}

// A decrypted NCA, which opens without keys, with one PartitionFs section.
std::vector<u8> MakeNca(u64 title_id, NcaHeader::ContentType type, const std::vector<u8>& pfs) {
    std::vector<u8> bytes(0xC00);
    NcaHeader header{};
    header.magic = NcaHeader::MagicDecrypted;
    header.content_type = type;
    header.program_id = title_id;
    header.sdk_addon_version = 0x000C0000;
    header.fs_info[0].start_sector = 6;
    header.fs_info[0].end_sector = 6 + static_cast<u32>((pfs.size() + 0x1FF) / 0x200);
    NcaFsHeader fs{};
    fs.version = 2;
    fs.fs_type = NcaFsHeader::FsType::PartitionFs;
    fs.hash_type = NcaFsHeader::HashType::None;
    fs.encryption_type = NcaFsHeader::EncryptionType::None;
    Put(bytes, 0, header);
    Put(bytes, sizeof(header), fs);
    bytes.insert(bytes.end(), pfs.begin(), pfs.end());
    bytes.resize(std::size_t{header.fs_info[0].end_sector} * 0x200);
    return bytes;
}

// The NCA as a solid NCZ: the header as is, then one zstd frame of the rest.
std::vector<u8> MakeSolidNcz(const std::vector<u8>& nca) {
    constexpr std::size_t Header = 0x4000;
    std::vector<u8> out(nca.begin(), nca.begin() + Header);
    const std::array<u8, 8> magic{'N', 'C', 'Z', 'S', 'E', 'C', 'T', 'N'};
    out.insert(out.end(), magic.begin(), magic.end());
    Put(out, out.size(), u64{1});
    Put(out, out.size(), u64{Header});
    Put(out, out.size(), static_cast<u64>(nca.size() - Header));
    Put(out, out.size(), u64{1});
    out.resize(out.size() + 0x28);
    std::vector<u8> frame(ZSTD_compressBound(nca.size() - Header));
    const auto size =
        ZSTD_compress(frame.data(), frame.size(), nca.data() + Header, nca.size() - Header, 3);
    Check(!ZSTD_isError(size));
    out.insert(out.end(), frame.begin(), frame.begin() + size);
    return out;
}

std::vector<u8> MakeGame(u64 title_id, u8 id, bool solid, const Files& more = {}) {
    CNMTHeader header{};
    header.title_id = title_id;
    header.type = TitleType::Application;
    header.table_offset = sizeof(OptionalHeader);
    header.number_content_entries = 1;
    ContentRecord record{};
    record.nca_id.fill(id);
    record.type = ContentRecordType::Program;
    const CNMT cnmt{header, {}, {record}, {}};
    std::vector<u8> main(0x8000);
    for (std::size_t i = 0; i < main.size(); ++i) {
        main[i] = static_cast<u8>(i * 31 + id);
    }
    const auto program = MakeNca(title_id, NcaHeader::ContentType::Program,
                                 MakePfs0({{"main", main}, {"main.npdm", std::vector<u8>(0x400, 1)}}));
    const std::string program_name = fmt::format("{:02x}", id);
    std::string program_file;
    for (int i = 0; i < 16; ++i) {
        program_file += program_name;
    }
    Files files{
        {"meta.cnmt.nca", MakeNca(title_id, NcaHeader::ContentType::Meta,
                                  MakePfs0({{"title.cnmt", cnmt.Serialize()}}))},
        {program_file + (solid ? ".ncz" : ".nca"), solid ? MakeSolidNcz(program) : program},
    };
    files.insert(files.end(), more.begin(), more.end());
    return MakePfs0(files);
}

std::vector<u8> MakeUpdate(u64 base_title_id, u8 id, u32 version) {
    const u64 title_id = GetUpdateTitleID(base_title_id);
    CNMTHeader header{};
    header.title_id = title_id;
    header.title_version = version;
    header.type = TitleType::Update;
    header.table_offset = sizeof(OptionalHeader);
    header.number_content_entries = 1;
    ContentRecord record{};
    record.nca_id.fill(id);
    record.type = ContentRecordType::Program;
    const CNMT cnmt{header, {}, {record}, {}};
    const auto program = MakeNca(title_id, NcaHeader::ContentType::Program,
                                 MakePfs0({{"main", std::vector<u8>(0x400, id)},
                                           {"main.npdm", std::vector<u8>(0x400, 1)}}));
    std::string program_file;
    const auto program_name = fmt::format("{:02x}", id);
    for (int i = 0; i < 16; ++i) {
        program_file += program_name;
    }
    std::string meta_file;
    const auto meta_name = fmt::format("{:02x}", static_cast<u8>(id ^ 0x80));
    for (int i = 0; i < 16; ++i) {
        meta_file += meta_name;
    }
    return MakePfs0({{meta_file + ".cnmt.nca",
                      MakeNca(title_id, NcaHeader::ContentType::Meta,
                              MakePfs0({{"update.cnmt", cnmt.Serialize()}}))},
                     {program_file + ".nca", program}});
}

QString picked_open_file;

int CountGames(const QStandardItem* parent) {
    int games = 0;
    for (int row = 0; row < parent->rowCount(); ++row) {
        const auto* item = parent->child(row);
        if (item->data(GameListItem::TypeRole).value<GameListItemType>() ==
            GameListItemType::Game) {
            ++games;
        } else if (item->data(GameListItem::TypeRole).value<GameListItemType>() ==
                   GameListItemType::CustomDir) {
            games += CountGames(item);
        }
    }
    return games;
}

void WriteBytes(const QString& path, const std::vector<u8>& bytes) {
    QFile file{path};
    Check(file.open(QIODevice::WriteOnly));
    Check(file.write(reinterpret_cast<const char*>(bytes.data()), qint64(bytes.size())) ==
          qint64(bytes.size()));
}

void CheckLaunchPathLengths(const QString& root) {
    const auto vfs = std::make_shared<RealVfsFilesystem>();
    const auto bytes = MakeGame(0x0100123456780000ULL, 0x55, false);
    const QString suffix = QStringLiteral("/game.nsp");
    const auto first = std::max<qsizetype>(259, root.size() + suffix.size() + 2);
    for (const auto length : {first, first + 1, first + 2}) {
        const auto padding = length - root.size() - suffix.size() - 1;
        Check(padding > 0);
        const QString dir = root + u'/' + QString(padding, u'g');
        Check(QDir{}.mkpath(dir));
        const QString path = dir + suffix;
        WriteBytes(path, bytes);
        const auto game = Core::GetGameFileFromPath(vfs, path.toStdString());
        Check(game && game->ReadAllBytes() == bytes);
    }
}

// FSEvents on macOS reports paths normalized to NFC while a library on disk can keep decomposed
// (NFD) names. Spurious signals in that form must not rescan, and real changes must still reach
// the list and the content provider.
void CheckUnicodeWatchPaths(const QString& root) {
    const QString cache = root + QStringLiteral("/unicode_cache");
    const QString library = cache + QStringLiteral("/game_list");
    const QString nfd_dir = QStringLiteral("lib_e\u0301");
    const QString nfc_dir = nfd_dir.normalized(QString::NormalizationForm_C);
    Check(nfd_dir != nfc_dir);
    const QString nfd_games = library + u'/' + nfd_dir;
    Check(QDir{}.mkpath(nfd_games));
    const QString nfc_games = nfd_games.normalized(QString::NormalizationForm_C);
    const QString nfd_file = nfd_games + QStringLiteral("/game_e\u0301.nsp");
    const QString nfc_file = nfd_file.normalized(QString::NormalizationForm_C);
    Check(nfd_file != nfc_file);

    const auto old_cache = Common::FS::GetEdenPath(Common::FS::EdenPath::CacheDir);
    Common::FS::SetEdenPath(Common::FS::EdenPath::CacheDir, QDir{cache}.filesystemPath());
    UISettings::values.cache_game_list.SetValue(true);
    UISettings::values.game_dirs = {{.path = nfd_games.toStdString()}};
    constexpr u64 First = 0x0100000000210000ULL;
    constexpr u64 Second = 0x0100000000220000ULL;
    constexpr u64 Third = 0x0100000000230000ULL;
    WriteBytes(nfd_file, MakeGame(First, 0x11, false));

    Core::System system{Service::Account::ProfileStorage::Scratch};
    auto vfs = std::make_shared<RealVfsFilesystem>();
    ManualContentProvider provider;
    system.SetContentProvider(std::make_unique<ContentProviderUnion>());
    system.RegisterContentProvider(ContentProviderUnionSlot::FrontendManual, &provider);
    system.GetFileSystemController().CreateFactories(*vfs);
    PlayTime::PlayTimeManager play_time;
    GameListModel model{vfs, &provider, play_time, system};
    model.SetFlat(true);
    int scans = 0;
    QObject::connect(&model, &GameListModel::PopulatingCompleted, &model, [&] { ++scans; });
    const auto wait_for = [](const auto& done) {
        QElapsedTimer waited;
        waited.start();
        while (!done() && waited.elapsed() < 20000) {
            QCoreApplication::processEvents(QEventLoop::AllEvents | QEventLoop::WaitForMoreEvents);
        }
        return done();
    };
    const auto holds = [&](std::initializer_list<u64> ids) {
        return wait_for([&] {
            if (model.rowCount() != static_cast<int>(ids.size())) {
                return false;
            }
            for (int row = 0; row < model.rowCount(); ++row) {
                const u64 id =
                    model.item(row)->data(GameListItemPath::ProgramIdRole).toULongLong();
                if (std::ranges::find(ids, id) == ids.end()) {
                    return false;
                }
            }
            return std::ranges::all_of(
                ids, [&](u64 id) { return provider.HasEntry(id, ContentRecordType::Program); });
        });
    };
    const auto idle = [](int ms) {
        QEventLoop wait;
        QTimer::singleShot(ms, &wait, &QEventLoop::quit);
        wait.exec();
    };
    QTimer wake;
    wake.start(20);
    model.PopulateAsync(UISettings::values.game_dirs);
    Check(holds({First}));
    idle(600);
    QFileSystemWatcher* watcher = nullptr;
    const QString normalized_games = nfd_games.normalized(QString::NormalizationForm_C);
    for (auto* child : model.findChildren<QFileSystemWatcher*>()) {
        for (const auto& path : child->directories() + child->files()) {
            if (path.normalized(QString::NormalizationForm_C) == normalized_games) {
                watcher = child;
            }
        }
    }
    Check(watcher != nullptr);
    const int settled = scans;
    for (int i = 0; i < 10; ++i) {
        QTimer::singleShot(i * 45, &model, [&] {
            Check(QMetaObject::invokeMethod(watcher, "directoryChanged",
                                            Q_ARG(QString, nfc_games)));
            Check(QMetaObject::invokeMethod(watcher, "fileChanged", Q_ARG(QString, nfc_file)));
        });
    }
    idle(1000);
    Check(scans == settled);
    Check(holds({First}));

    const auto change = [&](const auto& apply) {
        bool applied = false;
        Check(wait_for([&] {
            if (!applied) {
                provider.ClearAllEntries();
                applied = apply();
            }
            return applied;
        }));
    };
    change([&] {
        WriteBytes(nfd_file, MakeGame(Second, 0x22, false));
        return true;
    });
    Check(QMetaObject::invokeMethod(watcher, "fileChanged", Q_ARG(QString, nfc_file)));
    Check(holds({Second}));
    idle(600);
    Check(scans == settled + 1);

    const QString nfd_added = nfd_games + QStringLiteral("/more_e\u0301.nsp");
    WriteBytes(nfd_added, MakeGame(Third, 0x33, false));
    Check(QMetaObject::invokeMethod(watcher, "directoryChanged", Q_ARG(QString, nfc_games)));
    Check(holds({Second, Third}));
    idle(600);
    Check(scans == settled + 2);
    idle(600);
    Check(scans == settled + 2);
    Common::FS::SetEdenPath(Common::FS::EdenPath::CacheDir, old_cache);
    UISettings::values.cache_game_list.SetValue(false);
    UISettings::values.game_dirs.clear();
}

// On filesystems that distinguish NFC and NFD names, canonically equivalent sibling folders are
// different libraries and each must keep its own watch and notice its own changes.
void CheckDistinctUnicodeSiblings(const QString& root, bool cached) {
    const QString cache = root + (cached ? QStringLiteral("/unicode_siblings")
                                           : QStringLiteral("/unicode_siblings_uncached"));
    const QString library = cache + QStringLiteral("/library");
    const QString nfc_dir = library + u'/' + QStringLiteral("lib_\u00e9");
    const QString nfd_dir = library + u'/' + QStringLiteral("lib_e\u0301");
    Check(QDir{}.mkpath(nfc_dir));
    Check(QDir{}.mkpath(nfd_dir));
    if (QDir{library}.entryList(QDir::Dirs | QDir::NoDotAndDotDot).size() != 2) {
        return;
    }
    const QString nfc_file = nfc_dir + u'/' + QStringLiteral("game_\u00e9.nsp");
    const QString nfd_file = nfd_dir + u'/' + QStringLiteral("game_e\u0301.nsp");
    const auto old_cache = Common::FS::GetEdenPath(Common::FS::EdenPath::CacheDir);
    Common::FS::SetEdenPath(Common::FS::EdenPath::CacheDir, QDir{cache}.filesystemPath());
    UISettings::values.cache_game_list.SetValue(cached);
    UISettings::values.game_dirs = {{.path = library.toStdString(), .deep_scan = true}};
    constexpr u64 First = 0x0100000000310000ULL;
    constexpr u64 Second = 0x0100000000320000ULL;
    constexpr u64 Third = 0x0100000000330000ULL;
    constexpr u64 Fourth = 0x0100000000340000ULL;
    WriteBytes(nfc_file, MakeGame(First, 0x11, false));
    WriteBytes(nfd_file, MakeGame(Second, 0x22, false));

    Core::System system{Service::Account::ProfileStorage::Scratch};
    auto vfs = std::make_shared<RealVfsFilesystem>();
    ManualContentProvider provider;
    system.SetContentProvider(std::make_unique<ContentProviderUnion>());
    system.RegisterContentProvider(ContentProviderUnionSlot::FrontendManual, &provider);
    system.GetFileSystemController().CreateFactories(*vfs);
    PlayTime::PlayTimeManager play_time;
    GameListModel model{vfs, &provider, play_time, system};
    model.SetFlat(true);
    int scans = 0;
    QObject::connect(&model, &GameListModel::PopulatingCompleted, &model, [&] { ++scans; });
    const auto wait_for = [](const auto& done, int ms = 20000) {
        QElapsedTimer waited;
        waited.start();
        while (!done() && waited.elapsed() < ms) {
            QCoreApplication::processEvents(QEventLoop::AllEvents | QEventLoop::WaitForMoreEvents);
        }
        return done();
    };
    const auto holds = [&](std::initializer_list<u64> ids) {
        return wait_for([&] {
            if (model.rowCount() != static_cast<int>(ids.size())) {
                return false;
            }
            for (int row = 0; row < model.rowCount(); ++row) {
                const u64 id =
                    model.item(row)->data(GameListItemPath::ProgramIdRole).toULongLong();
                if (std::ranges::find(ids, id) == ids.end()) {
                    return false;
                }
            }
            return std::ranges::all_of(
                ids, [&](u64 id) { return provider.HasEntry(id, ContentRecordType::Program); });
        });
    };
    const auto idle = [](int ms) {
        QEventLoop wait;
        QTimer::singleShot(ms, &wait, &QEventLoop::quit);
        wait.exec();
    };
    QTimer wake;
    wake.start(20);
    model.PopulateAsync(UISettings::values.game_dirs);
    Check(holds({First, Second}));
    idle(600);
    QFileSystemWatcher* watcher = nullptr;
    for (auto* child : model.findChildren<QFileSystemWatcher*>()) {
        const auto watched = child->directories() + child->files();
        if (watched.contains(nfc_dir) && watched.contains(nfd_dir)) {
            watcher = child;
        }
    }
    Check(watcher != nullptr);
    const int settled = scans;
    idle(600);
    Check(scans == settled);

    const auto change = [&](const auto& apply) {
        bool applied = false;
        Check(wait_for([&] {
            if (!applied) {
                provider.ClearAllEntries();
                applied = apply();
            }
            return applied;
        }));
    };
    const auto edit = [&](const QString& file, const QString& dir, u64 id, u8 seed) {
        change([&] {
            WriteBytes(file, MakeGame(id, seed, false));
            return true;
        });
        Check(QMetaObject::invokeMethod(watcher, "fileChanged", Q_ARG(QString, file)));
        Check(QMetaObject::invokeMethod(watcher, "directoryChanged", Q_ARG(QString, dir)));
    };
    edit(nfc_file, nfc_dir, Third, 0x33);
    Check(holds({Third, Second}));
    edit(nfd_file, nfd_dir, Fourth, 0x44);
    Check(holds({Third, Fourth}));
    Check(watcher->directories().contains(nfc_dir));
    Check(watcher->directories().contains(nfd_dir));
    idle(600);
    const int changed = scans;
    idle(600);
    Check(scans == changed);
    Common::FS::SetEdenPath(Common::FS::EdenPath::CacheDir, old_cache);
    UISettings::values.cache_game_list.SetValue(false);
    UISettings::values.game_dirs.clear();
}

void CheckLibraryNotifications(const QString& root) {
    const QString cache = root + QStringLiteral("/cache");
    const QString games = cache + QStringLiteral("/game_list");
    Check(QDir{}.mkpath(games));
    const auto old_cache = Common::FS::GetEdenPath(Common::FS::EdenPath::CacheDir);
    Common::FS::SetEdenPath(Common::FS::EdenPath::CacheDir, QDir{cache}.filesystemPath());
    UISettings::values.cache_game_list.SetValue(true);
    UISettings::values.game_dirs = {{.path = games.toStdString()}};
    const QString first = games + QStringLiteral("/first.nsp");
    const QString second = games + QStringLiteral("/second.nsp");
    const QString third = games + QStringLiteral("/third.nsp");
    WriteBytes(first, MakeGame(0x0100000000010000ULL, 0x11, false));

    Core::System system{Service::Account::ProfileStorage::Scratch};
    auto vfs = std::make_shared<RealVfsFilesystem>();
    ManualContentProvider provider;
    system.SetContentProvider(std::make_unique<ContentProviderUnion>());
    system.RegisterContentProvider(ContentProviderUnionSlot::FrontendManual, &provider);
    system.GetFileSystemController().CreateFactories(*vfs);
    PlayTime::PlayTimeManager play_time;
    GameListModel model{vfs, &provider, play_time, system};
    model.SetFlat(true);
    int scans = 0;
    int resets = 0;
    QEventLoop loop;
    QObject::connect(&model, &GameListModel::PopulatingCompleted, &loop, [&] {
        ++scans;
        loop.quit();
    });
    QObject::connect(&model, &GameListModel::rowsRemoved, &loop, [&] { ++resets; });
    QTimer::singleShot(30000, &loop, [&] { loop.exit(1); });
    model.PopulateAsync(UISettings::values.game_dirs);
    Check(loop.exec() == 0);
    Check(model.rowCount() == 1);
    QFileSystemWatcher* watcher = nullptr;
    for (auto* child : model.findChildren<QFileSystemWatcher*>()) {
        if (child->directories().contains(games)) {
            watcher = child;
        }
    }
    Check(watcher != nullptr);
    const auto notify = [&] {
        Check(QMetaObject::invokeMethod(watcher, "directoryChanged", Q_ARG(QString, games)));
    };
    const auto idle = [] {
        QEventLoop wait;
        QTimer::singleShot(600, &wait, &QEventLoop::quit);
        wait.exec();
    };
    const QString scan_cache = games + QStringLiteral("/scan.v1");
    QElapsedTimer saving_for;
    saving_for.start();
    while (!QFile::exists(scan_cache) && saving_for.elapsed() < 30000) {
        idle();
    }
    Check(QFile::exists(scan_cache));
    notify();
    idle();
    Check(scans == 1);
    // A save of the scan cache on a slow disk, seen before its rename
    const QString saving = scan_cache + QStringLiteral(".AbCdEf");
    WriteBytes(saving, {1});
    notify();
    idle();
    Check(scans == 1);
    Check(QFile::remove(saving));
    notify();
    idle();
    Check(scans == 1);
    const auto settled = scans;
    const auto settled_resets = resets;
    for (int i = 0; i < 8; ++i) {
        QTimer::singleShot(i * 40, &model, [&] {
            notify();
            Check(QMetaObject::invokeMethod(watcher, "fileChanged", Q_ARG(QString, first)));
        });
    }
    idle();
    Check(scans == settled && resets == settled_resets);

    QObject::connect(
        &model, &GameListModel::PopulatingStarted, &loop,
        [&] {
            Check(model.IsVerifying());
            WriteBytes(third, MakeGame(0x0100000000030000ULL, 0x33, false));
            notify();
        },
        Qt::SingleShotConnection);
    WriteBytes(second, MakeGame(0x0100000000020000ULL, 0x22, false));
    Check(loop.exec() == 0);
    Check(model.rowCount() == 2);
    Check(loop.exec() == 0);
    Check(model.rowCount() == 3);
    Check(provider.HasEntry(0x0100000000030000ULL, ContentRecordType::Program));
    idle();
    Check(scans == settled + 2);
    Common::FS::SetEdenPath(Common::FS::EdenPath::CacheDir, old_cache);
    UISettings::values.cache_game_list.SetValue(false);
    UISettings::values.game_dirs.clear();
}

// Every real change in a watched library still reaches the list and the content provider.
void CheckLibraryChangesNoticed(const QString& root, bool cached) {
    const QString cache = root + (cached ? QStringLiteral("/cached") : QStringLiteral("/uncached"));
    const QString games = cache + QStringLiteral("/games");
    Check(QDir{}.mkpath(games));
    const auto old_cache = Common::FS::GetEdenPath(Common::FS::EdenPath::CacheDir);
    Common::FS::SetEdenPath(Common::FS::EdenPath::CacheDir, QDir{cache}.filesystemPath());
    UISettings::values.cache_game_list.SetValue(cached);
    UISettings::values.game_dirs = {{.path = games.toStdString(), .deep_scan = true}};
    constexpr u64 First = 0x0100000000010000ULL;
    constexpr u64 Second = 0x0100000000020000ULL;
    constexpr u64 Third = 0x0100000000030000ULL;
    const QString file = games + QStringLiteral("/game.nsp");
    WriteBytes(file, MakeGame(First, 0x11, false));

    Core::System system{Service::Account::ProfileStorage::Scratch};
    auto vfs = std::make_shared<RealVfsFilesystem>();
    ManualContentProvider provider;
    system.SetContentProvider(std::make_unique<ContentProviderUnion>());
    system.RegisterContentProvider(ContentProviderUnionSlot::FrontendManual, &provider);
    system.GetFileSystemController().CreateFactories(*vfs);
    PlayTime::PlayTimeManager play_time;
    GameListModel model{vfs, &provider, play_time, system};
    model.SetFlat(true);
    int scans = 0;
    QObject::connect(&model, &GameListModel::PopulatingCompleted, &model, [&] { ++scans; });
    const auto wait_for = [](const auto& done) {
        QElapsedTimer waited;
        waited.start();
        while (!done() && waited.elapsed() < 20000) {
            QCoreApplication::processEvents(QEventLoop::AllEvents | QEventLoop::WaitForMoreEvents);
        }
        return done();
    };
    // The list holds these programs, and no others, once the change was noticed.
    const auto holds = [&](std::initializer_list<u64> ids) {
        return wait_for([&] {
            if (model.rowCount() != static_cast<int>(ids.size())) {
                return false;
            }
            for (int row = 0; row < model.rowCount(); ++row) {
                const u64 id =
                    model.item(row)->data(GameListItemPath::ProgramIdRole).toULongLong();
                if (std::ranges::find(ids, id) == ids.end()) {
                    return false;
                }
            }
            return std::ranges::all_of(
                ids, [&](u64 id) { return provider.HasEntry(id, ContentRecordType::Program); });
        });
    };
    const auto idle = [] {
        QEventLoop wait;
        QTimer::singleShot(600, &wait, &QEventLoop::quit);
        wait.exec();
    };
    QTimer wake; // Ends each wait for events
    wake.start(20);
    // Windows refuses to change a file that the content provider holds open.
    const auto change = [&](const auto& apply) {
        bool applied = false;
        Check(wait_for([&] {
            if (!applied) {
                provider.ClearAllEntries();
                applied = apply();
            }
            return applied;
        }));
    };
    model.PopulateAsync(UISettings::values.game_dirs);
    Check(holds({First}));
    idle();

    // Edited in place
    change([&] {
        WriteBytes(file, MakeGame(Second, 0x22, false));
        return true;
    });
    Check(holds({Second}));
    idle();
    // Replaced by another file
    const QString staged = cache + QStringLiteral("/staged");
    WriteBytes(staged, MakeGame(Third, 0x33, false));
    change([&] {
        std::error_code error;
        std::filesystem::rename(QFileInfo{staged}.filesystemFilePath(),
                                QFileInfo{file}.filesystemFilePath(), error);
        return !error;
    });
    Check(holds({Third}));
    idle();
    // Added in a new folder, then in that folder again
    const QString folder = games + QStringLiteral("/more");
    Check(QDir{}.mkpath(folder));
    WriteBytes(folder + QStringLiteral("/first.nsp"), MakeGame(First, 0x11, false));
    Check(holds({First, Third}));
    idle();
    WriteBytes(folder + QStringLiteral("/second.nsp"), MakeGame(Second, 0x22, false));
    Check(holds({First, Second, Third}));
    idle();
    // Renamed, which keeps the size and the time
    change([&] { return QFile::rename(file, games + QStringLiteral("/renamed.nsp")); });
    Check(wait_for([&] {
        for (int row = 0; row < model.rowCount(); ++row) {
            if (model.item(row)->data(GameListItemPath::FullPathRole).toString().endsWith(
                    QStringLiteral("/renamed.nsp"))) {
                return true;
            }
        }
        return false;
    }));
    Check(holds({First, Second, Third}));
    idle();
    // Deleted while scanning was off, as during a game
    for (const bool stop_worker : {false, true}) {
        model.SetScanEnabled(false, stop_worker);
        const QString gone =
            folder + (stop_worker ? QStringLiteral("/second.nsp") : QStringLiteral("/first.nsp"));
        change([&] { return QFile::remove(gone); });
        idle();
        Check(model.rowCount() == (stop_worker ? 2 : 3));
        model.SetScanEnabled(true);
        Check(stop_worker ? holds({Third}) : holds({Second, Third}));
        idle();
    }
    // The folder deleted and made again
    change([&] { return QDir{games}.removeRecursively(); });
    Check(holds({}));
    idle();
    Check(wait_for([&] { return QDir{}.mkpath(games); }));
    WriteBytes(file, MakeGame(First, 0x11, false));
    Check(holds({First}));
    idle();
    const int settled = scans;
    idle();
    Check(scans == settled);
    Common::FS::SetEdenPath(Common::FS::EdenPath::CacheDir, old_cache);
    UISettings::values.cache_game_list.SetValue(false);
    UISettings::values.game_dirs.clear();
}

// A library folder made again while its scan is still finishing is still listed.
void CheckFolderMadeDuringScan(const QString& root) {
    const QString cache = root + QStringLiteral("/made_during_scan");
    const QString games = cache + QStringLiteral("/games");
    Check(QDir{}.mkpath(cache));
    const auto old_cache = Common::FS::GetEdenPath(Common::FS::EdenPath::CacheDir);
    Common::FS::SetEdenPath(Common::FS::EdenPath::CacheDir, QDir{cache}.filesystemPath());
    UISettings::values.cache_game_list.SetValue(true);
    UISettings::values.game_dirs = {{.path = games.toStdString(), .deep_scan = true}};

    Core::System system{Service::Account::ProfileStorage::Scratch};
    auto vfs = std::make_shared<RealVfsFilesystem>();
    ManualContentProvider provider;
    system.SetContentProvider(std::make_unique<ContentProviderUnion>());
    system.RegisterContentProvider(ContentProviderUnionSlot::FrontendManual, &provider);
    system.GetFileSystemController().CreateFactories(*vfs);
    PlayTime::PlayTimeManager play_time;
    GameListModel model{vfs, &provider, play_time, system};
    model.SetFlat(true);
    const QString scan_cache = cache + QStringLiteral("/game_list/scan.v1");
    QObject::connect(
        &model, &GameListModel::PopulatingStarted, &model,
        [&] {
            QElapsedTimer waited;
            waited.start();
            while (!QFile::exists(scan_cache) && waited.elapsed() < 10000) {
                QThread::msleep(5);
            }
            Check(QFile::exists(scan_cache));
            Check(QDir{}.mkpath(games));
            WriteBytes(games + QStringLiteral("/game.nsp"),
                       MakeGame(0x0100000000010000ULL, 0x11, false));
        },
        Qt::SingleShotConnection);
    QEventLoop loop;
    QObject::connect(&model, &GameListModel::PopulatingCompleted, &loop, &QEventLoop::quit);
    QTimer::singleShot(30000, &loop, [&loop] { loop.exit(1); });
    model.PopulateAsync(UISettings::values.game_dirs);
    Check(loop.exec() == 0);
    QElapsedTimer waited;
    waited.start();
    while (CountGames(model.invisibleRootItem()) != 1 && waited.elapsed() < 5000) {
        QCoreApplication::processEvents(QEventLoop::AllEvents | QEventLoop::WaitForMoreEvents);
    }
    Check(CountGames(model.invisibleRootItem()) == 1);
    Check(provider.HasEntry(0x0100000000010000ULL, ContentRecordType::Program));
    Common::FS::SetEdenPath(Common::FS::EdenPath::CacheDir, old_cache);
    UISettings::values.cache_game_list.SetValue(false);
    UISettings::values.game_dirs.clear();
}

void CheckActiveUpdateLabel(const QString& root) {
    using Common::FS::EdenPath;
    constexpr u64 Base = 0x0100123456780000ULL;
    const QString library = root + QStringLiteral("/update_labels");
    const QString games = library + QStringLiteral("/games");
    const QString nand = library + QStringLiteral("/nand");
    Check(QDir{}.mkpath(games));
    Check(QDir{}.mkpath(nand));
    Check(QFile::copy(QString::fromUtf8(LICHII_NX_FIXTURE_DIR "/native_embedded_update.nx"),
                      games + QStringLiteral("/game.nx")));
    const auto old_cache = Common::FS::GetEdenPath(EdenPath::CacheDir);
    const auto old_nand = Common::FS::GetEdenPath(EdenPath::NANDDir);
    Common::FS::SetEdenPath(EdenPath::CacheDir, QDir{library}.filesystemPath());
    Common::FS::SetEdenPath(EdenPath::NANDDir, QDir{nand}.filesystemPath());
    UISettings::values.cache_game_list.SetValue(true);
    UISettings::values.game_dirs = {{.path = games.toStdString()}};

    Core::System system{Service::Account::ProfileStorage::Scratch};
    auto vfs = std::make_shared<RealVfsFilesystem>();
    ManualContentProvider provider;
    system.SetContentProvider(std::make_unique<ContentProviderUnion>());
    system.RegisterContentProvider(ContentProviderUnionSlot::FrontendManual, &provider);
    auto& fs = system.GetFileSystemController();
    fs.CreateFactories(*vfs);
    PlayTime::PlayTimeManager play_time;
    GameListModel model{vfs, &provider, play_time, system};
    model.SetFlat(true);
    const auto check_row = [&](QStringView version, QStringView updates) {
        Check(QThreadPool::globalInstance()->waitForDone(10000));
        QCoreApplication::sendPostedEvents(&model, QEvent::MetaCall);
        Check(!model.IsVerifying() && model.rowCount() == 1);
        Check(model.item(0)->data(GameListItemPath::ProgramIdRole).toULongLong() == Base);
        Check(model.item(0)->data(GameListItemPath::VersionRole).toString() == version);
        Check(model.item(0, GameListModel::COLUMN_ADD_ONS)->text() == updates);
    };
    model.PopulateAsync(UISettings::values.game_dirs);
    check_row(u"1.1", u"Update (1.1)");
    const auto update = vfs->OpenFile(LICHII_NX_FIXTURE_DIR "/external_update.nsp", OpenMode::Read);
    Check(update != nullptr);
    fs.GetUserNANDContents()->InstallEntry(NSP{update});
    Check(fs.GetUserNANDContents()->HasEntry(GetUpdateTitleID(Base), ContentRecordType::Program));
    model.RefreshContent();
    check_row(u"1.1", u"Update (1.1)\n[D] Update (NAND) (1.2)");
    Settings::values.disabled_addons[Base] = {"Update@1"};
    model.PopulateAsync(UISettings::values.game_dirs);
    check_row(u"1.2", u"[D] Update (1.1)\nUpdate (NAND) (1.2)");
    Settings::values.disabled_addons[Base].push_back("Update (NAND)");
    model.PopulateAsync(UISettings::values.game_dirs);
    check_row(u"1.0", u"[D] Update (1.1)\n[D] Update (NAND) (1.2)");
    Settings::values.disabled_addons.erase(Base);
    model.RefreshContent();
    check_row(u"1.1", u"Update (1.1)\n[D] Update (NAND) (1.2)");

    const QString external = library + QStringLiteral("/external");
    Check(QDir{}.mkpath(external));
    constexpr u64 Update = GetUpdateTitleID(Base);
    const auto control = NSP{update}.GetNCAFile(Update, ContentRecordType::Control, TitleType::Update);
    Check(control != nullptr);
    CNMTHeader header{};
    header.title_id = Update;
    header.title_version = 3;
    header.type = TitleType::Update;
    header.table_offset = sizeof(OptionalHeader);
    header.number_content_entries = 1;
    ContentRecord record{};
    record.nca_id.fill(0x11);
    record.type = ContentRecordType::Control;
    const CNMT cnmt{header, {}, {record}, {}};
    const auto meta = MakeNca(Update, NcaHeader::ContentType::Meta,
                              MakePfs0({{"update.cnmt", cnmt.Serialize()}}));
    WriteBytes(external + QStringLiteral("/control.nsp"),
               MakePfs0({{"meta.cnmt.nca", meta},
                         {std::string(32, '1') + ".nca", control->ReadAllBytes()}}));
    Settings::values.external_content_dirs = {external.toStdString()};
    model.RefreshContent();
    check_row(u"1.2", u"[D] Update (1.2)\nUpdate (NAND) (1.2)");
    Settings::values.disabled_addons[Base] = {"Update (NAND)"};
    model.PopulateAsync(UISettings::values.game_dirs);
    check_row(u"1.0", u"[D] Update (1.2)\n[D] Update (NAND) (1.2)");
    Settings::values.disabled_addons.erase(Base);
    Settings::values.external_content_dirs.clear();
    UISettings::values.game_dirs.clear();
    UISettings::values.cache_game_list.SetValue(false);
    Common::FS::SetEdenPath(EdenPath::NANDDir, old_nand);
    Common::FS::SetEdenPath(EdenPath::CacheDir, old_cache);
}

void CheckReplacingEmptySnapshot(const QString& root) {
    const QString cache = root + QStringLiteral("/replace_snapshot");
    const QString empty = cache + QStringLiteral("/empty");
    const QString first = cache + QStringLiteral("/first");
    const QString second = cache + QStringLiteral("/second");
    Check(QDir{}.mkpath(empty));
    const auto game = MakeGame(0x0100000000010000ULL, 0x11, false);
    for (const auto& folder : {first, second}) {
        Check(QDir{}.mkpath(folder));
        WriteBytes(folder + QStringLiteral("/game.nsp"), game);
    }
    const auto old_cache = Common::FS::GetEdenPath(Common::FS::EdenPath::CacheDir);
    Common::FS::SetEdenPath(Common::FS::EdenPath::CacheDir, QDir{cache}.filesystemPath());
    UISettings::values.cache_game_list.SetValue(true);
    Core::System system{Service::Account::ProfileStorage::Scratch};
    auto vfs = std::make_shared<RealVfsFilesystem>();
    ManualContentProvider provider;
    system.SetContentProvider(std::make_unique<ContentProviderUnion>());
    system.RegisterContentProvider(ContentProviderUnionSlot::FrontendManual, &provider);
    system.GetFileSystemController().CreateFactories(*vfs);
    PlayTime::PlayTimeManager play_time;
    GameListModel model{vfs, &provider, play_time, system};
    model.SetFlat(true);
    QVector<UISettings::GameDir> dirs{{.path = empty.toStdString()}};
    const auto drain_scan = [&] {
        Check(QThreadPool::globalInstance()->waitForDone(10000));
        QCoreApplication::sendPostedEvents(&model, QEvent::MetaCall);
    };
    model.PopulateAsync(dirs);
    drain_scan();
    Check(!model.IsVerifying() && model.rowCount() == 0);

    int completions = 0;
    int final_rows = 0;
    QObject::connect(&model, &GameListModel::PopulatingCompleted, &model, [&] { ++completions; });
    QObject::connect(&model, &GameListModel::RowsReady, &model, [&] {
        if (!model.IsVerifying()) {
            ++final_rows;
        } else if (!model.IsContentReady()) {
            dirs = {{.path = first.toStdString()}, {.path = second.toStdString()}};
            model.PopulateAsync(dirs);
        }
    });
    model.PopulateAsync(dirs);
    drain_scan();
    drain_scan();
    Check(completions == 1 && !model.IsVerifying());
    Check(model.rowCount() == 2);
    Check(model.HasLibraryFolderNames());
    Check(final_rows == 1);
    for (int row = 0; row < model.rowCount(); ++row) {
        const auto* item = model.item(row);
        const auto folder = item->data(GameListItemPath::LibraryFolderRole).toString();
        Check(item->data(GameListItemPath::LibraryFolderNameRole).toString() ==
              QDir{folder}.dirName());
    }
    Common::FS::SetEdenPath(Common::FS::EdenPath::CacheDir, old_cache);
    UISettings::values.cache_game_list.SetValue(false);
}

void CheckNonBootableNcaFoldersHidden(const QString& root) {
    const QString library = root + QStringLiteral("/nca_folders");
    const QString updates_dir = library + QStringLiteral("/switch1_updates");
    const QString dlc_dir = library + QStringLiteral("/switch1_dlc");
    const QString fw_dir = library + QStringLiteral("/firmware");
    const QString base_dir = library + QStringLiteral("/standalone_base");
    for (const auto& dir : {updates_dir, dlc_dir, fw_dir, base_dir}) {
        Check(QDir{}.mkpath(dir));
    }

    constexpr u64 Base = 0x0100152000022000ULL;
    constexpr u64 Update = Base | 0x800;
    constexpr u64 Dlc = Base + 0x1001;
    constexpr u64 SysModule = 0x0100000000000001ULL;
    constexpr u64 QLaunch = 0x0100000000001000ULL;

    const auto exefs = MakePfs0({{"main", std::vector<u8>(0x200, 1)},
                                 {"main.npdm", std::vector<u8>(0x400, 1)}});
    const auto data_pfs = MakePfs0({{"data.bin", std::vector<u8>(0x100, 2)}});

    // Switch 1 exe-only update Program NCA (no BKTR section) + BKTR update + Meta + Control.
    WriteBytes(updates_dir + QStringLiteral("/exe_update.nca"),
               MakeNca(Update, NcaHeader::ContentType::Program, exefs));
    auto bktr = MakeNca(Update, NcaHeader::ContentType::Program, exefs);
    NcaFsHeader fs{};
    std::memcpy(&fs, bktr.data() + sizeof(NcaHeader), sizeof(fs));
    fs.encryption_type = NcaFsHeader::EncryptionType::AesCtrEx;
    Put(bktr, sizeof(NcaHeader), fs);
    WriteBytes(updates_dir + QStringLiteral("/bktr_update.nca"), bktr);
    WriteBytes(updates_dir + QStringLiteral("/update.cnmt.nca"),
               MakeNca(Update, NcaHeader::ContentType::Meta, data_pfs));
    WriteBytes(updates_dir + QStringLiteral("/control.nca"),
               MakeNca(Base, NcaHeader::ContentType::Control, data_pfs));

    // Switch 1 DLC PublicData + Data + Meta + Manual NCAs.
    WriteBytes(dlc_dir + QStringLiteral("/dlc_public.nca"),
               MakeNca(Dlc, NcaHeader::ContentType::PublicData, data_pfs));
    WriteBytes(dlc_dir + QStringLiteral("/dlc_data.nca"),
               MakeNca(Dlc, NcaHeader::ContentType::Data, data_pfs));
    WriteBytes(dlc_dir + QStringLiteral("/dlc.cnmt.nca"),
               MakeNca(Dlc, NcaHeader::ContentType::Meta, data_pfs));
    WriteBytes(dlc_dir + QStringLiteral("/manual.nca"),
               MakeNca(Base, NcaHeader::ContentType::Manual, data_pfs));

    // Firmware system program NCAs + Program NCA without ExeFS + corrupt NCA.
    WriteBytes(fw_dir + QStringLiteral("/sysmodule.nca"),
               MakeNca(SysModule, NcaHeader::ContentType::Program, exefs));
    WriteBytes(fw_dir + QStringLiteral("/qlaunch.nca"),
               MakeNca(QLaunch, NcaHeader::ContentType::Program, exefs));
    WriteBytes(fw_dir + QStringLiteral("/no_exefs.nca"),
               MakeNca(Base, NcaHeader::ContentType::Program, data_pfs));
    WriteBytes(fw_dir + QStringLiteral("/corrupt.nca"), std::vector<u8>(0xC00, 0xA5));

    // One valid standalone base Application Program NCA.
    WriteBytes(base_dir + QStringLiteral("/valid_base_game.nca"),
               MakeNca(Base, NcaHeader::ContentType::Program, exefs));

    Core::System system{Service::Account::ProfileStorage::Scratch};
    auto vfs = std::make_shared<RealVfsFilesystem>();
    ManualContentProvider provider;
    system.SetContentProvider(std::make_unique<ContentProviderUnion>());
    system.RegisterContentProvider(ContentProviderUnionSlot::FrontendManual, &provider);
    system.GetFileSystemController().CreateFactories(*vfs);
    PlayTime::PlayTimeManager play_time;
    GameListModel model{vfs, &provider, play_time, system};

    QEventLoop loop;
    QObject::connect(&model, &GameListModel::PopulatingCompleted, &loop, &QEventLoop::quit);
    QTimer::singleShot(60000, &loop, [&loop] { loop.exit(1); });
    QVector<UISettings::GameDir> dirs{{.path = library.toStdString(), .deep_scan = true}};
    model.PopulateAsync(dirs);
    Check(loop.exec() == 0);

    // Only the single valid standalone base Application Program NCA should be listed.
    Check(CountGames(model.invisibleRootItem()) == 1);
    const QStandardItem* folder = nullptr;
    for (int row = 0; row < model.invisibleRootItem()->rowCount(); ++row) {
        const auto* item = model.invisibleRootItem()->child(row);
        if (item->data(GameListItem::TypeRole).value<GameListItemType>() ==
            GameListItemType::CustomDir) {
            folder = item;
            break;
        }
    }
    Check(folder != nullptr && folder->rowCount() == 1);
    const auto* game = folder->child(0);
    Check(game != nullptr);
    Check(game->data(GameListItemPath::ProgramIdRole).toULongLong() == Base);
    Check(game->data(GameListItemPath::TitleRole).toString() == QStringLiteral("valid_base_game"));

    // Non-base NCAs must not be registered as Application entries in ManualContentProvider.
    Check(provider.HasEntry(Base, ContentRecordType::Program));
    Check(!provider.HasEntry(Update, ContentRecordType::Program));
    Check(!provider.HasEntry(SysModule, ContentRecordType::Program));
    Check(!provider.HasEntry(QLaunch, ContentRecordType::Program));
}

// A launch registers the files of the game's own container, whatever its type: an update's RomFS is
// only applied over a registered base. The game list doesn't do it with the setting off.
void CheckLaunchRegistersBaseForUpdate(const QString& root) {
    constexpr u64 Base = 0x0100123456780000ULL;
    const bool previous = Settings::values.ext_content_from_game_dirs.GetValue();
    Settings::values.ext_content_from_game_dirs.SetValue(false);
    QtCommon::vfs = std::make_shared<RealVfsFilesystem>();
    const auto update = QtCommon::vfs->OpenFile(
        std::string(LICHII_NX_FIXTURE_DIR) + "/external_update.nsp", OpenMode::Read);
    Check(update != nullptr);
    Files update_files;
    for (const auto& file : NSP{update}.GetFiles()) {
        update_files.emplace_back(file->GetName(), file->ReadAllBytes());
    }

    struct Case {
        const char* extension;
        bool solid;
        bool update_inside;
    };
    for (const auto& [extension, solid, update_inside] :
         {Case{"nsp", false, false}, Case{"nsz", true, false}, Case{"xcz", true, false},
          Case{"nsp", false, true}, Case{"nsz", true, true}}) {
        const QString path = root + QStringLiteral("/launch.") + QString::fromLatin1(extension);
        WriteBytes(path, MakeGame(Base, 0x55, solid, update_inside ? update_files : Files{}));
        QtCommon::provider = std::make_unique<ManualContentProvider>();
        QtCommon::system = std::make_unique<Core::System>(Service::Account::ProfileStorage::Scratch);
        auto& system = *QtCommon::system;
        system.SetContentProvider(std::make_unique<ContentProviderUnion>());
        system.RegisterContentProvider(ContentProviderUnionSlot::FrontendManual,
                                       QtCommon::provider.get());
        system.GetFileSystemController().CreateFactories(*QtCommon::vfs);
        if (!update_inside) {
            Check(QtCommon::provider->AddEntriesFromContainer(update));
        }

        QtCommon::Content::configureFilesystemProvider(path.toStdString());

        const auto base = system.GetContentProvider().GetEntry(Base, ContentRecordType::Program);
        Check(base != nullptr);
        const PatchManager patches{Base, system.GetFileSystemController(),
                                   system.GetContentProvider()};
        const auto romfs = ExtractRomFS(
            patches.PatchRomFS(base.get(), nullptr, ContentRecordType::Program, nullptr));
        Check(romfs != nullptr);
        const auto data = romfs->GetFile("data.bin");
        Check(data != nullptr);
        Check(data->ReadAllBytes() == std::vector<u8>(4096, 0x33));

        QtCommon::system.reset();
        QtCommon::provider.reset();
    }
    QtCommon::vfs.reset();
    Settings::values.ext_content_from_game_dirs.SetValue(previous);
}

struct ScanGate {
    std::mutex mutex;
    std::condition_variable cv;
    std::thread::id main_thread;
    bool hold = false;
    bool entered = false;
    bool active = false;
    bool released = false;
    bool destroyed = false;
    bool violated = false;
};

class GateDirectory final : public VfsDirectory {
public:
    GateDirectory(VirtualDir inner_, std::shared_ptr<ScanGate> gate_)
        : inner{std::move(inner_)}, gate{std::move(gate_)} {}

    ~GateDirectory() override {
        const auto state = gate;
        std::scoped_lock lock{state->mutex};
        if (state->active) {
            state->destroyed = true;
            state->cv.notify_all();
        }
    }

    static VirtualDir Wrap(VirtualDir dir, std::shared_ptr<ScanGate> gate) {
        if (dir == nullptr) {
            return nullptr;
        }
        return std::make_shared<GateDirectory>(std::move(dir), std::move(gate));
    }

    std::vector<VirtualFile> GetFiles() const override {
        return inner->GetFiles();
    }
    std::vector<VirtualDir> GetSubdirectories() const override {
        return inner->GetSubdirectories();
    }
    bool IsWritable() const override {
        return inner->IsWritable();
    }
    bool IsReadable() const override {
        return inner->IsReadable();
    }
    std::string GetName() const override {
        return inner->GetName();
    }
    VirtualDir GetParentDirectory() const override {
        return Wrap(inner->GetParentDirectory(), gate);
    }
    VirtualDir CreateSubdirectory(std::string_view name) override {
        return Wrap(inner->CreateSubdirectory(name), gate);
    }
    VirtualFile CreateFile(std::string_view name) override {
        return inner->CreateFile(name);
    }
    bool DeleteSubdirectory(std::string_view name) override {
        return inner->DeleteSubdirectory(name);
    }
    bool DeleteFile(std::string_view name) override {
        return inner->DeleteFile(name);
    }
    bool Rename(std::string_view name) override {
        return inner->Rename(name);
    }
    VirtualFile GetFileRelative(std::string_view path) const override {
        const auto inner_copy = inner;
        const auto state = gate;
        HoldWorker(state);
        return inner_copy->GetFileRelative(path);
    }
    VirtualDir GetDirectoryRelative(std::string_view path) const override {
        const auto inner_copy = inner;
        const auto state = gate;
        HoldWorker(state);
        return Wrap(inner_copy->GetDirectoryRelative(path), state);
    }
    VirtualFile GetFile(std::string_view name) const override {
        return inner->GetFile(name);
    }
    VirtualDir GetSubdirectory(std::string_view name) const override {
        return Wrap(inner->GetSubdirectory(name), gate);
    }
    VirtualFile CreateFileRelative(std::string_view path) override {
        return inner->CreateFileRelative(path);
    }
    VirtualDir CreateDirectoryRelative(std::string_view path) override {
        return Wrap(inner->CreateDirectoryRelative(path), gate);
    }
    bool DeleteSubdirectoryRecursive(std::string_view name) override {
        return inner->DeleteSubdirectoryRecursive(name);
    }
    bool CleanSubdirectoryRecursive(std::string_view name) override {
        return inner->CleanSubdirectoryRecursive(name);
    }
    FileTimeStampRaw GetFileTimeStamp(std::string_view path) const override {
        return inner->GetFileTimeStamp(path);
    }
    Result DeleteFileWithResult(std::string_view name) override {
        return inner->DeleteFileWithResult(name);
    }
    std::string GetFullPath() const override {
        return inner->GetFullPath();
    }
    std::map<std::string, VfsEntryType, std::less<>> GetEntries() const override {
        return inner->GetEntries();
    }

private:
    static void HoldWorker(const std::shared_ptr<ScanGate>& state) {
        if (std::this_thread::get_id() == state->main_thread) {
            return;
        }
        std::unique_lock lock{state->mutex};
        if (!state->hold || state->entered) {
            return;
        }
        state->entered = true;
        state->active = true;
        state->cv.notify_all();
        state->cv.wait(lock, [&] { return state->released; });
        state->active = false;
        if (state->destroyed) {
            state->violated = true;
        }
    }

    VirtualDir inner;
    std::shared_ptr<ScanGate> gate;
};

class GateFilesystem final : public RealVfsFilesystem {
public:
    explicit GateFilesystem(std::shared_ptr<ScanGate> gate_) : gate{std::move(gate_)} {}

    VirtualDir OpenDirectory(std::string_view path, OpenMode perms = OpenMode::Read) override {
        return GateDirectory::Wrap(RealVfsFilesystem::OpenDirectory(path, perms), gate);
    }
    VirtualDir CreateDirectory(std::string_view path,
                               OpenMode perms = OpenMode::ReadWrite) override {
        return GateDirectory::Wrap(RealVfsFilesystem::CreateDirectory(path, perms), gate);
    }
    VirtualDir CopyDirectory(std::string_view old_path, std::string_view new_path) override {
        return GateDirectory::Wrap(RealVfsFilesystem::CopyDirectory(old_path, new_path), gate);
    }
    VirtualDir MoveDirectory(std::string_view old_path, std::string_view new_path) override {
        return GateDirectory::Wrap(RealVfsFilesystem::MoveDirectory(old_path, new_path), gate);
    }

private:
    std::shared_ptr<ScanGate> gate;
};

// Installing keys or firmware replaces the content factories. A scan running at the same time
// reads the old factories, so it must be stopped and waited for first, then started again.
void CheckInstallPausesScan(const QString& root) {
    using Common::FS::EdenPath;
    constexpr int CacheTitles = 120;
    constexpr int LibraryGames = 24;
    const QString base = root + QStringLiteral("/install_scan");
    const QString games = base + QStringLiteral("/games");
    const QString nand = base + QStringLiteral("/nand");
    const QString firmware = base + QStringLiteral("/firmware");
    const QString keys = base + QStringLiteral("/keys");
    const QString sdmc = base + QStringLiteral("/sdmc");
    const QString load = base + QStringLiteral("/load");
    const QString dump = base + QStringLiteral("/dump");
    const QString cache = base + QStringLiteral("/cache");
    const QString play_time_dir = base + QStringLiteral("/play_time");
    const QString save = base + QStringLiteral("/save");
    const QString log = base + QStringLiteral("/log");
    for (const auto& dir :
         {games, nand, firmware, keys, sdmc, load, dump, cache, play_time_dir, save, log}) {
        Check(QDir{}.mkpath(dir));
    }
    const auto old_cache = Common::FS::GetEdenPath(EdenPath::CacheDir);
    const auto old_nand = Common::FS::GetEdenPath(EdenPath::NANDDir);
    const auto old_keys = Common::FS::GetEdenPath(EdenPath::KeysDir);
    const auto old_sdmc = Common::FS::GetEdenPath(EdenPath::SDMCDir);
    const auto old_load = Common::FS::GetEdenPath(EdenPath::LoadDir);
    const auto old_dump = Common::FS::GetEdenPath(EdenPath::DumpDir);
    const auto old_play_time = Common::FS::GetEdenPath(EdenPath::PlayTimeDir);
    const auto old_save = Common::FS::GetEdenPath(EdenPath::SaveDir);
    const auto old_log = Common::FS::GetEdenPath(EdenPath::LogDir);
    Common::FS::SetEdenPath(EdenPath::CacheDir, QDir{cache}.filesystemPath());
    Common::FS::SetEdenPath(EdenPath::NANDDir, QDir{nand}.filesystemPath());
    Common::FS::SetEdenPath(EdenPath::KeysDir, QDir{keys}.filesystemPath());
    Common::FS::SetEdenPath(EdenPath::SDMCDir, QDir{sdmc}.filesystemPath());
    Common::FS::SetEdenPath(EdenPath::LoadDir, QDir{load}.filesystemPath());
    Common::FS::SetEdenPath(EdenPath::DumpDir, QDir{dump}.filesystemPath());
    Common::FS::SetEdenPath(EdenPath::PlayTimeDir, QDir{play_time_dir}.filesystemPath());
    Common::FS::SetEdenPath(EdenPath::SaveDir, QDir{save}.filesystemPath());
    Common::FS::SetEdenPath(EdenPath::LogDir, QDir{log}.filesystemPath());
    const auto inside_temp = [&](const std::string& path) {
        const QString temp = QFileInfo{root}.canonicalFilePath();
        const QString dir = QFileInfo{QString::fromStdString(path)}.canonicalFilePath();
        if (temp.isEmpty() || dir.isEmpty()) {
            return false;
        }
        const QString rel = QDir{temp}.relativeFilePath(dir);
        return rel != QStringLiteral("..") && !rel.startsWith(QStringLiteral("../")) &&
               !rel.startsWith(QStringLiteral("..\\")) && !QDir::isAbsolutePath(rel);
    };
    for (const auto path : {EdenPath::CacheDir, EdenPath::NANDDir, EdenPath::KeysDir,
                            EdenPath::SDMCDir, EdenPath::LoadDir, EdenPath::DumpDir,
                            EdenPath::PlayTimeDir, EdenPath::SaveDir, EdenPath::LogDir}) {
        Check(inside_temp(Common::FS::GetEdenPathString(path)));
    }

    for (int i = 0; i < LibraryGames; ++i) {
        const u64 title_id = 0x0100000020000000ULL + (static_cast<u64>(i) << 16);
        WriteBytes(games + QStringLiteral("/game%1.nsp").arg(i),
                   MakeGame(title_id, static_cast<u8>(i + 1), false));
    }
    const QString keys_source = base + QStringLiteral("/prod.keys");
    const std::string key_text = "master_key_00 = 00000000000000000000000000000000\n";
    WriteBytes(keys_source, std::vector<u8>(key_text.begin(), key_text.end()));
    {
        CNMTHeader header{};
        header.title_id = 0x0100000000000001ULL;
        header.type = TitleType::SystemProgram;
        header.table_offset = sizeof(OptionalHeader);
        const CNMT cnmt{header, {}, {}, {}};
        WriteBytes(firmware + QStringLiteral("/meta.cnmt.nca"),
                   MakeNca(header.title_id, NcaHeader::ContentType::Meta,
                           MakePfs0({{"title.cnmt", cnmt.Serialize()}})));
    }

    UISettings::values.cache_game_list.SetValue(false);
    UISettings::values.game_dirs = {{.path = games.toStdString()}};

    const auto gate = std::make_shared<ScanGate>();
    gate->main_thread = std::this_thread::get_id();
    QtCommon::vfs = std::make_shared<GateFilesystem>(gate);
    QtCommon::provider = std::make_unique<ManualContentProvider>();
    QtCommon::system = std::make_unique<Core::System>(Service::Account::ProfileStorage::Scratch);
    auto& system = *QtCommon::system;
    system.SetContentProvider(std::make_unique<ContentProviderUnion>());
    system.RegisterContentProvider(ContentProviderUnionSlot::FrontendManual,
                                   QtCommon::provider.get());
    auto& fs = system.GetFileSystemController();
    fs.CreateFactories(*QtCommon::vfs);
    for (int i = 0; i < CacheTitles; ++i) {
        const u64 base_title_id = 0x0100000030000000ULL + (static_cast<u64>(i) << 16);
        const auto bytes = MakeUpdate(base_title_id, static_cast<u8>(i), 1);
        const auto file =
            std::make_shared<VectorVfsFile>(bytes, fmt::format("update{}.nsp", i));
        fs.GetUserNANDContents()->InstallEntry(NSP{file});
        Check(fs.GetUserNANDContents()->HasEntry(GetUpdateTitleID(base_title_id),
                                                 ContentRecordType::Meta));
    }

    PlayTime::PlayTimeManager play_time;
    GameListModel model{QtCommon::vfs, QtCommon::provider.get(), play_time, system};
    model.SetFlat(true);
    QtCommon::Content::SetScanPause([&model] { return model.PauseScanAndWait(); });
    picked_open_file = keys_source;
    const auto start_held_scan = [&] {
        {
            std::scoped_lock lock{gate->mutex};
            gate->hold = true;
            gate->entered = false;
            gate->active = false;
            gate->released = false;
            gate->destroyed = false;
            gate->violated = false;
        }
        model.PopulateAsync(UISettings::values.game_dirs);
        std::unique_lock lock{gate->mutex};
        Check(gate->cv.wait_for(lock, std::chrono::seconds(10), [&] { return gate->entered; }));
    };
    const auto run_held_install = [&](const auto& install) {
        std::thread releaser{[&] {
            std::unique_lock lock{gate->mutex};
            gate->cv.wait_for(lock, std::chrono::milliseconds(250),
                              [&] { return gate->destroyed; });
            gate->released = true;
            gate->cv.notify_all();
        }};
        install();
        releaser.join();
        Check(QThreadPool::globalInstance()->waitForDone(30000));
        QCoreApplication::sendPostedEvents(&model, QEvent::MetaCall);
        bool violated{};
        {
            std::scoped_lock lock{gate->mutex};
            violated = gate->violated;
        }
        Check(!violated);
        Check(!model.IsVerifying());
        Check(CountGames(model.invisibleRootItem()) == LibraryGames);
    };

    start_held_scan();
    run_held_install([&] { Check(QtCommon::Content::InstallKeys()); });
    start_held_scan();
    run_held_install([&] { QtCommon::Content::InstallFirmware(firmware, false); });

    QtCommon::Content::SetScanPause({});
    picked_open_file.clear();
    UISettings::values.game_dirs.clear();
    QtCommon::system.reset();
    QtCommon::provider.reset();
    QtCommon::vfs.reset();
    Common::FS::SetEdenPath(EdenPath::LogDir, old_log);
    Common::FS::SetEdenPath(EdenPath::SaveDir, old_save);
    Common::FS::SetEdenPath(EdenPath::PlayTimeDir, old_play_time);
    Common::FS::SetEdenPath(EdenPath::DumpDir, old_dump);
    Common::FS::SetEdenPath(EdenPath::LoadDir, old_load);
    Common::FS::SetEdenPath(EdenPath::SDMCDir, old_sdmc);
    Common::FS::SetEdenPath(EdenPath::KeysDir, old_keys);
    Common::FS::SetEdenPath(EdenPath::NANDDir, old_nand);
    Common::FS::SetEdenPath(EdenPath::CacheDir, old_cache);
}

#ifdef Q_OS_WIN
void CheckShortcutIconAlpha(const QString& root) {
    QImage art{256, 256, QImage::Format_RGBA8888};
    art.fill(Qt::transparent);
    {
        QPainter painter{&art};
        painter.fillRect(64, 0, 128, 256, QColor{255, 0, 0, 128});
        painter.fillRect(192, 0, 64, 256, Qt::blue);
    }

    QFile file{root + QStringLiteral("/shortcut.ico")};
    Check(QtCommon::Game::SaveIconToFile(file.filesystemFileName(), art));
    Check(file.open(QIODevice::ReadOnly));
    const auto ico = file.readAll();
    constexpr std::array Sizes{256, 128, 64, 48, 32, 24, 16};
    constexpr int DirectorySize = 6;
    constexpr int EntrySize = 16;
    constexpr int BitmapHeaderSize = 40;
    Check(ico.size() >= DirectorySize + EntrySize * std::ssize(Sizes));
    Check(qFromLittleEndian<u16>(ico.constData() + 4) == Sizes.size());
    for (std::size_t i = 0; i < Sizes.size(); ++i) {
        const auto* entry = ico.constData() + DirectorySize + EntrySize * i;
        const qsizetype offset = qFromLittleEndian<u32>(entry + 12);
        const int side = Sizes[i];
        Check(offset + BitmapHeaderSize + side * side * 4 <= ico.size());
        const auto* pixels = ico.constData() + offset + BitmapHeaderSize;
        Check(qAlpha(qFromLittleEndian<u32>(pixels)) == 0);
        Check(qFromLittleEndian<u32>(pixels + (side / 2) * 4) == qRgba(255, 0, 0, 128));
        Check(qFromLittleEndian<u32>(pixels + (side - 1) * 4) == qRgb(0, 0, 255));
    }
}
#elif defined(Q_OS_LINUX)
void CheckShortcutArtwork(const QString& root) {
    using namespace QtCommon::Game;
    const QString applications = root + QStringLiteral("/applications");
    Check(GetShortcutPath(ShortcutTarget::Applications) == applications.toStdString());
    Check(QDir{}.mkpath(applications));
    const QString game = root + QStringLiteral("/Café 日本.nsp");
    constexpr u64 ProgramId = 0x01000000000A0000ULL;
    Check(Common::FS::GetEdenPath(Common::FS::EdenPath::EdenDir).parent_path() ==
          QDir{root}.filesystemPath());
    WriteBytes(game, MakeGame(ProgramId, 0x44, false));
    QtCommon::vfs = std::make_shared<RealVfsFilesystem>();
    QtCommon::provider = std::make_unique<ManualContentProvider>();
    QtCommon::system = std::make_unique<Core::System>(Service::Account::ProfileStorage::Scratch);
    QtCommon::SetupContentProviders();

    const auto create = [&] {
        const auto arguments = fmt::format("-g \"{}\"", game.toStdString());
        CreateShortcut(game.toStdString(), ProgramId, "Café 日本", ShortcutTarget::Applications,
                       arguments, false);
        QFile link{applications + QStringLiteral("/Café 日本.desktop")};
        Check(link.open(QIODevice::ReadOnly));
        const auto entry = link.readAll();
        Check(entry.contains(arguments.c_str()));
        Check(link.remove());
        return entry;
    };

    Check(!create().contains("Icon="));
    Check(!QDir{root + QStringLiteral("/icons/hicolor/256x256")}.exists());
    QImage art{32, 32, QImage::Format_RGB32};
    art.fill(Qt::green);
    Check(SaveCustomArtwork(ProgramId, art));
    const auto entry = create();
    const QString icon = root + QStringLiteral("/icons/hicolor/256x256/eden-01000000000A0000.png");
    Check(entry.contains(QStringLiteral("Icon=%1\n").arg(icon).toUtf8()));
    Check(QImage{icon}.pixelColor(0, 0) == Qt::green);
    Check(RemoveCustomArtwork(ProgramId));
    Check(!create().contains("Icon="));
    Check(!SaveIconToFile(QDir{applications}.filesystemPath(), art));

    QtCommon::system.reset();
    QtCommon::provider.reset();
    QtCommon::vfs.reset();
}
#endif

} // namespace

// The application's dialogs. Decline the fullscreen prompt when creating a shortcut.
namespace QtCommon::Frontend {
namespace {
class TestProgressDialog final : public QtProgressDialog {
public:
    using QtProgressDialog::QtProgressDialog;
    bool wasCanceled() const override {
        return false;
    }
    void setWindowModality(Qt::WindowModality) override {}
    void setMinimumDuration(int) override {}
    void setAutoClose(bool) override {}
    void setAutoReset(bool) override {}
    void setTitle(QString) override {}
    void setLabelText(QString) override {}
    void setMinimum(int) override {}
    void setMaximum(int) override {}
    void setValue(int) override {}
    bool close() override {
        return true;
    }
    void show() override {}
};
} // namespace

StandardButton ShowMessage(Icon, const QString&, const QString&, StandardButtons, QObject*) {
    return NoButton;
}
bool ShowChoice(Icon, const QString&, const QString&, const QString&, const QString&, ChoiceKind,
                QObject*) {
    return false;
}
std::unique_ptr<QtProgressDialog> newProgressDialog(const QString& label,
                                                    const QString& cancel_button, int minimum,
                                                    int maximum, Qt::WindowFlags flags) {
    return std::make_unique<TestProgressDialog>(label, cancel_button, minimum, maximum, nullptr,
                                                flags);
}
QtProgressDialog* newProgressDialogPtr(const QString& label, const QString& cancel_button,
                                       int minimum, int maximum, Qt::WindowFlags flags) {
    return new TestProgressDialog(label, cancel_button, minimum, maximum, nullptr, flags);
}
} // namespace QtCommon::Frontend

namespace QtCommon::FilePicker {
QString ChooseOpenFile(QWidget*, const QString&, const QString&, const QString&, QString*) {
    return picked_open_file;
}
QStringList GetOpenFileNames(QWidget*, const QString&, const QString&, const QString&, QString*) {
    return {};
}
QString ChooseSaveFile(QWidget*, const QString&, const QString&, const QString&, QString*) {
    return {};
}
QString GetExistingDirectory(QWidget*, const QString&, const QString&) {
    return {};
}
} // namespace QtCommon::FilePicker

int main(int argc, char** argv) {
    QTemporaryDir root;
    Check(root.isValid());
    for (const char* variable : {"XDG_DATA_HOME", "XDG_CACHE_HOME", "XDG_CONFIG_HOME",
                                 "EDEN_APPDATA_ROAMING"}) {
        qputenv(variable, QDir::toNativeSeparators(root.path()).toLocal8Bit());
    }
    QApplication app{argc, argv};

    const QString games = root.path() + QStringLiteral("/games");
    Check(QDir{}.mkpath(games));
    constexpr int GameCount = 3;
    for (int i = 0; i < GameCount; ++i) {
        const bool solid = i != 0;
        const u64 title_id = 0x0100000000010000ULL + (static_cast<u64>(i) << 16);
        QFile file{games + QStringLiteral("/game%1.%2")
                                .arg(i)
                                .arg(solid ? QStringLiteral("nsz") : QStringLiteral("nsp"))};
        Check(file.open(QIODevice::WriteOnly));
        const auto bytes = MakeGame(title_id, static_cast<u8>(0x11 * (i + 1)), solid);
        Check(file.write(reinterpret_cast<const char*>(bytes.data()), qint64(bytes.size())) ==
              qint64(bytes.size()));
    }

    UISettings::values.cache_game_list.SetValue(false);
    Settings::values.ext_content_from_game_dirs.SetValue(true);
    CheckUnicodeWatchPaths(root.path());
    CheckDistinctUnicodeSiblings(root.path(), true);
    CheckDistinctUnicodeSiblings(root.path(), false);
    CheckLibraryNotifications(root.path());
    CheckLibraryChangesNoticed(root.path(), true);
    CheckLibraryChangesNoticed(root.path(), false);
    CheckFolderMadeDuringScan(root.path());
    CheckReplacingEmptySnapshot(root.path());
    CheckActiveUpdateLabel(root.path());
    CheckInstallPausesScan(root.path());
    Core::System system{Service::Account::ProfileStorage::Scratch};
    auto vfs = std::make_shared<RealVfsFilesystem>();
    ManualContentProvider provider;
    system.SetContentProvider(std::make_unique<ContentProviderUnion>());
    system.RegisterContentProvider(ContentProviderUnionSlot::FrontendManual, &provider);
    system.GetFileSystemController().CreateFactories(*vfs);
    PlayTime::PlayTimeManager play_time;
    GameListModel model{vfs, &provider, play_time, system};

    struct Batch {
        int games;
        std::size_t application_paths;
        bool content_ready;
        bool scanning;
    };
    std::vector<Batch> batches;
    bool rows_ready_while_scanning = false;
    QObject::connect(&model, &GameListModel::RowsAdded, [&] {
        batches.push_back({CountGames(model.invisibleRootItem()),
                           provider.ListApplicationFiles().size(), model.IsContentReady(),
                           model.IsVerifying()});
    });
    QObject::connect(&model, &GameListModel::RowsReady, [&] {
        rows_ready_while_scanning |= model.IsVerifying();
    });
    QEventLoop loop;
    QObject::connect(&model, &GameListModel::PopulatingCompleted, &loop, &QEventLoop::quit);
    QTimer::singleShot(60000, &loop, [&loop] { loop.exit(1); });
    QVector<UISettings::GameDir> dirs{{.path = games.toStdString(), .deep_scan = false}};
    model.PopulateAsync(dirs);
    Check(loop.exec() == 0);

    Check(CountGames(model.invisibleRootItem()) == GameCount);
    // One batch per game, each before the scan ended, the first with only its own game.
    Check(batches.size() == GameCount);
    for (std::size_t i = 0; i < batches.size(); ++i) {
        Check(batches[i].games == static_cast<int>(i) + 1);
        // A game started now stops the scan, so the rows shown already have their paths.
        Check(batches[i].application_paths == i + 1);
        Check(batches[i].content_ready);
        Check(batches[i].scanning);
    }
    // The view was shown before the first row instead of after the last.
    Check(rows_ready_while_scanning);

    CheckNonBootableNcaFoldersHidden(root.path());
    CheckLaunchRegistersBaseForUpdate(root.path());
    CheckLaunchPathLengths(root.path());
    const QString deep = root.path() + QStringLiteral("/日本/") + QString(255, u'g');
    Check(QDir{}.mkpath(deep));
    CheckLaunchRegistersBaseForUpdate(deep);
    CheckNonBootableNcaFoldersHidden(deep);
#ifdef Q_OS_WIN
    CheckShortcutIconAlpha(root.path());
#elif defined(Q_OS_LINUX)
    CheckShortcutArtwork(root.path());
#endif
    return 0;
}
