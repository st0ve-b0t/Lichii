// SPDX-FileCopyrightText: Copyright 2026 Lichii contributors
// SPDX-License-Identifier: GPL-3.0-or-later

// A cold scan adds each game's row, and its path for HOME, as soon as it is read, and says the
// content provider is complete before the last row, so a game can start while the rest are read.

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <source_location>
#include <string>
#include <utility>
#include <vector>

#include <QApplication>
#include <QDir>
#include <QElapsedTimer>
#include <QEventLoop>
#include <QFile>
#include <QTemporaryDir>
#include <QTimer>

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

#if !defined(QT_STATICPLUGIN) || defined(__APPLE__)
#define VMA_IMPLEMENTATION
#include "video_core/vulkan_common/vma.h"
#endif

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

} // namespace

// The application's dialogs, which linking content.cpp needs. No test here opens one.
namespace QtCommon::Frontend {
StandardButton ShowMessage(Icon, const QString&, const QString&, StandardButtons, QObject*) {
    return NoButton;
}
bool ShowChoice(Icon, const QString&, const QString&, const QString&, const QString&, ChoiceKind,
                QObject*) {
    return false;
}
std::unique_ptr<QtProgressDialog> newProgressDialog(const QString&, const QString&, int, int,
                                                    Qt::WindowFlags) {
    return nullptr;
}
QtProgressDialog* newProgressDialogPtr(const QString&, const QString&, int, int, Qt::WindowFlags) {
    return nullptr;
}
} // namespace QtCommon::Frontend

namespace QtCommon::FilePicker {
QString ChooseOpenFile(QWidget*, const QString&, const QString&, const QString&, QString*) {
    return {};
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
    CheckLibraryNotifications(root.path());
    CheckLibraryChangesNoticed(root.path(), true);
    CheckLibraryChangesNoticed(root.path(), false);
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
    return 0;
}
