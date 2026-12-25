// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <exception>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <QCloseEvent>
#include <QDateTime>
#include <QDesktopServices>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QEventLoop>
#include <QFutureWatcher>
#include <QHeaderView>
#include <QInputDialog>
#include <QLabel>
#include <QLineEdit>
#include <QLocale>
#include <QMessageBox>
#include <QProgressDialog>
#include <QPushButton>
#include <QRegularExpression>
#include <QScopedValueRollback>
#include <QTreeWidget>
#include <QUrl>
#include <QVBoxLayout>
#include <QtConcurrentRun>
#include <fmt/format.h>
#include <fmt/ranges.h>

#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/string_util.h"
#include "core/core.h"
#include "core/file_sys/control_metadata.h"
#include "core/file_sys/patch_manager.h"
#include "core/file_sys/savedata_factory.h"
#include "core/hle/service/acc/profile_manager.h"
#include "frontend_common/save_recovery.h"
#include "lichii/save_recovery_dialog.h"
#include "lichii/spotlight/dialog.h"
#include "lichii/spotlight/theme.h"
#include "lichii/spotlight/widgets.h"
#include "lichii/tools_dialog_layout.h"
#include "qt_common/qt_common.h"

namespace {

namespace fs = std::filesystem;
namespace Recovery = FrontendCommon::SaveRecovery;
using Common::FS::EdenPath;
using Service::Account::ProfileManager;
using D = SaveRecoveryDialog;

QString PathText(const fs::path& path) {
    return QDir::toNativeSeparators(QString::fromStdString(Common::FS::PathToUTF8String(path)));
}

QString DateText(fs::file_time_type time) {
#ifdef _MSC_VER
    const auto system_time = std::chrono::clock_cast<std::chrono::system_clock>(time);
#else
    const auto system_time = fs::file_time_type::clock::to_sys(time);
#endif
    const auto milliseconds =
        std::chrono::duration_cast<std::chrono::milliseconds>(system_time.time_since_epoch());
    return QLocale().toString(QDateTime::fromMSecsSinceEpoch(milliseconds.count()),
                              QLocale::ShortFormat);
}

u64 ParseHex(std::string_view text) {
    u64 value{};
    std::from_chars(text.data(), text.data() + text.size(), value, 16);
    return value;
}

Common::UUID LegacyUuid(std::string_view folder_name) {
    const u128 words{ParseHex(folder_name.substr(16)), ParseHex(folder_name.substr(0, 16))};
    return Common::UUID{std::bit_cast<std::array<u8, 16>>(words)};
}

Recovery::Target SaveTarget(Common::UUID uuid) {
    const auto& save_dir = Common::FS::GetEdenPath(EdenPath::SaveDir);
    const auto path = [&save_dir, uuid](bool future) {
        const fs::path relative =
            FileSys::SaveDataFactory::GetUserGameSaveDataRoot(uuid.AsU128(), future);
        return save_dir / relative.relative_path();
    };
    return {path(false), path(true)};
}

QLabel* AddText(QVBoxLayout& layout, const Spotlight::ToolsDialogLayout& look,
                const QString& text) {
    auto* label = new QLabel(text);
    label->setFont(Spotlight::Font(look.active ? look.Px(20, 14, 14) : 13, 400));
    Spotlight::SetTextColor(label, Spotlight::Color::TextSecondary());
    label->setTextFormat(Qt::PlainText);
    label->setWordWrap(true);
    layout.addWidget(label);
    return label;
}

QVBoxLayout* SetUpCard(Spotlight::Dialog& dialog, const Spotlight::ToolsDialogLayout& look,
                       QStringView icon, const QColor& tint, int width) {
    dialog.SetIcon(icon, tint);
    dialog.SetCardWidth(look.CardWidth(width, 1000, width));
    auto* layout = new QVBoxLayout(&dialog);
    layout->setContentsMargins(0, 0, 0, 0);
    layout->setSpacing(look.active ? look.Px(22, 14, 14) : 12);
    return layout;
}

void StyleTree(QTreeWidget& tree, const Spotlight::ToolsDialogLayout& look) {
    using namespace Spotlight;
    tree.setFrameShape(QFrame::NoFrame);
    tree.setUniformRowHeights(true);
    tree.setStyleSheet(
        QStringLiteral(
            "QTreeWidget { background: %1; border: 1px solid %2; border-radius: 12px; color: %3; "
            "outline: none; padding: 4px; font-size: %7px; }"
            "QTreeWidget::item { min-height: %8px; padding: 0 6px; }"
            "QTreeWidget::item:selected { background: %4; color: %3; }"
            "QHeaderView { background: transparent; border: none; }"
            "QHeaderView::section { background: transparent; color: %5; border: none; "
            "border-bottom: 1px solid %6; padding: 8px 6px; font-size: %7px; font-weight: 600; }")
            .arg(CssColor(Color::FillFaint()), CssColor(Color::StrokeSubtle()),
                 CssColor(Color::Text()), CssColor(Color::AccentSoft()),
                 CssColor(Color::TextSecondary()), CssColor(Color::Divider()))
            .arg(look.active ? look.Px(20, 14, 14) : 13)
            .arg(look.active ? look.Px(54, 40, 44) : 32));
}

// Shows every path in full: a message box cuts off a word that is wider than the box, so the parts
// of a path get invisible places to wrap. The log has the plain paths.
void Notice(QWidget* parent, QMessageBox::Icon icon, const QString& title, QString text,
            const fs::path& folder = {}) {
    static const QRegularExpression part_end(QStringLiteral("([/\\\\_-])"));
    text.replace(part_end, QStringLiteral("\\1\u200B"));
    QMessageBox box(icon, title, text, QMessageBox::Ok, parent);
    box.setTextFormat(Qt::PlainText);
    auto* open = folder.empty()
                     ? nullptr
                     : box.addButton(D::tr("Open backup folder"), QMessageBox::ActionRole);
    box.setDefaultButton(QMessageBox::Ok);
    box.exec();
    if (open && box.clickedButton() == open) {
        QDesktopServices::openUrl(
            QUrl::fromLocalFile(QString::fromStdString(Common::FS::PathToUTF8String(folder))));
    }
}

QString TitleText(const std::string& id) {
    const auto identifier = QString::fromStdString(id);
    const FileSys::PatchManager patch{ParseHex(id), QtCommon::system->GetFileSystemController(),
                                      QtCommon::system->GetContentProvider()};
    if (const auto control = patch.GetControlMetadata().first) {
        const auto name = QString::fromStdString(control->GetApplicationName());
        if (!name.isEmpty()) {
            return D::tr("%1 (%2)").arg(name, identifier);
        }
    }
    return identifier;
}

struct SourceFolder {
    fs::path path;
    std::optional<Recovery::Plan> summary;
    QString error;
};

struct MergeCandidate {
    QString label;
    Recovery::Plan plan;
};

bool ConfirmMerge(QWidget* parent, const MergeCandidate& candidate) {
    const auto& titles = candidate.plan.titles;
    const auto conflicts =
        std::ranges::count_if(titles, [](const auto& title) { return !title.conflicts.empty(); });
    Spotlight::Dialog dialog(parent);
    dialog.setWindowTitle(conflicts ? D::tr("Review save conflicts") : D::tr("Review save merge"));
    const Spotlight::ToolsDialogLayout look(&dialog);
    auto* layout = SetUpCard(dialog, look, u"floppy-disk", Spotlight::Color::Info(), 660);
    AddText(*layout, look, D::tr("Destination: %1").arg(candidate.label));
    AddText(*layout, look,
            D::tr("Games without a save in this profile: %1 of %2. Their saves will be moved to "
                  "this profile.")
                .arg(qsizetype(titles.size()) - conflicts)
                .arg(qsizetype(titles.size())));
    if (conflicts) {
        AddText(*layout, look,
                D::tr("For the games below, the profile's save stays in use and the unlinked save "
                      "goes to the backup only. To play from the unlinked saves instead, cancel "
                      "and choose \"Restore as a user\"."));
        auto* list = new QTreeWidget;
        list->setRootIsDecorated(false);
        StyleTree(*list, look);
        list->setHeaderLabels(
            {D::tr("Game"), D::tr("Profile save · kept"), D::tr("Unlinked save · backed up")});
        list->header()->setSectionResizeMode(QHeaderView::Stretch);
        for (const auto& title : titles) {
            const auto name = TitleText(title.id);
            for (const auto& conflict : title.conflicts) {
                auto* row = new QTreeWidgetItem(
                    list, {name, DateText(conflict.latest_write), DateText(title.latest_write)});
                row->setToolTip(0, name);
                row->setToolTip(1, PathText(conflict.path));
                row->setToolTip(2, PathText(title.path));
            }
        }
        layout->addWidget(list);
    }
    AddText(*layout, look,
            D::tr("Lichii will verify a backup of the entire folder before making changes."));
    auto* buttons = new QDialogButtonBox(QDialogButtonBox::Cancel);
    auto* merge = buttons->addButton(D::tr("Merge saves"), QDialogButtonBox::AcceptRole);
    merge->setAutoDefault(false);
    buttons->button(QDialogButtonBox::Cancel)->setDefault(true);
    QObject::connect(buttons, &QDialogButtonBox::accepted, &dialog, &QDialog::accept);
    QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    layout->addWidget(buttons);
    return dialog.exec() == QDialog::Accepted;
}

std::optional<Recovery::Plan> SelectMerge(QWidget* parent, ProfileManager& profiles,
                                          const fs::path& source) {
    QStringList labels;
    std::vector<MergeCandidate> candidates;
    QString error;
    int recommended = -1;
    int non_conflicting = 0;
    for (const auto uuid : profiles.FindExistingProfileUUIDs()) {
        Service::Account::ProfileBase profile{};
        if (!profiles.GetProfileBase(uuid, profile)) {
            continue;
        }
        const auto target = SaveTarget(uuid);
        try {
            auto plan = Recovery::Inspect(source, target);
            if (!plan.merge_blocker.empty()) {
                error = QString::fromStdString(plan.merge_blocker);
                continue;
            }
            const auto name = Common::StringFromFixedZeroTerminatedBuffer(
                reinterpret_cast<const char*>(profile.username.data()), profile.username.size());
            const auto label = D::tr("%1 (%2)").arg(QString::fromStdString(name),
                                                    PathText(target.legacy.filename()));
            const auto clashes = std::ranges::count_if(
                plan.titles, [](const auto& title) { return !title.conflicts.empty(); });
            if (clashes == 0) {
                recommended = static_cast<int>(candidates.size());
                ++non_conflicting;
            }
            candidates.push_back({label, std::move(plan)});
            labels << (clashes == 0 ? label : D::tr("%1 · %2 overlapping").arg(label).arg(clashes));
        } catch (const std::exception& e) {
            error = QString::fromUtf8(e.what());
            LOG_WARNING(Frontend, "Could not inspect save recovery target {}: {}", uuid.RawString(),
                        e.what());
        }
    }
    if (labels.empty()) {
        Notice(parent, QMessageBox::Warning, D::tr("Cannot merge save data"),
               D::tr("No profile is available for this merge. The save folder has not changed.\n%1")
                   .arg(error));
        return std::nullopt;
    }
    if (non_conflicting == 1) {
        labels[recommended] = D::tr("%1 · recommended").arg(labels[recommended]);
    }
    bool accepted{};
    const auto label = QInputDialog::getItem(
        parent, D::tr("Choose a profile"), D::tr("Move the selected folder's saves into:"), labels,
        non_conflicting == 1 ? recommended : 0, false, &accepted);
    if (!accepted) {
        return std::nullopt;
    }
    auto& candidate = candidates[labels.indexOf(label)];
    if (!ConfirmMerge(parent, candidate)) {
        return std::nullopt;
    }
    return std::move(candidate.plan);
}

bool Restore(QWidget* parent, ProfileManager& profiles, const fs::path& source) {
    const auto uuid = LegacyUuid(source.filename().string());
    const auto target = SaveTarget(uuid);
    const auto compatible = [&source, &target] {
        const auto plan = Recovery::Inspect(source);
        if (!plan.merge_blocker.empty() || plan.titles.empty() ||
            !fs::equivalent(source, target.legacy)) {
            return false;
        }
        const auto id = PathText(source.filename());
        if (std::ranges::any_of(
                fs::directory_iterator(source.parent_path()), [&](const auto& entry) {
                    return PathText(entry.path().filename()).compare(id, Qt::CaseInsensitive) ==
                               0 &&
                           !fs::equivalent(entry.path(), source);
                })) {
            return false;
        }
        return std::ranges::all_of(plan.titles, [&target](const auto& title) {
            const auto future_title = fmt::format("{:016X}", ParseHex(title.id) & ~0xFFULL);
            return fs::equivalent(title.path, target.legacy / title.id) &&
                   !fs::exists(fs::symlink_status(target.future / future_title / "0"));
        });
    };
    if (!compatible()) {
        Notice(parent, QMessageBox::Warning, D::tr("Cannot restore as a user"),
               D::tr("Lichii cannot read every save in place for this user. Try merging into an "
                     "existing profile or backing up the folder instead."));
        return false;
    }
    bool accepted{};
    const auto name =
        QInputDialog::getText(
            parent, D::tr("Restore as a user"),
            D::tr("Name the new user for these saves. The save files will stay where they are."),
            QLineEdit::Normal, D::tr("Recovered saves"), &accepted)
            .trimmed();
    if (!accepted) {
        return false;
    }
    const auto username = name.toUtf8();
    if (username.isEmpty() ||
        username.size() > qsizetype(Service::Account::profile_username_size)) {
        Notice(parent, QMessageBox::Warning, D::tr("Cannot restore as a user"),
               D::tr("Enter a shorter, non-empty user name."));
        return false;
    }
    if (!compatible() || !profiles.RestoreUser(uuid, username.toStdString())) {
        LOG_ERROR(Frontend, "Could not restore user for save folder {}",
                  Common::FS::PathToUTF8String(source));
        Notice(parent, QMessageBox::Warning, D::tr("Cannot restore as a user"),
               D::tr("Lichii could not register the user. The save folder has not changed."));
        return false;
    }
    LOG_INFO(Frontend, "Restored user for save folder {}", Common::FS::PathToUTF8String(source));
    Notice(parent, QMessageBox::Information, D::tr("Save data restored"),
           D::tr("Select \"%1\" in your profile settings to use these saves. The save files stayed "
                 "where they were.")
               .arg(name));
    return true;
}

class RecoveryProgress final : public QProgressDialog {
public:
    using QProgressDialog::QProgressDialog;

    void reject() override {}

protected:
    void closeEvent(QCloseEvent* event) override {
        event->ignore();
    }
};

bool MoveSaves(QWidget* parent, const Recovery::Plan& plan, Recovery::Action action) {
    const auto eden_dir = Common::FS::GetEdenPath(EdenPath::EdenDir);
    RecoveryProgress progress(D::tr("Copying and verifying save data…"), {}, 0, 0, parent);
    progress.setWindowTitle(D::tr("Recover save data"));
    progress.setWindowModality(Qt::ApplicationModal);
    progress.setCancelButton(nullptr);
    progress.setWindowFlag(Qt::WindowCloseButtonHint, false);
    progress.show();
    QString error;
    QFutureWatcher<std::optional<Recovery::Result>> watcher;
    QEventLoop wait;
    QObject::connect(&watcher, &QFutureWatcherBase::finished, &wait, &QEventLoop::quit);
    watcher.setFuture(
        QtConcurrent::run([&plan, &error, &eden_dir, action]() -> std::optional<Recovery::Result> {
            try {
                return Recovery::Execute(plan, eden_dir, action);
            } catch (const std::exception& e) {
                error = QString::fromUtf8(e.what());
                return std::nullopt;
            }
        }));
    wait.exec();
    const auto result = watcher.result();
    progress.hide();
    if (!result) {
        LOG_ERROR(Frontend, "Save recovery failed for {}: {}",
                  Common::FS::PathToUTF8String(plan.source), error.toStdString());
        Notice(parent, QMessageBox::Warning, D::tr("Could not recover save data"),
               D::tr("The original save folder was left in place.\n\n%1").arg(error));
        return false;
    }

    const auto backup = PathText(result->backup_directory);
    LOG_INFO(Frontend, "Save recovery {}: source {}, destination {}, backup {}, moved titles [{}]",
             action == Recovery::Action::Merge ? "merged" : "backed up and hid",
             Common::FS::PathToUTF8String(plan.source),
             plan.target ? Common::FS::PathToUTF8String(plan.target->legacy) : "(none)",
             Common::FS::PathToUTF8String(result->backup_directory),
             fmt::join(result->merged_titles, ", "));
    auto message = action == Recovery::Action::Merge
                       ? D::tr("Game saves moved to the selected profile: %1. Existing saves were "
                               "kept.\n\nFull backup:\n%2")
                             .arg(qsizetype(result->merged_titles.size()))
                             .arg(backup)
                       : D::tr("The folder is no longer shown as unlinked. Your save data is in "
                               "this verified backup:\n%1")
                             .arg(backup);
    LOG_INFO(Frontend, "Save recovery kept the original at {}",
             Common::FS::PathToUTF8String(result->retained_original));
    if (result->original_differs) {
        LOG_WARNING(Frontend, "Save recovery could not verify that the retained original still "
                              "matches its backup");
        message += D::tr("\n\nThe original may have changed during recovery. It may contain newer "
                         "progress than the backup or the merged saves.");
    }
    message += D::tr("\n\nOriginal folder, kept separately for safety:\n%1")
                   .arg(PathText(result->retained_original));
    Notice(parent, QMessageBox::Information, D::tr("Save recovery complete"), message,
           result->backup_directory);
    return true;
}

} // namespace

void SaveRecoveryDialog::Run(QWidget* parent) {
    auto& profiles = QtCommon::system->GetProfileManager();
    auto ids = profiles.FindOrphanedProfiles();
    if (ids.empty()) {
        return;
    }
    std::ranges::sort(ids);

    std::vector<SourceFolder> sources;
    Spotlight::Dialog dialog(parent);
    dialog.setWindowTitle(D::tr("Some saves aren't linked to a user"));
    const Spotlight::ToolsDialogLayout look(&dialog);
    auto* layout = SetUpCard(dialog, look, u"floppy-disk", Spotlight::Color::Warning(), 760);
    AddText(*layout, look,
            D::tr("Lichii found save folders that belong to none of your users. They may hold your "
                  "game progress, so don't delete them. It's safe to leave them where they are, "
                  "but games can't find the saves in them.\n\nNothing changes until you choose an "
                  "action below. Close any other emulator that uses this folder first."));
    auto* folders = new QTreeWidget;
    folders->setHeaderLabels({D::tr("Save folder / game"), D::tr("Last modified")});
    StyleTree(*folders, look);
    folders->header()->setStretchLastSection(false);
    folders->header()->setSectionResizeMode(0, QHeaderView::Stretch);
    folders->header()->setSectionResizeMode(1, QHeaderView::ResizeToContents);
    layout->addWidget(folders, 1);

    const auto base = SaveTarget({}).legacy.parent_path();
    for (const auto& id : ids) {
        SourceFolder source{.path = base / id, .summary = std::nullopt, .error = {}};
        auto* row = new QTreeWidgetItem(folders);
        row->setData(0, Qt::UserRole, static_cast<int>(sources.size()));
        row->setToolTip(0, PathText(source.path));
        try {
            source.summary = Recovery::Inspect(source.path);
            row->setText(0, D::tr("%1 · Games: %2")
                                .arg(QString::fromStdString(id))
                                .arg(qsizetype(source.summary->titles.size())));
            row->setText(1, DateText(source.summary->latest_write));
            for (const auto& title : source.summary->titles) {
                auto* child =
                    new QTreeWidgetItem(row, {TitleText(title.id), DateText(title.latest_write)});
                child->setToolTip(0, PathText(title.path));
            }
        } catch (const std::exception& e) {
            row->setText(0, QString::fromStdString(id));
            row->setText(1, D::tr("Unavailable"));
            source.error = QString::fromUtf8(e.what());
            LOG_WARNING(Frontend, "Could not inspect unlinked save folder {}: {}", id, e.what());
        }
        sources.push_back(std::move(source));
    }

    auto* path = AddText(*layout, look, {});
    path->setTextInteractionFlags(Qt::TextSelectableByMouse);
    AddText(
        *layout, look,
        D::tr("\"Restore as a user\" gives these saves their own user and moves nothing. \"Merge "
              "into a profile\" adds them to a user you already have and never replaces a save "
              "there. "
              "Merging and backing up both keep a full copy of the folder."));
    auto* buttons = new QDialogButtonBox(look.phone ? Qt::Vertical : Qt::Horizontal);
    auto* restore = buttons->addButton(D::tr("Restore as a user"), QDialogButtonBox::ActionRole);
    auto* merge = buttons->addButton(D::tr("Merge into a profile"), QDialogButtonBox::ActionRole);
    auto* backup = buttons->addButton(D::tr("Back up and hide"), QDialogButtonBox::ActionRole);
    auto* later = buttons->addButton(D::tr("Not now"), QDialogButtonBox::RejectRole);
    for (auto* action : {restore, merge, backup}) {
        action->setAutoDefault(false);
    }
    later->setDefault(true);
    QObject::connect(buttons, &QDialogButtonBox::rejected, &dialog, &QDialog::reject);
    layout->addWidget(buttons);

    const auto selected_row = [folders]() {
        auto* item = folders->currentItem();
        return item && item->parent() ? item->parent() : item;
    };
    const auto selected = [&]() -> SourceFolder* {
        auto* item = selected_row();
        return item ? &sources[item->data(0, Qt::UserRole).toInt()] : nullptr;
    };
    QObject::connect(folders, &QTreeWidget::currentItemChanged, &dialog, [&] {
        const auto* source = selected();
        const bool readable = source && source->summary.has_value();
        const bool can_merge =
            readable && !source->summary->titles.empty() && source->summary->merge_blocker.empty();
        const bool user_slot = profiles.GetUserCount() < Service::Account::MAX_USERS;
        restore->setEnabled(can_merge && user_slot);
        merge->setEnabled(can_merge && Recovery::SupportsMoves());
        backup->setEnabled(readable && Recovery::SupportsMoves());
        path->setText(!source ? QString{} : D::tr("Folder: %1").arg(PathText(source->path)));
        if (source && !source->error.isEmpty()) {
            path->setText(path->text() +
                          D::tr("\nLichii could not read this folder: %1").arg(source->error));
        } else if (readable && !source->summary->merge_blocker.empty()) {
            path->setText(path->text() + QStringLiteral("\n") +
                          QString::fromStdString(source->summary->merge_blocker));
        } else if (readable && !Recovery::SupportsMoves()) {
            path->setText(path->text() +
                          D::tr("\nThis platform cannot safely move save folders. You can still "
                                "restore supported folders as a user."));
        } else if (can_merge && !user_slot) {
            path->setText(path->text() + D::tr("\nNo space for another user. You can still merge "
                                               "or back up these saves."));
        }
    });
    auto* first = folders->topLevelItem(0);
    first->setExpanded(true);
    folders->setCurrentItem(first);

    bool busy = false;
    const auto resolve = [&](auto operation) {
        if (busy || !selected()) {
            return;
        }
        const QScopedValueRollback guard(busy, true);
        auto* row = selected_row();
        const auto& source = *selected();
        try {
            if (!operation(source)) {
                return;
            }
            delete folders->takeTopLevelItem(folders->indexOfTopLevelItem(row));
            if (!folders->topLevelItemCount()) {
                dialog.accept();
            } else if (!folders->currentItem()) {
                folders->setCurrentItem(folders->topLevelItem(0));
            }
        } catch (const std::exception& e) {
            LOG_ERROR(Frontend, "Save recovery failed for {}: {}",
                      Common::FS::PathToUTF8String(source.path), e.what());
            Notice(&dialog, QMessageBox::Warning, D::tr("Could not recover save data"),
                   D::tr("The original save folder was left in place.\n\n%1")
                       .arg(QString::fromUtf8(e.what())));
        }
    };
    QObject::connect(restore, &QPushButton::clicked, &dialog, [&] {
        resolve(
            [&](const SourceFolder& source) { return Restore(&dialog, profiles, source.path); });
    });
    QObject::connect(merge, &QPushButton::clicked, &dialog, [&] {
        resolve([&](const SourceFolder& source) {
            const auto plan = SelectMerge(&dialog, profiles, source.path);
            return plan && MoveSaves(&dialog, *plan, Recovery::Action::Merge);
        });
    });
    QObject::connect(backup, &QPushButton::clicked, &dialog, [&] {
        resolve([&](const SourceFolder& source) {
            QMessageBox confirm(
                QMessageBox::Question, D::tr("Back up and hide"),
                D::tr("Move this folder out of the active saves after Lichii has verified a copy "
                      "in its save-recovery folder?"),
                QMessageBox::Ok | QMessageBox::Cancel, &dialog);
            confirm.setDefaultButton(QMessageBox::Cancel);
            return confirm.exec() == QMessageBox::Ok &&
                   MoveSaves(&dialog, Recovery::Inspect(source.path), Recovery::Action::Backup);
        });
    });
    if (dialog.exec() == QDialog::Rejected) {
        LOG_INFO(Frontend, "Deferred recovery for {} unlinked save folders",
                 folders->topLevelItemCount());
    }
}
