// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <string_view>

#include <QFutureSynchronizer>
#include <QFutureWatcher>
#include <QObject>
#include <QPointer>
#include <QString>
#include <QTimer>

#include "core/debugger/nx2_bug_bundle.h"
#include "core/debugger/nx2_freeze_watch.h"
#include "frontend_common/automatic_report.h"
#include "frontend_common/bug_report_upload.h"

class AutomaticReportView;
class BugReportCard;
class BugReportDialog;
class ReportNews;
class QWidget;

namespace Core {
class System;
}

/// Help → Report a Bug and its hotkey: captures the moment the player asked, shows the panel,
/// writes the ZIP (docs/nx2/bug-bundle.md) and sends it, or saves it in a build without a report
/// server. Also sends the automatic reports (docs/nx2/automatic-reports.md).
class BugReporter final : public QObject {
    Q_OBJECT

public:
    /// The panel and the card sit in the corner of `area`, the game, or of the window without one.
    BugReporter(Core::System& system, QWidget* area, QWidget* window, bool automatic, bool nightly);
    ~BugReporter() override;

    /// False in a build without a report server, which only saves the ZIP.
    bool CanSend() const {
        return !server.empty();
    }
    void Open();
    /// The game is about to stop: the report goes on with what it has.
    void StopCapture();
    /// Lichii is closing. Waits for a report being written, which is sent at the next start.
    void Close();

    /// The player's answer. False also drops what is still to be sent and the crash records.
    void SetAutomatic(bool on);
    /// The game that starts or runs.
    void SetGame(u64 program_id, std::string title, std::string version, std::string gpu = {});
    void ClearGame();
    /// Reports the crashes of earlier sessions. Does nothing with automatic reports off.
    void ReportCrashes();
    /// Reports that the game of SetGame did not start, for a reason LaunchFailure knows.
    void ReportLaunchFailure(std::string_view reason);

    /// What happened to the sent reports, or null in a build without a report server.
    ReportNews* News() const {
        return news;
    }
    /// Tells which fixes came with an update, once the card is free and `may_show_fixed` allows it.
    void ShowFixed();
    std::function<bool()> may_show_fixed;

signals:
    void UpdateRequested();
    void SeeReportsRequested();

private:
    struct ManualReport {
        std::shared_ptr<std::atomic<bool>> stop;
        /// The player cancelled it on the card
        std::shared_ptr<std::atomic<bool>> cancelled;
        std::shared_ptr<Core::Nx2Debug::BugBundle> bundle;
        /// The capture's error, empty when it ran.
        QFuture<QString> capture;
        std::string description;
        bool send{};
        bool shrunk{};
    };
    struct Written {
        bool queued{};
        Core::Nx2Debug::BugBundle::Result result;
        QString error;
    };

    void Submit(const QString& description, bool send);
    void Write(u64 size_limit);
    void OnWritten();
    void Cancel();
    void OnUpdate(const BugReports::Update& update);
    void OnAutomaticUpdate(const BugReports::Update& update);
    /// An automatic report, and the crash record it came from, which stays until the player had the
    /// time to stop the report.
    struct Pending {
        BugReports::AutomaticReport report;
        std::filesystem::path record;
    };
    /// The automatic report on the card
    struct Shown : Pending {
        /// Its name in the queue, empty while the player can still stop it
        std::filesystem::path name;
        QString id;
        /// Until it is sent or, once it is, until another may take its place
        int seconds{};
        bool settled{};
    };
    /// Shows the next automatic report when nothing else needs the card.
    void ShowNext();
    void Tick();
    void SendShown();
    /// Forgets the report on the card, and stops it if it isn't sent.
    void DropShown();
    void Settle();
    void ViewAutomatic();
    /// Deletes a sent report from the server and this PC, and tells the view how that went.
    void DeleteAutomaticReport(AutomaticReportView* view, const QString& id);
    void PresentFixed();
    void SeeReport(const QString& id);
    /// Says that the game looks stuck, once in a session. Only the log keeps what was measured.
    void OnFreeze(const Core::Nx2Debug::FreezeWatch::Notice& notice);

    Core::System& system;
    QWidget* area;
    QWidget* window;
    const std::string server;
    BugReports::ServerStatus server_status;
    QFutureWatcher<BugReports::ServerStatus> server_check;
    QPointer<BugReportDialog> dialog;
    BugReportCard* card;
    /// The report in the panel or on the card
    std::optional<ManualReport> report;
    std::filesystem::path followed;
    QFutureSynchronizer<QString> captures;
    QFutureWatcher<Written> writer;
    /// From Write to OnWritten, which runs a little after the writer has finished
    bool writing{};
    std::unique_ptr<BugReports::Queue> queue;
    ReportNews* news{};
    /// Fixes wait to be shown.
    bool fixed_waits{};
    /// The one report on the card about fixes, or empty for several
    QString fixed_report;

    bool automatic{};
    BugReports::SessionFacts facts;
    std::deque<Pending> pending;
    std::shared_ptr<Shown> shown;
    /// Runs while a report counts down or waits for the card
    QTimer ticker;

    /// Empty in a build that doesn't watch
    std::unique_ptr<Core::Nx2Debug::FreezeWatch> freeze_watch;
    QTimer heartbeat;
    Common::Nx2Activity::PictureHold hidden_window;
    /// The session in which the player was told
    s64 told_stuck{};
};
