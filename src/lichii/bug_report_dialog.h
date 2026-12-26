// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <vector>

#include <QImage>
#include <QPointer>
#include <QString>
#include <QTimer>
#include <QWidget>

#include "common/common_types.h"
#include "lichii/spotlight/dialog.h"

class QHBoxLayout;
class QLabel;
class QLineEdit;

namespace Spotlight {
class CircleButton;
class PillButton;
} // namespace Spotlight

class ReportNews;

namespace BugReports {
struct SentReport;
}

/// The Report a Bug panel in the corner of the game (Paper: 08 · Lichii · Ctrl+F12): the
/// screenshot, one optional line of text and Send, or Save in a build without a report server. The
/// game goes on behind it.
class BugReportDialog final : public Spotlight::Dialog {
    Q_OBJECT

public:
    struct Options {
        bool can_send{};
        /// Whether a game is loaded, so the report has pictures of it
        bool game{};
        /// The largest ZIP that would be sent
        u64 size_limit{};
    };

    BugReportDialog(Options options, QWidget* area, QWidget* parent);

    /// A null image says that there is no screenshot.
    void SetScreenshot(const QImage& image);
    void SetSizeLimit(u64 bytes);
    /// A line from the server, such as why reports wait. Shown as plain text.
    void SetServerMessage(const QString& message);

signals:
    /// Send, or save a ZIP to share by hand.
    void Submitted(const QString& description, bool send);

protected:
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    class Preview;
    /// Whether the report has pictures of the game
    enum class Pictures { No, Maybe, Yes };

    /// What the ZIP holds, for the player to read before it goes
    QString About(Pictures pictures) const;
    void Submit(bool send);
    void Fit();

    Options options;
    QWidget* area;
    Preview* preview{};
    QLineEdit* description{};
    QLabel* about{};
    QLabel* server_message{};
    QLabel* size{};
    QPoint placed;
};

/// The small card that follows a report (Paper: 09 · Lichii · Ctrl+F12, sent). It never takes the
/// focus from the game.
class BugReportCard final : public QWidget {
    Q_OBJECT

public:
    BugReportCard(QWidget* area, QWidget* parent);

    void ShowPreparing();
    /// Updates the card, and shows it only when `open`.
    void ShowSending(const QString& id, u64 sent, u64 bytes, bool open);
    void ShowWaiting(const QString& id, bool offline);
    void ShowSent(const QString& id);
    void ShowSaved(const QString& text);
    void ShowCancelled();
    void ShowFailed(const QString& text, bool can_retry);
    /// An automatic report that goes in a few seconds (Paper: 10 · Lichii · After a crash).
    void ShowReporting(const QString& what_happened, int seconds);
    void ShowReported(const QString& what_was_reported, const QString& id);

    /// Whether it shows a report that is not finished.
    bool IsBusy() const;
    /// The game shows nothing new. Nothing is sent.
    void ShowStuck(const QString& heading, const QString& body);
    /// Takes the place of ShowStuck if the player hasn't closed it.
    void ShowMovesAgain(const QString& heading, const QString& body);
    void HideStuck();
    /// The fixes that came with an update (Paper: 18). Stays until the player closes it.
    void ShowFixed(ReportNews& news, const std::vector<BugReports::SentReport>& reports);
    void ShowThanks(const QString& body);
    bool IsAboutFixes() const;
    /// AutomaticReportsNotice. Stays until the player closes it.
    void ShowNotice();
    bool IsNotice() const;

signals:
    void CancelRequested();
    void RetryRequested();
    void OpenFolderRequested();
    void ViewRequested();
    void ReportRequested();
    void FixedClosed();
    void StillHappensRequested();
    void SeeReportsRequested();
    void NoticeRead();
    void SettingsRequested();

protected:
    void paintEvent(QPaintEvent* event) override;
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    class Track;
    class IdRow;
    enum class Kind {
        Preparing,
        Sending,
        Waiting,
        Sent,
        Saved,
        Cancelled,
        Failed,
        Reporting,
        Reported,
        Stuck,
        MovesAgain,
        Fixed,
        Thanks,
        Notice,
    };

    void Present(Kind kind, const QString& title, const QString& text, const QString& id);
    void ApplyScale();
    void Fit();

    QWidget* area;
    Kind kind{Kind::Preparing};
    bool waiting_offline{};
    qreal scale = 1.0;
    QTimer hide_timer;
    QHBoxLayout* header{};
    QLabel* icon{};
    QLabel* title{};
    QLabel* amount{};
    Spotlight::CircleButton* close{};
    Track* track{};
    QLabel* text{};
    IdRow* id_row{};
    QWidget* actions{};
    Spotlight::PillButton* retry{};
    Spotlight::PillButton* open_folder{};
    Spotlight::PillButton* view{};
    Spotlight::PillButton* report{};
    Spotlight::PillButton* cancel{};
    /// For several fixes
    QWidget* fixes{};
    Spotlight::PillButton* still_happens{};
    Spotlight::PillButton* see_reports{};
    Spotlight::PillButton* ok{};
    Spotlight::PillButton* settings{};
};
