// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <filesystem>
#include <functional>
#include <string>
#include <vector>

#include <QColor>
#include <QKeySequence>
#include <QObject>
#include <QPixmap>
#include <QSet>
#include <QString>
#include <QWidget>

#include "frontend_common/bug_report_upload.h"
#include "lichii/spotlight/dialog.h"

class QBoxLayout;
class QLabel;
class QVBoxLayout;

/// The sent bug reports and what happened to them, for every place in Lichii that shows them.
class ReportNews final : public QObject {
    Q_OBJECT

public:
    ReportNews(const std::string& server, const std::filesystem::path& directory,
               const BugReports::Player& player, QObject* parent);
    ~ReportNews() override;

    /// Newest first
    const std::vector<BugReports::SentReport>& Reports() const {
        return reports;
    }
    const BugReports::SentReport* Find(const QString& id) const;
    BugReports::Player Player() const {
        return watch.GetPlayer();
    }
    BugReports::OutcomeWatch::State State() const {
        return watch.GetState();
    }
    bool HasUnseen() const;
    /// Reads the reports from the disk again, such as after one was sent.
    void Reload();

    void SetNightly(bool nightly);
    void AskNow();
    void MarkSeen();
    void StillHappens(const QString& id);
    /// Asks the player first. `over` is the window for the questions.
    void Delete(QWidget* over, const QString& id);
    /// Removes a report from the list that is no longer on the server.
    void Forget(const QString& id);

    /// The fixes that came with this build and that the player was not told about
    std::vector<BugReports::SentReport> Fixed() const;
    void CloseFixed();

    /// The picture of a game in the library, or nothing
    std::function<QPixmap(quint64 program_id)> find_icon;
    QKeySequence report_shortcut;
    /// Whether this build can look for updates
    bool can_update{};

signals:
    void Changed();

private:
    void Remove(QWidget* over, const QString& id);

    const std::string server;
    const std::filesystem::path directory;
    std::vector<BugReports::SentReport> reports;
    BugReports::OutcomeWatch watch;
};

namespace ReportText {

/// "nightly 24 Dec", or with its time for two nightlies of one day, or "build 780"
QString BuildName(const BugReports::Build& build, bool with_time = false);

struct Status {
    QString title;
    QString detail;
    QString icon;
    QColor color;
};
Status StatusOf(const BugReports::SentReport& report, const BugReports::Player& player,
                bool offline);

QString Game(const BugReports::SentReport& report);
/// "Crashed" or what the player wrote, in quotes
QString What(const BugReports::SentReport& report);
/// "Hogwarts Legacy crashed, 23 Dec"
QString Line(const BugReports::SentReport& report);
/// The heading and text for fixes that came with this build
QString FixedTitle(const std::vector<BugReports::SentReport>& reports);
QString FixedText(const std::vector<BugReports::SentReport>& reports);
/// What to do to help more, after "Still happens"
QString HelpMore(const ReportNews& news);

/// The game's picture, or a coloured tile with its initials
QPixmap Tile(const BugReports::SentReport& report, const ReportNews& news, int size, qreal ratio);

} // namespace ReportText

/// Settings → Diagnostics → Bug reports (Paper: 13, 14, 15 and 20).
class SentReportsList final : public QWidget {
    Q_OBJECT

public:
    explicit SentReportsList(ReportNews& news, QWidget* parent = nullptr);

    /// How many reports have news that the player sees now or has yet to see.
    int NewsCount() const;
    /// Shows only the reports that match, or all with an empty text.
    void SetSearch(const QString& text);
    void SetAutomatic(bool on);
    /// The words that the settings' search finds this list by
    QString SearchText() const;

signals:
    void NewsCountChanged();
    void UpdateRequested();
    void ReportRequested();

protected:
    void showEvent(QShowEvent* event) override;

private:
    class Header;
    void Look();
    void Refresh();
    void Rebuild();
    QWidget* MakeGroup(const std::vector<const BugReports::SentReport*>& rows, int limit);
    QWidget* MakeEmpty();
    void Open(const QString& id);

    ReportNews& news;
    QVBoxLayout* column;
    QLabel* checked{};
    /// What Rebuild showed
    QString shown;
    bool marking{};
    /// The reports whose dot stays until the settings close
    QSet<QString> fresh;
    QString search;
    int filter{};
    bool expanded{};
    bool automatic{true};
};

/// One sent report (Paper: 16 and 20).
class SentReportDialog final : public Spotlight::Dialog {
    Q_OBJECT

public:
    SentReportDialog(ReportNews& news, const QString& id, QWidget* parent);

signals:
    void UpdateRequested();

protected:
    void showEvent(QShowEvent* event) override;

private:
    void Refresh();

    ReportNews& news;
    const QString id;
    QWidget* content{};
    QString shown;
};

/// The rows of a message about several fixes, with a button each. From four reports on, it shows
/// three.
class FixedRows final : public QWidget {
    Q_OBJECT

public:
    FixedRows(ReportNews& news, const std::vector<BugReports::SentReport>& reports, qreal scale,
              bool focusable);
};

/// The fixes that came with an update, for a controller (Paper: 19).
class FixedReportsDialog final : public Spotlight::Dialog {
    Q_OBJECT

public:
    FixedReportsDialog(ReportNews& news, const std::vector<BugReports::SentReport>& reports,
                       QWidget* parent);

signals:
    /// The ID is empty for the list.
    void SeeRequested(const QString& id);

protected:
    void showEvent(QShowEvent* event) override;
};

/// Which of the player's reports an update should fix (Paper: 17).
QWidget* MakeFixesNote(const ReportNews& news, const std::vector<BugReports::SentReport>& reports,
                       qreal scale);
