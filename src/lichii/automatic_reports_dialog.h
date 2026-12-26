// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <QDialog>
#include <QString>

#include <nlohmann/json.hpp>

#include "lichii/spotlight/dialog.h"

class QAbstractButton;
class QLabel;

/// The question whether Lichii may send automatic reports (Paper: 07 · Lichii · First start). It
/// covers the window, and no answer has the focus, so a stray key can't give one.
class AutomaticReportsQuestion final : public QDialog {
    Q_OBJECT

public:
    /// Closing it is a no.
    static bool Ask(QWidget* window);

protected:
    void paintEvent(QPaintEvent* event) override;
    bool eventFilter(QObject* watched, QEvent* event) override;

private:
    explicit AutomaticReportsQuestion(QWidget* window);
    void Follow();
};

/// Tells a player who said yes earlier that reports now have memory and graphics numbers. For Big
/// Picture, where a controller can't reach BugReportCard, which shows the same elsewhere.
class AutomaticReportsNotice final : public Spotlight::Dialog {
    Q_OBJECT

public:
    explicit AutomaticReportsNotice(QWidget* parent);

    static QString Heading();
    static QString Body();
    static QString SettingsLabel();

signals:
    /// The player closed it, with any button.
    void Read();
    void SettingsRequested();

protected:
    void showEvent(QShowEvent* event) override;
};

/// Everything an automatic report holds (Paper: 10 · Lichii · After a crash, View report).
class AutomaticReportView final : public Spotlight::Dialog {
    Q_OBJECT

public:
    /// The title is the game's name on this PC, and the ID is empty until the report is sent.
    AutomaticReportView(const nlohmann::json& report, const QString& title, const QString& id,
                        QWidget* parent);

    /// Shows whether the server deleted the report.
    void SetDeleted(bool deleted);

signals:
    void DeleteRequested();
    void Deleted();

private:
    QAbstractButton* remove{};
    QLabel* status{};
};
