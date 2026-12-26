// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <QEvent>
#include <QFontDatabase>
#include <QGridLayout>
#include <QHBoxLayout>
#include <QIcon>
#include <QLabel>
#include <QPainter>
#include <QPlainTextEdit>
#include <QScrollArea>
#include <QVBoxLayout>

#include "lichii/automatic_reports_dialog.h"
#include "lichii/bug_report_privacy_dialog.h"
#include "lichii/spotlight/game_overlay_scale.h"
#include "lichii/spotlight/theme.h"
#include "lichii/spotlight/widgets.h"
#include "lichii/tools_dialog_layout.h"

namespace {

using Spotlight::PillButton;
namespace Color = Spotlight::Color;

constexpr int TwoColumnWidth = 860;

QLabel* MakeText(const QString& text, const QFont& font, const QColor& color) {
    auto* const label = new QLabel(text);
    label->setTextFormat(Qt::PlainText);
    label->setWordWrap(true);
    label->setFont(font);
    Spotlight::SetTextColor(label, color);
    return label;
}

class Tag final : public QLabel {
public:
    Tag(const QString& text, qreal scale) : QLabel(text) {
        setFont(Spotlight::Font(qRound(12 * scale), 600));
        Spotlight::SetTextColor(this, Color::OnAccent());
        setContentsMargins(qRound(11 * scale), 0, qRound(11 * scale), 0);
        setFixedHeight(qRound(24 * scale));
        setSizePolicy(QSizePolicy::Fixed, QSizePolicy::Fixed);
    }

protected:
    void paintEvent(QPaintEvent* event) override {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        painter.setPen(Qt::NoPen);
        painter.setBrush(Color::Accent());
        painter.drawRoundedRect(rect(), height() / 2.0, height() / 2.0);
        painter.end();
        QLabel::paintEvent(event);
    }
};

class Facts final : public QWidget {
protected:
    void paintEvent(QPaintEvent*) override {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        painter.setPen(QPen(Color::Stroke(), 1));
        painter.setBrush(Color::Panel());
        painter.drawRoundedRect(QRectF(rect()).adjusted(0.5, 0.5, -0.5, -0.5),
                                Spotlight::Radius::Dialog, Spotlight::Radius::Dialog);
    }
};

QString Text(const nlohmann::json& object, const char* key) {
    return QString::fromStdString(object.value(key, std::string{}));
}

QString Joined(QStringList parts, const QString& separator) {
    parts.removeAll(QString{});
    return parts.join(separator);
}

} // namespace

AutomaticReportsQuestion::AutomaticReportsQuestion(QWidget* window)
    : QDialog(window, Qt::Dialog | Qt::FramelessWindowHint) {
    setWindowTitle(tr("Help fix Lichii automatically?"));
    setWindowModality(Qt::WindowModal);
    setAttribute(Qt::WA_StyledBackground, false);
    const qreal scale =
        Spotlight::IsBigPictureActive() ? Spotlight::GameOverlayScale(window->size()) : 1.0;
    const auto px = [scale](int size) { return qRound(size * scale); };

    auto* const root = new QVBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);
    auto* const scroll = new QScrollArea;
    scroll->setFrameShape(QFrame::NoFrame);
    scroll->setWidgetResizable(true);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    scroll->setFocusPolicy(Qt::NoFocus);
    root->addWidget(scroll);
    auto* const page = new QWidget;
    auto* const middle = new QVBoxLayout(page);
    middle->setContentsMargins(px(48), px(32), px(48), px(32));
    middle->addStretch();
    const bool two_columns = window->width() >= px(TwoColumnWidth);
    auto* const columns =
        new QBoxLayout(two_columns ? QBoxLayout::LeftToRight : QBoxLayout::TopToBottom);
    columns->setSpacing(px(two_columns ? 56 : 28));
    middle->addLayout(columns);
    middle->addStretch();

    auto* const left = new QVBoxLayout;
    left->setSpacing(0);
    left->addWidget(new Tag(tr("Highly recommended"), scale), 0, Qt::AlignLeft);
    left->addSpacing(px(16));
    left->addWidget(MakeText(tr("Help fix Lichii automatically?"), Spotlight::DisplayFont(px(40)),
                             Color::Text()));
    left->addSpacing(px(16));
    left->addWidget(MakeText(
        tr("Lichii is still improving fast, and every game breaks in its own way. When something "
           "goes wrong, such as a game that crashes or won’t start, Lichii can send us a small "
           "anonymized report. Reports show us what to fix first and help our tools start on a fix "
           "sooner."),
        Spotlight::Font(px(15), 400), Color::TextSoft()));
    left->addSpacing(px(24));
    auto* const answers = new QHBoxLayout;
    answers->setSpacing(px(10));
    const auto answer = [&](const QString& label, PillButton::Kind look, int result) {
        auto* const button = new PillButton(label, {}, look, px(40));
        button->SetButtonHeight(px(40), scale > 1.0 ? px(14) : 0);
        answers->addWidget(button);
        connect(button, &QAbstractButton::clicked, this, [this, result] { done(result); });
    };
    answer(tr("Turn on (recommended)"), PillButton::Kind::Accent, Accepted);
    answer(tr("Not now"), PillButton::Kind::Control, Rejected);
    answers->addStretch();
    left->addLayout(answers);
    left->addSpacing(px(14));
    auto* const note = new QLabel(
        tr("You can change this or see sent reports any time in Settings. %1")
            .arg(QStringLiteral("<a href=\"privacy\" style=\"color:%1\">%2</a>")
                     .arg(Color::Accent().name(), tr("Privacy").toHtmlEscaped())));
    note->setWordWrap(true);
    note->setFont(Spotlight::Font(px(13), 400));
    note->setTextInteractionFlags(Qt::LinksAccessibleByMouse | Qt::LinksAccessibleByKeyboard);
    Spotlight::SetTextColor(note, Color::TextMuted());
    connect(note, &QLabel::linkActivated, this, [this] { BugReportPrivacyDialog::Open(this); });
    left->addWidget(note);
    columns->addLayout(left, 5);

    auto* const facts = new Facts;
    auto* const list = new QVBoxLayout(facts);
    list->setContentsMargins(px(24), px(22), px(24), px(22));
    list->setSpacing(px(12));
    list->addWidget(MakeText(tr("What’s sent"), Spotlight::DisplayFont(px(18)), Color::Text()));
    for (const auto& [icon, text] : std::initializer_list<std::pair<QStringView, QString>>{
             {u"warning-circle", tr("What went wrong and where in Lichii’s code")},
             {u"game-controller", tr("The game and version")},
             {u"sliders-horizontal", tr("The Lichii settings that affect games")},
             {u"graphics-card",
              tr("Your processor, memory size, graphics card, driver and system type")},
             {u"memory", tr("How much PC and graphics memory was used and left, and how much more "
                            "was refused")},
             {u"info", tr("If graphics can’t start: the error’s name and the number of graphics "
                          "cards")}}) {
        auto* const row = new QHBoxLayout;
        row->setSpacing(px(10));
        auto* const picture = new QLabel;
        picture->setPixmap(
            Spotlight::IconPixmap(icon, px(18), Color::TextSoft(), devicePixelRatioF()));
        row->addWidget(picture, 0, Qt::AlignTop);
        row->addWidget(MakeText(text, Spotlight::Font(px(14)), Color::Text()), 1);
        list->addLayout(row);
    }
    auto* const line = new QWidget;
    line->setFixedHeight(1);
    line->setStyleSheet(
        QStringLiteral("background: %1;").arg(Spotlight::CssColor(Color::Divider())));
    list->addSpacing(px(4));
    list->addWidget(line);
    list->addSpacing(px(4));
    list->addWidget(MakeText(tr("Never included"), Spotlight::DisplayFont(px(18)), Color::Text()));
    list->addWidget(MakeText(
        tr("Your name, PC user name, file paths, screenshots, save files or accounts."),
        Spotlight::Font(px(14)), Color::Text()));
    list->addWidget(MakeText(tr("We don’t store your IP address."), Spotlight::Font(px(14)),
                             Color::Text()));
    columns->addWidget(facts, 4, two_columns ? Qt::AlignVCenter : Qt::Alignment{});

    scroll->setWidget(page);
    for (QWidget* const clear : {static_cast<QWidget*>(scroll), scroll->viewport(), page}) {
        clear->setAutoFillBackground(false);
        clear->setStyleSheet(QStringLiteral("background: transparent;"));
    }
    line->setStyleSheet(
        QStringLiteral("background: %1;").arg(Spotlight::CssColor(Color::Divider())));
    // Without this, the first answer gets the focus.
    setFocusPolicy(Qt::TabFocus);
    setFocus();
    window->installEventFilter(this);
    Follow();
}

bool AutomaticReportsQuestion::Ask(QWidget* window) {
    AutomaticReportsQuestion question(window);
    return question.exec() == Accepted;
}

void AutomaticReportsQuestion::Follow() {
    const QWidget* const window = parentWidget();
    setGeometry(QRect{window->mapToGlobal(QPoint{}), window->size()});
}

bool AutomaticReportsQuestion::eventFilter(QObject* watched, QEvent* event) {
    if (event->type() == QEvent::Move || event->type() == QEvent::Resize) {
        Follow();
    }
    return QDialog::eventFilter(watched, event);
}

void AutomaticReportsQuestion::paintEvent(QPaintEvent*) {
    QPainter painter(this);
    painter.fillRect(rect(), Color::Window());
    const int side = 26;
    painter.drawPixmap(24, 18,
                       QIcon(QStringLiteral(":/img/lichii.ico"))
                           .pixmap({side, side}, devicePixelRatioF()));
    painter.setFont(Spotlight::DisplayFont(18));
    painter.setPen(Color::Text());
    painter.drawText(QRect{24 + side + 10, 18, 200, side}, Qt::AlignVCenter | Qt::AlignLeft,
                     QStringLiteral("Lichii"));
}

AutomaticReportsNotice::AutomaticReportsNotice(QWidget* parent) : Spotlight::Dialog(parent) {
    setAttribute(Qt::WA_DeleteOnClose);
    setWindowModality(Qt::WindowModal);
    setWindowTitle(Heading());
    SetIcon(u"info", Color::Accent());
    const Spotlight::ToolsDialogLayout look(this);
    SetCardWidth(look.CardWidth(420, 780, 560));
    if (look.tv) {
        SetBigPictureCardWidth(look.Px(780, 0, 0));
    }
    const qreal scale = look.tv ? 1.4 * look.scale : 1.0;
    const auto px = [scale](int size) { return qRound(size * scale); };
    auto* const column = new QVBoxLayout(this);
    column->setContentsMargins(0, 0, 0, 0);
    column->setSpacing(px(16));
    column->addWidget(MakeText(Body(), Spotlight::Font(px(15), 400), Color::TextSoft()));
    auto* const actions = new QHBoxLayout;
    actions->setSpacing(px(12));
    const auto button = [&](const QString& label) {
        auto* const made = new PillButton(label, {}, PillButton::Kind::Control, 40);
        if (scale > 1.0) {
            made->SetButtonHeight(px(40), px(14));
        }
        actions->addWidget(made);
        connect(made, &QAbstractButton::clicked, this, &QDialog::accept);
        return made;
    };
    auto* const ok = button(tr("OK"));
    connect(button(SettingsLabel()), &QAbstractButton::clicked, this,
            &AutomaticReportsNotice::SettingsRequested);
    actions->addStretch();
    column->addLayout(actions);
    ok->setFocus(Qt::TabFocusReason);
    connect(this, &QDialog::finished, this, &AutomaticReportsNotice::Read);
}

QString AutomaticReportsNotice::Heading() {
    return tr("Automatic reports now say more");
}

QString AutomaticReportsNotice::Body() {
    return tr("When something goes wrong, they now also say how much memory was used and left, and "
              "the size of a request for more that was refused. If graphics can’t start, they also "
              "say the name of the error and the number of graphics cards. They are still "
              "anonymous.");
}

QString AutomaticReportsNotice::SettingsLabel() {
    return tr("Change in Settings");
}

void AutomaticReportsNotice::showEvent(QShowEvent* event) {
    Spotlight::Dialog::showEvent(event);
    setAttribute(Qt::WA_KeyboardFocusChange);
}

AutomaticReportView::AutomaticReportView(const nlohmann::json& report, const QString& title,
                                         const QString& id, QWidget* parent)
    : Spotlight::Dialog(parent) {
    setAttribute(Qt::WA_DeleteOnClose);
    setWindowModality(Qt::WindowModal);
    setWindowTitle(id.isEmpty() ? tr("Automatic report") : tr("Report %1").arg(id));
    const Spotlight::ToolsDialogLayout look(this);
    SetCardWidth(look.CardWidth(520, 1000, 640));
    const int size = look.active ? look.Px(20, 14, 14) : 14;

    auto* const root = new QVBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);
    root->setSpacing(14);
    auto* const rows = new QGridLayout;
    rows->setHorizontalSpacing(20);
    rows->setVerticalSpacing(8);
    rows->setColumnStretch(1, 1);
    const auto add = [&](const QString& name, const QString& value) {
        if (value.isEmpty()) {
            return;
        }
        const int row = rows->rowCount();
        rows->addWidget(MakeText(name, Spotlight::Font(size), Color::TextMuted()), row, 0,
                        Qt::AlignTop);
        rows->addWidget(MakeText(value, Spotlight::Font(size), Color::Text()), row, 1,
                        Qt::AlignTop);
    };
    const auto none = nlohmann::json::object();
    const auto part = [&](const char* key) -> const nlohmann::json& {
        const auto found = report.find(key);
        return found != report.end() && found->is_object() ? *found : none;
    };
    const auto& failure = part("failure");
    const QString kind = Text(report, "kind");
    const QString code = Text(failure, "code");
    const QString thread = Text(failure, "thread");
    QString problem = kind == QStringLiteral("device_lost")
                          ? tr("The graphics driver stopped working")
                      : kind == QStringLiteral("out_of_memory")
                          ? tr("The graphics driver ran out of memory")
                      : kind == QStringLiteral("launch_failed") ? tr("The game didn’t start (%1)").arg(code)
                                                                : tr("Crash %1").arg(code);
    if (!thread.isEmpty()) {
        problem = tr("%1 on thread %2", "%1 is a problem such as a crash").arg(problem, thread);
    }
    add(tr("Problem"), problem);
    const auto frames = failure.value("frames", nlohmann::json::array());
    QString where = Text(failure, "where");
    if (!frames.empty()) {
        const auto& top = frames.front();
        where = Joined({where, QStringLiteral("%1+%2").arg(Text(top, "module"), Text(top, "offset"))},
                       QStringLiteral(", "));
        if (frames.size() > 1) {
            where = tr("%1 and %n more", "%1 is a place in Lichii's code",
                       static_cast<int>(frames.size() - 1))
                        .arg(where);
        }
    }
    add(tr("Where"), where);
    const auto& game = part("game");
    if (!game.empty()) {
        add(tr("Game"),
            Joined({title.isEmpty() ? Text(game, "program_id") : title, Text(game, "version")},
                   QStringLiteral(" ")));
    }
    add(QStringLiteral("Lichii"),
        tr("%1, changed settings: %2", "%1 is a build, %2 a number")
            .arg(Text(part("build"), "tag"))
            .arg(part("settings").size()));
    const auto& hardware = part("hardware");
    const QString driver = Text(hardware, "gpu_driver");
    add(tr("Graphics"), Joined({Text(hardware, "gpu"),
                                driver.isEmpty() ? QString{} : tr("driver %1").arg(driver)},
                               QStringLiteral(", ")));
    add(tr("System"), Joined({Text(part("platform"), "os_version"), Text(hardware, "cpu"),
                              tr("%1 GB of memory").arg(hardware.value("memory_gib", 0))},
                             QStringLiteral(", ")));
    root->addLayout(rows);

    auto* const all = new QPlainTextEdit(QString::fromStdString(report.dump(2)));
    all->setReadOnly(true);
    all->setLineWrapMode(QPlainTextEdit::NoWrap);
    QFont mono = QFontDatabase::systemFont(QFontDatabase::FixedFont);
    mono.setPixelSize(size - 2);
    all->setFont(mono);
    all->setFixedHeight(look.active ? look.Px(420, 260, 220) : 240);
    all->hide();
    root->addWidget(all);
    status = MakeText({}, Spotlight::Font(size - 1, 400), Color::TextSoft());
    status->hide();
    root->addWidget(status);

    auto* const actions = new QHBoxLayout;
    actions->setSpacing(10);
    remove = new PillButton(id.isEmpty() ? tr("Don’t send") : tr("Delete report"),
                            QStringLiteral("trash"));
    auto* const details = new PillButton(tr("Show everything"), QStringLiteral("list"));
    auto* const close = new PillButton(tr("Close"));
    actions->addWidget(remove);
    actions->addWidget(details);
    actions->addStretch();
    actions->addWidget(close);
    root->addLayout(actions);
    connect(remove, &QAbstractButton::clicked, this, [this] {
        remove->setEnabled(false);
        emit DeleteRequested();
    });
    connect(details, &QAbstractButton::clicked, this, [this, all, details] {
        all->setVisible(all->isHidden());
        details->setText(all->isHidden() ? tr("Show everything") : tr("Show less"));
        adjustSize();
    });
    connect(close, &QAbstractButton::clicked, this, &QDialog::accept);
}

void AutomaticReportView::SetDeleted(bool deleted) {
    status->setText(deleted ? tr("Deleted from this PC and from the report server.")
                            : tr("The report could not be deleted from the server. Try again "
                                 "later."));
    status->show();
    remove->setVisible(!deleted);
    remove->setEnabled(!deleted);
    adjustSize();
    if (deleted) {
        emit Deleted();
    }
}
