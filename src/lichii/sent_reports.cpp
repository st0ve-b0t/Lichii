// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <chrono>
#include <utility>

#include <QBoxLayout>
#include <QClipboard>
#include <QDateTime>
#include <QFontDatabase>
#include <QFutureWatcher>
#include <QGuiApplication>
#include <QLabel>
#include <QLocale>
#include <QPainter>
#include <QPointer>
#include <QRegularExpression>
#include <QResizeEvent>
#include <QTimeZone>
#include <QTimer>
#include <QtConcurrentRun>

#include "lichii/automatic_reports_dialog.h"
#include "lichii/sent_reports.h"
#include "lichii/spotlight/big_picture.h"
#include "lichii/spotlight/confirm.h"
#include "lichii/spotlight/theme.h"
#include "lichii/spotlight/widgets.h"
#include "lichii/tools_dialog_layout.h"

using BugReports::Build;
using BugReports::SentReport;
using Kind = BugReports::News::Kind;
using Spotlight::PillButton;
namespace Color = Spotlight::Color;

namespace {

constexpr int GroupRadius = 15;
/// The filter comes with this many reports, and the list starts with as many.
constexpr size_t LongList = 10;
constexpr size_t FixedLimit = 3;
/// Below this, a row has its status under the game, and the filter goes under the heading.
constexpr int NarrowRow = 620;
constexpr int NarrowHeader = 760;

QLabel* MakeText(const QString& text, const QFont& font, const QColor& color, bool wrap = false) {
    auto* const label = new QLabel(text);
    label->setTextFormat(Qt::PlainText);
    label->setFont(font);
    label->setWordWrap(wrap);
    Spotlight::SetTextColor(label, color);
    return label;
}

QWidget* Plain(QWidget* widget) {
    widget->setProperty("spotlightTransparent", true);
    widget->setAutoFillBackground(false);
    return widget;
}

QLabel* MakeIcon(const QString& name, int size, const QColor& color) {
    auto* const icon = new QLabel;
    icon->setPixmap(Spotlight::IconPixmap(name, size, color, icon->devicePixelRatioF()));
    return icon;
}

QColor Faded(const QColor& color, int alpha) {
    return Color::WithAlpha(color, alpha);
}

/// A rounded surface behind other widgets.
class Panel final : public QWidget {
public:
    Panel(const QColor& fill_, const QColor& border_, int radius_)
        : fill{fill_}, border{border_}, radius{radius_} {
        Plain(this);
    }

protected:
    void paintEvent(QPaintEvent*) override {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        painter.setPen(border.alpha() ? QPen(border, 1) : QPen(Qt::NoPen));
        painter.setBrush(fill);
        // A border is drawn around the middle of its line.
        const qreal inset = border.alpha() ? 0.5 : 0;
        painter.drawRoundedRect(QRectF(rect()).adjusted(inset, inset, -inset, -inset), radius,
                                radius);
    }

private:
    QColor fill;
    QColor border;
    int radius;
};

/// The status of a report in a tinted box.
QWidget* MakeStatusBox(const ReportText::Status& status, qreal scale, QWidget* action) {
    const auto px = [scale](int size) { return qRound(size * scale); };
    const bool tinted = status.color != Color::TextSoft();
    auto* const box = new Panel(tinted ? Faded(status.color, 0x14) : Color::FillFaint(),
                                tinted ? Faded(status.color, 0x33) : Color::StrokeSubtle(),
                                Spotlight::Radius::Panel);
    auto* const row = new QHBoxLayout(box);
    row->setContentsMargins(px(16), px(14), px(16), px(14));
    row->setSpacing(px(12));
    row->addWidget(MakeIcon(status.icon, px(22), status.color));
    auto* const words = new QVBoxLayout;
    words->setSpacing(2);
    words->addWidget(MakeText(status.title, Spotlight::Font(px(15), 600), Color::Text(), true));
    if (!status.detail.isEmpty()) {
        words->addWidget(
            MakeText(status.detail, Spotlight::Font(px(13), 400), Color::TextSoft(), true));
    }
    row->addLayout(words, 1);
    if (action) {
        row->addWidget(action);
    }
    return box;
}

QString Quote(const QString& text) {
    return QStringLiteral("“%1”").arg(text);
}

QDateTime Local(std::chrono::system_clock::time_point time) {
    return QDateTime::fromSecsSinceEpoch(std::chrono::system_clock::to_time_t(time));
}

QDate DayOf(const Build& build) {
    return QDateTime::fromSecsSinceEpoch(build.date, QTimeZone::UTC).date();
}

QString Day(const QDate& date) {
    return QLocale().toString(date, QStringLiteral("d MMM"));
}

QString Clock(const QDateTime& time) {
    return QLocale().toString(time.time(), QLocale::ShortFormat);
}

/// "22 Dec", or with the time for today or when it is needed to tell two reports apart.
QString When(const SentReport& report, const std::vector<SentReport>& all) {
    const QDateTime sent = Local(report.sent);
    if (sent.date() == QDate::currentDate()) {
        return ReportNews::tr("Today, %1").arg(Clock(sent));
    }
    const bool alone = std::ranges::none_of(all, [&](const SentReport& other) {
        return other.id != report.id && other.game == report.game &&
               Local(other.sent).date() == sent.date();
    });
    return alone ? Day(sent.date())
                 : ReportNews::tr("%1, %2", "a day, a time").arg(Day(sent.date()), Clock(sent));
}

/// Two nightlies of one day need their times.
bool SameDay(const Build& a, const Build& b) {
    return a.IsNightly() && b.IsNightly() && a.tag != b.tag && a.date != 0 && b.date != 0 &&
           DayOf(a) == DayOf(b);
}

/// In Big Picture on a television, everything is larger.
qreal PictureScale(const QWidget* window) {
    if (!Spotlight::IsBigPictureActive()) {
        return 1.0;
    }
    const QSize size = window->size();
    return Spotlight::FormFactorForSize(size) == Spotlight::BigPictureFormFactor::TV
               ? 1.4 * Spotlight::BigPictureTvScale(size)
               : 1.0;
}

qreal DialogScale(const QWidget* dialog) {
    const Spotlight::ToolsDialogLayout look(dialog);
    return look.tv ? 1.4 * look.scale : 1.0;
}

PillButton* MakeButton(const QString& text, const QString& icon, PillButton::Kind kind, int height,
                       qreal scale) {
    auto* const button = new PillButton(text, icon, kind, height);
    if (scale > 1.0) {
        button->SetButtonHeight(qRound(height * scale), qRound(14 * scale));
    }
    return button;
}

enum class Group { All, Open, ShouldBeFixed, Answered, Closed };

Group GroupOf(Kind kind) {
    switch (kind) {
    case Kind::FixComing:
    case Kind::FixOut:
    case Kind::FixInstalled:
        return Group::ShouldBeFixed;
    case Kind::Answered:
        return Group::Answered;
    case Kind::Closed:
    case Kind::Expired:
    case Kind::Deleted:
        return Group::Closed;
    default:
        return Group::Open;
    }
}

bool IsGone(Kind kind) {
    return kind == Kind::Expired || kind == Kind::Deleted;
}

/// A report in the list. The whole row opens it.
class ReportRow final : public QAbstractButton {
public:
    ReportRow(const SentReport& report, const ReportNews& news, bool fresh_, bool first_)
        : game{ReportText::Game(report)}, what{ReportText::What(report)},
          when{When(report, news.Reports())},
          status{ReportText::StatusOf(report, news.Player(), news.State().offline)}, fresh{fresh_},
          first{first_} {
        Plain(this);
        setObjectName(QStringLiteral("sentReport"));
        setFocusPolicy(Qt::StrongFocus);
        setCursor(Qt::PointingHandCursor);
        setAttribute(Qt::WA_Hover);
        setText(game);
        setAccessibleName(QStringLiteral("%1, %2, %3. %4. %5")
                              .arg(game, what, when, status.title, status.detail));
        tile = [&news, report](int size, qreal ratio) {
            return ReportText::Tile(report, news, size, ratio);
        };
        // A controller reaches the same button in the report itself.
        if (!Spotlight::IsBigPictureActive()) {
            const Kind kind = report.Tell(news.Player()).kind;
            if (kind == Kind::FixOut && news.can_update) {
                action = new PillButton(ReportNews::tr("Update now"), {}, PillButton::Kind::Accent,
                                        32, this);
            } else if (kind == Kind::FixInstalled && report.CanStillHappen(news.Player())) {
                action = new PillButton(ReportNews::tr("Still happens"), {},
                                        PillButton::Kind::Control, 32, this);
            }
        }
        QSizePolicy policy(QSizePolicy::Ignored, QSizePolicy::Fixed);
        policy.setHeightForWidth(true);
        setSizePolicy(policy);
    }

    PillButton* Action() const {
        return action;
    }
    bool hasHeightForWidth() const override {
        return true;
    }
    int heightForWidth(int width) const override {
        return Px(IsNarrow(width) ? 112 : 66);
    }
    QSize sizeHint() const override {
        return {Px(400), heightForWidth(width())};
    }
    QSize minimumSizeHint() const override {
        return {Px(260), heightForWidth(width())};
    }

protected:
    void resizeEvent(QResizeEvent*) override {
        if (action) {
            action->resize(action->sizeHint());
            action->move(width() - Px(14 + 15 + 14) - action->width(),
                         StatusTop() + (Px(66) - action->sizeHint().height()) / 2);
        }
    }

    void paintEvent(QPaintEvent*) override {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        const bool focused = Spotlight::HasKeyboardFocus(this);
        if (!first && !focused) {
            painter.fillRect(QRect(0, 0, width(), 1), Color::Divider());
        }
        if (focused || underMouse()) {
            painter.setPen(focused ? QPen(Color::Accent(), Spotlight::IsBigPictureActive() ? 3 : 2)
                                   : QPen(Qt::NoPen));
            painter.setBrush(focused ? Color::AccentSoft() : Color::FillFaint());
            painter.drawRoundedRect(QRectF(rect()).adjusted(1, 1, -1, -1), GroupRadius,
                                    GroupRadius);
        }
        const bool narrow = IsNarrow(width());
        const int side = Px(40);
        const int left = Px(18);
        const int top = Px(66);
        if (picture.deviceIndependentSize().width() != side) {
            picture = tile(side, devicePixelRatioF());
        }
        painter.drawPixmap(QRect(left, (top - side) / 2, side, side), picture);
        const int caret = Px(15);
        const int right = width() - Px(14);
        painter.drawPixmap(right - caret, (height() - caret) / 2,
                           Spotlight::IconPixmap(u"caret-right", caret, Color::TextSecondary(),
                                                 devicePixelRatioF()));
        const int text = left + side + Px(14);
        const int status_left = narrow ? text : text + (width() - text) * 38 / 100;
        const int name_right = (narrow ? right - caret : status_left) - Px(14);
        TwoLines(painter, QRect(text, 0, name_right - text, top), game,
                 Spotlight::Font(Px(15), 500), Color::Text(), what, QStringLiteral(" · ") + when);

        int end = action ? action->x() - Px(14) : right - caret - Px(14);
        const int dot = Px(8);
        if (fresh) {
            painter.setPen(Qt::NoPen);
            painter.setBrush(Color::Accent());
            painter.drawEllipse(QRect(end - dot, StatusTop() + (top - dot) / 2, dot, dot));
            end -= dot + Px(14);
        }
        const int icon = Px(17);
        const QRect area(status_left + icon + Px(10), StatusTop(),
                         end - status_left - icon - Px(10), top);
        painter.drawPixmap(
            status_left, area.top() + Px(14) + (Px(21) - icon) / 2,
            Spotlight::IconPixmap(status.icon, icon, status.color, devicePixelRatioF()));
        TwoLines(painter, area, status.title, Spotlight::Font(Px(14), 600),
                 status.color == Color::TextSoft() ? Color::Text() : status.color, status.detail,
                 {});
    }

private:
    int Px(int size) const {
        return qRound(size * PictureScale(window()));
    }
    bool IsNarrow(int width) const {
        return width < Px(NarrowRow);
    }
    int StatusTop() const {
        return IsNarrow(width()) ? Px(46) : 0;
    }

    /// The end of the second line stays when there is little room.
    void TwoLines(QPainter& painter, const QRect& area, const QString& above, const QFont& font,
                  const QColor& color, const QString& below, const QString& end) const {
        painter.setFont(font);
        painter.setPen(color);
        const QRect line(area.left(), area.top() + Px(below.isEmpty() ? 22 : 13), area.width(),
                         Px(21));
        painter.drawText(line, Qt::AlignLeft | Qt::AlignVCenter,
                         painter.fontMetrics().elidedText(above, Qt::ElideRight, area.width()));
        painter.setFont(Spotlight::Font(Px(13), 400));
        painter.setPen(Color::TextSoft());
        const int room = area.width() - painter.fontMetrics().horizontalAdvance(end);
        painter.drawText(line.translated(0, Px(22)), Qt::AlignLeft | Qt::AlignVCenter,
                         painter.fontMetrics().elidedText(below, Qt::ElideRight, room) + end);
    }

    const QString game;
    const QString what;
    const QString when;
    const ReportText::Status status;
    const bool fresh;
    const bool first;
    std::function<QPixmap(int, qreal)> tile;
    QPixmap picture;
    PillButton* action{};
};

/// "Report ID LR-7K2M-4QHX", with a button to copy it.
QWidget* MakeIdRow(const QString& id, qreal scale) {
    const auto px = [scale](int size) { return qRound(size * scale); };
    auto* const row = new Panel(Color::Fill(), Qt::transparent, px(22));
    row->setFixedHeight(px(44));
    auto* const layout = new QHBoxLayout(row);
    layout->setContentsMargins(px(16), 0, px(6), 0);
    layout->setSpacing(px(10));
    layout->addWidget(
        MakeText(SentReportDialog::tr("Report ID"), Spotlight::Font(px(14)), Color::TextSoft()));
    QFont mono = QFontDatabase::systemFont(QFontDatabase::FixedFont);
    mono.setPixelSize(px(14));
    mono.setWeight(QFont::DemiBold);
    auto* const value = MakeText(id, mono, Color::Text());
    value->setTextInteractionFlags(Qt::TextSelectableByMouse);
    layout->addWidget(value);
    layout->addStretch();
    auto* const copy = MakeButton(SentReportDialog::tr("Copy"), QStringLiteral("copy"),
                                  PillButton::Kind::Control, 32, scale);
    QObject::connect(copy, &QAbstractButton::clicked, copy, [copy, id] {
        QGuiApplication::clipboard()->setText(id);
        copy->setText(SentReportDialog::tr("Copied"));
    });
    layout->addWidget(copy);
    return row;
}

} // namespace

ReportNews::ReportNews(const std::string& server_, const std::filesystem::path& directory_,
                       const BugReports::Player& player, QObject* parent)
    : QObject(parent), server{server_}, directory{directory_},
      reports{BugReports::SentReports(directory_)},
      watch{{.server = server_, .directory = directory_, .player = player}, [this] {
                QMetaObject::invokeMethod(this, &ReportNews::Reload, Qt::QueuedConnection);
            }} {}

ReportNews::~ReportNews() = default;

const SentReport* ReportNews::Find(const QString& id) const {
    const auto found = std::ranges::find(reports, id.toStdString(), &SentReport::id);
    return found == reports.end() ? nullptr : &*found;
}

bool ReportNews::HasUnseen() const {
    return std::ranges::any_of(reports, &SentReport::unseen);
}

void ReportNews::Reload() {
    reports = BugReports::SentReports(directory);
    emit Changed();
}

void ReportNews::SetNightly(bool nightly) {
    if (watch.GetPlayer().nightly != nightly) {
        watch.SetNightly(nightly);
        emit Changed();
    }
}

void ReportNews::AskNow() {
    watch.AskNow();
    emit Changed();
}

void ReportNews::MarkSeen() {
    if (HasUnseen()) {
        BugReports::MarkSeen(directory);
        Reload();
    }
}

void ReportNews::StillHappens(const QString& id) {
    watch.StillHappens(id.toStdString());
    Reload();
}

void ReportNews::Delete(QWidget* over, const QString& id) {
    const QPointer<QWidget> window{over};
    Spotlight::ConfirmDialog question(
        over, tr("Delete this report?"),
        tr("It goes away on this PC and on our server. You won’t see what happens to the problem "
           "anymore."),
        tr("Delete report"), QStringLiteral("trash"));
    if (question.exec() == QDialog::Accepted) {
        Remove(window, id);
    }
}

void ReportNews::Remove(QWidget* over, const QString& id) {
    auto* const watcher = new QFutureWatcher<bool>(this);
    connect(watcher, &QFutureWatcher<bool>::finished, this,
            [this, watcher, id, window = QPointer<QWidget>{over}] {
                watcher->deleteLater();
                if (watcher->result()) {
                    Reload();
                    return;
                }
                if (!window || !window->isVisible()) {
                    return;
                }
                Spotlight::ConfirmDialog question(
                    window, tr("Not deleted yet"),
                    tr("We can’t reach the report server, so the report is still there. Try again "
                       "when you’re online."),
                    tr("Try again"), QStringLiteral("arrow-clockwise"));
                if (question.exec() == QDialog::Accepted) {
                    Remove(window, id);
                }
            });
    watcher->setFuture(
        QtConcurrent::run(BugReports::DeleteSentReport, server, directory, id.toStdString()));
}

void ReportNews::Forget(const QString& id) {
    BugReports::ForgetSentReport(directory, id.toStdString());
    Reload();
}

std::vector<SentReport> ReportNews::Fixed() const {
    return BugReports::FixedReports(directory, Player());
}

void ReportNews::CloseFixed() {
    BugReports::CloseFixed(directory, Player());
    Reload();
}

namespace ReportText {

QString BuildName(const Build& build, bool with_time) {
    if (const u64 number = build.Number()) {
        return ReportNews::tr("build %1").arg(number);
    }
    if (build.date == 0) {
        return ReportNews::tr("nightly %1")
            .arg(QString::fromStdString(build.tag).section(QLatin1Char('-'), 1));
    }
    // The day and time in the nightly's own name, which are in UTC.
    const QString day = Day(DayOf(build));
    return with_time
               ? ReportNews::tr("nightly %1, %2 UTC")
                     .arg(day, Clock(QDateTime::fromSecsSinceEpoch(build.date, QTimeZone::UTC)))
               : ReportNews::tr("nightly %1").arg(day);
}

Status StatusOf(const SentReport& report, const BugReports::Player& player, bool offline) {
    const auto tr = [](const char* text) { return ReportNews::tr(text); };
    const BugReports::News news = report.Tell(player);
    const bool same_day = SameDay(news.build, player.running);
    const QString build = news.build.tag.empty() ? QString{} : BuildName(news.build, same_day);
    switch (news.kind) {
    case Kind::Sent:
        return {tr("Sent"), tr("No news yet"), QStringLiteral("paper-plane-tilt"),
                Color::TextSoft()};
    case Kind::Received:
        return {tr("Received"), tr("Nobody has looked at it yet"),
                QStringLiteral("paper-plane-tilt"), Color::TextSoft()};
    case Kind::InProgress:
        return {tr("In progress"), tr("Someone is working on it"), QStringLiteral("wrench"),
                Color::Purple()};
    case Kind::FixComing:
        return {player.nightly ? tr("Should be fixed in the next nightly")
                               : tr("Should be fixed in the next release"),
                tr("Not out yet"), QStringLiteral("clock"), Color::Success()};
    case Kind::FixOut:
        return {tr("Should be fixed in %1").arg(build),
                player.running.tag.empty()
                    ? tr("You have a test build")
                    : tr("You have %1").arg(BuildName(player.running, same_day)),
                QStringLiteral("arrow-circle-up"), Color::Success()};
    case Kind::FixInstalled:
        return {tr("Should be fixed in your version"),
                tr("The fix came with %1").arg(BuildName(news.build)), QStringLiteral("seal-check"),
                Color::Success()};
    case Kind::StillHappens:
        return {tr("You said it still happens"),
                report.still_happens_told ? tr("In %1. We can see that now").arg(build)
                : offline                 ? tr("Lichii tells us when you’re back online")
                                          : tr("Lichii is telling us now"),
                QStringLiteral("warning-circle"), Color::Warning()};
    case Kind::NotFixed:
        return {tr("Not fixed yet"),
                build.isEmpty() ? tr("It came back in a newer version")
                                : tr("It came back in %1").arg(build),
                QStringLiteral("warning-circle"), Color::Warning()};
    case Kind::Answered:
        return {tr("Answered"), QString::fromStdString(news.answer).simplified(),
                QStringLiteral("chat-circle"), Color::Info()};
    case Kind::Closed:
        return {tr("Closed"), tr("We looked at it and don’t plan a change"),
                QStringLiteral("minus"), Color::TextSoft()};
    case Kind::Expired:
        return {tr("No longer on our server"), tr("We delete every report after 90 days"),
                QStringLiteral("prohibit"), Color::TextSoft()};
    case Kind::Deleted:
        return {tr("No longer on our server"), tr("It was deleted there"),
                QStringLiteral("prohibit"), Color::TextSoft()};
    }
    return {};
}

namespace {

std::string AutomaticKind(const SentReport& report) {
    return report.automatic.is_object() ? report.automatic.value("kind", "") : std::string{};
}

QString Written(const SentReport& report) {
    return QString::fromStdString(report.description).simplified();
}

} // namespace

QString Game(const SentReport& report) {
    return report.game.empty() ? QStringLiteral("Lichii") : QString::fromStdString(report.game);
}

QString What(const SentReport& report) {
    if (report.automatic.is_null()) {
        const QString text = Written(report);
        return text.isEmpty() ? ReportNews::tr("You reported a bug") : Quote(text);
    }
    const std::string kind = AutomaticKind(report);
    return kind == "launch_failed"   ? ReportNews::tr("Didn’t start")
           : kind == "device_lost"   ? ReportNews::tr("Graphics driver stopped")
           : kind == "out_of_memory" ? ReportNews::tr("Out of graphics memory")
                                     : ReportNews::tr("Crashed");
}

QString Line(const SentReport& report) {
    const QString day = Day(Local(report.sent).date());
    if (report.automatic.is_null()) {
        return ReportNews::tr("%1, %2, %3", "a game, what the player wrote, a day")
            .arg(Game(report), What(report), day);
    }
    return AutomaticKind(report) == "launch_failed"
               ? ReportNews::tr("%1 didn’t start, %2", "a game, a day").arg(Game(report), day)
               : ReportNews::tr("%1 crashed, %2", "a game, a day").arg(Game(report), day);
}

QString FixedTitle(const std::vector<SentReport>& reports) {
    return reports.size() == 1 ? ReportNews::tr("Should be fixed now")
                               : ReportNews::tr("%1 problems should be fixed now")
                                     .arg(static_cast<qulonglong>(reports.size()));
}

QString FixedText(const std::vector<SentReport>& reports) {
    if (reports.size() != 1) {
        return ReportNews::tr("You reported these. This version should fix them.");
    }
    const SentReport& report = reports.front();
    if (report.automatic.is_null()) {
        const QString text = Written(report);
        return text.isEmpty() || text.size() > 80
                   ? ReportNews::tr("The problem you reported in %1 should be fixed in this "
                                    "version.")
                         .arg(Game(report))
                   : ReportNews::tr("You reported %1 in %2. That should be fixed in this version.",
                                    "what the player wrote, a game")
                         .arg(Quote(text), Game(report));
    }
    return AutomaticKind(report) == "launch_failed"
               ? ReportNews::tr("%1 didn’t start for you. That should be fixed in this version.")
                     .arg(Game(report))
               : ReportNews::tr("The crash you reported in %1 should be fixed in this version.")
                     .arg(Game(report));
}

QString HelpMore(const ReportNews& news) {
    return news.report_shortcut.isEmpty()
               ? ReportNews::tr("To help more, use Report a Bug under Tools & help when you see "
                                "it.")
               : ReportNews::tr("To help more, press %1 when you see it.")
                     .arg(news.report_shortcut.toString(QKeySequence::NativeText));
}

QPixmap Tile(const SentReport& report, const ReportNews& news, int size, qreal ratio) {
    QPixmap tile(QSize(size, size) * ratio);
    tile.setDevicePixelRatio(ratio);
    tile.fill(Qt::transparent);
    QPainter painter(&tile);
    painter.setRenderHint(QPainter::Antialiasing);
    painter.setRenderHint(QPainter::SmoothPixmapTransform);
    const QRectF area(0, 0, size, size);
    const qreal radius = size * 0.24;
    bool valid = false;
    const quint64 program_id = QString::fromStdString(report.program_id).toULongLong(&valid, 16);
    if (valid && program_id != 0 && news.find_icon) {
        if (const QPixmap icon = news.find_icon(program_id); !icon.isNull()) {
            Spotlight::PaintWholeIcon(painter, area, icon, radius);
            return tile;
        }
    }
    painter.setPen(Qt::NoPen);
    const QString game = QString::fromStdString(report.game);
    QString initials;
    static const QRegularExpression word{QStringLiteral("[\\p{L}\\p{N}]+")};
    for (auto words = word.globalMatch(game); words.hasNext();) {
        const QString next = words.next().captured();
        initials += next.front().isDigit() ? next : QString{next.front().toUpper()};
    }
    if (initials.isEmpty()) {
        painter.setBrush(Color::Control());
        painter.drawRoundedRect(area, radius, radius);
        const int icon = size / 2;
        painter.drawPixmap(QPointF{(size - icon) / 2.0, (size - icon) / 2.0},
                           Spotlight::IconPixmap(u"bug", icon, Color::TextSoft(), ratio));
        return tile;
    }
    const std::array fills{Color::Accent(), Color::Warning(), Color::Success(), Color::Purple(),
                           Color::Text()};
    uint sum = 0;
    for (const QChar letter : game) {
        sum = sum * 31 + letter.unicode();
    }
    painter.setBrush(fills[sum % fills.size()]);
    painter.drawRoundedRect(area, radius, radius);
    painter.setPen(Color::InverseInk());
    painter.setFont(Spotlight::Font(std::max(8, size * 30 / 100), 700));
    painter.drawText(area, Qt::AlignCenter, initials.left(3));
    return tile;
}

} // namespace ReportText

namespace {

QLabel* MakeTile(const SentReport& report, const ReportNews& news, int size) {
    auto* const tile = new QLabel;
    tile->setPixmap(ReportText::Tile(report, news, size, tile->devicePixelRatioF()));
    tile->setFixedSize(size, size);
    return tile;
}

} // namespace

/// A heading with a muted note and a control, which goes below them when there is little room.
class SentReportsList::Header final : public QWidget {
public:
    Header(const QString& title, QLabel* note, QWidget* control, qreal scale) {
        Plain(this);
        row = new QBoxLayout(QBoxLayout::LeftToRight, this);
        row->setContentsMargins(0, qRound(10 * scale), 0, 0);
        row->setSpacing(qRound(10 * scale));
        auto* const words = new QHBoxLayout;
        words->setSpacing(qRound(12 * scale));
        words->addWidget(MakeText(title, Spotlight::Font(qRound(15 * scale), 600), Color::Text()));
        if (note) {
            words->addWidget(note);
        }
        words->addStretch();
        row->addLayout(words, 1);
        if (control) {
            row->addWidget(control, 0, Qt::AlignLeft);
        }
    }

protected:
    void resizeEvent(QResizeEvent* event) override {
        row->setDirection(event->size().width() < NarrowHeader ? QBoxLayout::TopToBottom
                                                               : QBoxLayout::LeftToRight);
    }

private:
    QBoxLayout* row;
};

SentReportsList::SentReportsList(ReportNews& news_, QWidget* parent)
    : QWidget(parent), news{news_} {
    Plain(this);
    column = new QVBoxLayout(this);
    column->setContentsMargins(0, 0, 0, 0);
    column->setSpacing(0);
    connect(&news, &ReportNews::Changed, this, &SentReportsList::Look);
    auto* const clock = new QTimer(this);
    connect(clock, &QTimer::timeout, this, &SentReportsList::Refresh);
    clock->start(30'000);
    Rebuild();
}

int SentReportsList::NewsCount() const {
    return static_cast<int>(std::ranges::count_if(news.Reports(), [this](const SentReport& report) {
        return report.unseen || fresh.contains(QString::fromStdString(report.id));
    }));
}

void SentReportsList::SetSearch(const QString& text) {
    search = text.trimmed();
    Refresh();
}

void SentReportsList::SetAutomatic(bool on) {
    automatic = on;
    Refresh();
}

QString SentReportsList::SearchText() const {
    QStringList words{tr("Bug reports")};
    for (const SentReport& report : news.Reports()) {
        words << QString::fromStdString(report.id) << ReportText::Game(report)
              << ReportText::What(report);
    }
    return words.join(QLatin1Char(' '));
}

void SentReportsList::showEvent(QShowEvent* event) {
    QWidget::showEvent(event);
    // The settings show every tab for a moment while they sort out which one is open.
    QTimer::singleShot(0, this, [this] {
        if (isVisible() && search.isEmpty()) {
            news.AskNow();
        } else {
            Refresh();
        }
    });
}

void SentReportsList::Look() {
    if (marking) {
        return;
    }
    if (isVisible() && search.isEmpty() && news.HasUnseen()) {
        for (const SentReport& report : news.Reports()) {
            if (report.unseen) {
                fresh.insert(QString::fromStdString(report.id));
            }
        }
        marking = true;
        news.MarkSeen();
        marking = false;
    }
    Refresh();
    emit NewsCountChanged();
}

void SentReportsList::Refresh() {
    QString now = search + QLatin1Char('|') + QString::number(automatic);
    const auto state = news.State();
    const auto player = news.Player();
    now += QStringLiteral("|%1|%2|%3|%4")
               .arg(state.offline)
               .arg(filter)
               .arg(expanded)
               .arg(PictureScale(window()));
    for (const SentReport& report : news.Reports()) {
        const QString id = QString::fromStdString(report.id);
        const auto status = ReportText::StatusOf(report, player, state.offline);
        now += QStringLiteral("|%1 %2 %3 %4")
                   .arg(id, status.title, status.detail)
                   .arg(fresh.contains(id));
    }
    // Rebuilding would take a row away from under the pointer.
    if (now != shown) {
        shown = now;
        Rebuild();
    }
    if (!checked) {
        return;
    }
    QDateTime oldest;
    for (const SentReport& report : news.Reports()) {
        if (!report.gone && (oldest.isNull() || Local(report.asked) < oldest)) {
            oldest = Local(report.asked);
        }
    }
    const qint64 minutes = oldest.secsTo(QDateTime::currentDateTime()) / 60;
    checked->setText(
        state.asking                                                         ? tr("Checking…")
        : state.offline || oldest.isNull() || oldest.toSecsSinceEpoch() == 0 ? QString{}
        : minutes < 1                           ? tr("Checked just now")
        : minutes < 60                          ? tr("Checked %1 min ago").arg(minutes)
        : oldest.date() == QDate::currentDate() ? tr("Checked at %1").arg(Clock(oldest))
                                                : tr("Checked on %1").arg(Day(oldest.date())));
}

void SentReportsList::Rebuild() {
    QString focused;
    if (const auto* widget = window()->focusWidget(); widget && isAncestorOf(widget)) {
        for (; widget != this && focused.isEmpty(); widget = widget->parentWidget()) {
            focused = widget->property("focusKey").toString();
        }
    }
    checked = nullptr;
    while (QLayoutItem* const item = column->takeAt(0)) {
        if (QWidget* const widget = item->widget()) {
            widget->hide();
            widget->deleteLater();
        }
        delete item;
    }
    const qreal scale = PictureScale(window());
    const auto px = [scale](int size) { return qRound(size * scale); };
    const auto player = news.Player();

    if (news.State().offline && !news.Reports().empty() && search.isEmpty()) {
        QDateTime latest;
        for (const SentReport& report : news.Reports()) {
            latest = std::max(latest, Local(report.asked));
        }
        const QDate today = QDate::currentDate();
        const QString known =
            latest.isNull() || latest.toSecsSinceEpoch() == 0
                ? tr("Lichii asks what happened to your reports when you’re back online.")
            : latest.date() == today ? tr("This is what we knew at %1.").arg(Clock(latest))
            : latest.date() == today.addDays(-1)
                ? tr("This is what we knew yesterday at %1.").arg(Clock(latest))
                : tr("This is what we knew on %1.").arg(Day(latest.date()));
        auto* const again = MakeButton(tr("Try again"), {}, PillButton::Kind::Control, 32, scale);
        connect(again, &QAbstractButton::clicked, this, [this] { news.AskNow(); });
        column->addWidget(MakeStatusBox({tr("No connection to the report server"), known,
                                         QStringLiteral("wifi-high"), Color::Warning()},
                                        scale, again));
        column->addSpacing(px(8));
    }

    checked = MakeText({}, Spotlight::Font(px(13), 400), Color::TextSecondary());
    if (news.Reports().empty()) {
        column->addWidget(new Header(tr("Your reports"), nullptr, nullptr, scale));
        column->addSpacing(px(10));
        column->addWidget(MakeEmpty());
        checked->setParent(this);
        checked->hide();
        return;
    }

    std::vector<const SentReport*> recent;
    std::vector<const SentReport*> others;
    std::array<int, 5> counts{};
    const QStringList words = search.split(QLatin1Char(' '), Qt::SkipEmptyParts);
    for (const SentReport& report : news.Reports()) {
        const QString id = QString::fromStdString(report.id);
        if (!words.isEmpty()) {
            const QString text = QStringList{tr("Diagnostics"), tr("Bug reports"), id,
                                             ReportText::Game(report), ReportText::What(report)}
                                     .join(QLatin1Char(' '));
            if (std::ranges::all_of(words, [&](const QString& word) {
                    return text.contains(word, Qt::CaseInsensitive);
                })) {
                others.push_back(&report);
            }
            continue;
        }
        if (fresh.contains(id)) {
            recent.push_back(&report);
            continue;
        }
        const Group group = GroupOf(report.Tell(player).kind);
        ++counts[0];
        ++counts[static_cast<size_t>(group)];
        if (filter == 0 || static_cast<int>(group) == filter) {
            others.push_back(&report);
        }
    }
    if (!recent.empty()) {
        column->addWidget(new Header(tr("New for you"), nullptr, nullptr, scale));
        column->addSpacing(px(10));
        column->addWidget(MakeGroup(recent, static_cast<int>(recent.size())));
        column->addSpacing(px(8));
    }
    if (counts[0] != 0 || !others.empty()) {
        Spotlight::SegmentedControl* filters = nullptr;
        if (words.isEmpty() && (news.Reports().size() >= LongList || filter != 0)) {
            const std::array names{tr("All"), tr("Open"), tr("Should be fixed"), tr("Answered"),
                                   tr("Closed")};
            QStringList options;
            for (size_t i = 0; i < names.size(); ++i) {
                options << QStringLiteral("%1  %2").arg(names[i]).arg(counts[i]);
            }
            filters = new Spotlight::SegmentedControl(
                options, Spotlight::SegmentedControl::Kind::Light, px(36));
            for (int i = 1; i < static_cast<int>(names.size()); ++i) {
                filters->SetOptionEnabled(i, counts[static_cast<size_t>(i)] != 0 || i == filter);
            }
            filters->SetCurrentIndex(filter);
            filters->setProperty("focusKey", QStringLiteral("filter"));
            connect(filters, &Spotlight::SegmentedControl::CurrentChanged, this, [this](int index) {
                filter = index;
                expanded = false;
                QTimer::singleShot(Spotlight::Motion::Slide, this, &SentReportsList::Refresh);
            });
        }
        column->addWidget(new Header(recent.empty() ? tr("Your reports") : tr("Earlier"), checked,
                                     filters, scale));
        column->addSpacing(px(10));
        column->addWidget(MakeGroup(others, expanded || !words.isEmpty()
                                                ? static_cast<int>(others.size())
                                                : static_cast<int>(LongList)));
    } else {
        checked->setParent(this);
        checked->hide();
    }
    if (focused.isEmpty()) {
        return;
    }
    // Only what the column holds is new. A hidden widget can't take the focus.
    for (int i = 0; i < column->count(); ++i) {
        auto* const block = column->itemAt(i)->widget();
        if (!block) {
            continue;
        }
        for (auto* const widget : block->findChildren<QWidget*>()) {
            if (widget->property("focusKey").toString() == focused) {
                block->show();
                column->activate();
                widget->setFocus(Qt::OtherFocusReason);
                return;
            }
        }
    }
}

QWidget* SentReportsList::MakeGroup(const std::vector<const SentReport*>& rows, int limit) {
    const qreal scale = PictureScale(window());
    auto* const group =
        new Panel(Color::FillFaint(),
                  Spotlight::IsBigPictureActive() ? Color::StrokeSubtle() : QColor(Qt::transparent),
                  GroupRadius);
    auto* const list = new QVBoxLayout(group);
    list->setContentsMargins(0, 0, 0, 0);
    list->setSpacing(0);
    if (rows.empty()) {
        auto* const none = MakeText(tr("Nothing here"), Spotlight::Font(qRound(14 * scale), 400),
                                    Color::TextSoft());
        none->setAlignment(Qt::AlignCenter);
        none->setFixedHeight(qRound(66 * scale));
        list->addWidget(none);
    }
    const int count = static_cast<int>(rows.size());
    for (int i = 0; i < std::min(count, limit); ++i) {
        const SentReport& report = *rows[static_cast<size_t>(i)];
        const QString id = QString::fromStdString(report.id);
        auto* const row = new ReportRow(report, news, fresh.contains(id), i == 0);
        row->setProperty("focusKey", id);
        connect(row, &QAbstractButton::clicked, this, [this, id] { Open(id); });
        if (auto* const action = row->Action()) {
            if (report.Tell(news.Player()).kind == Kind::FixOut) {
                connect(action, &QAbstractButton::clicked, this, &SentReportsList::UpdateRequested);
            } else {
                connect(action, &QAbstractButton::clicked, this,
                        [this, id] { news.StillHappens(id); });
            }
        }
        list->addWidget(row);
    }
    if (count > limit) {
        auto* const more =
            MakeButton(tr("Show %1 more").arg(count - limit), QStringLiteral("caret-down"),
                       PillButton::Kind::Control, 32, scale);
        connect(more, &QAbstractButton::clicked, this, [this] {
            expanded = true;
            Refresh();
        });
        list->addSpacing(qRound(9 * scale));
        list->addWidget(more, 0, Qt::AlignHCenter);
        list->addSpacing(qRound(9 * scale));
    }
    return group;
}

QWidget* SentReportsList::MakeEmpty() {
    const qreal scale = PictureScale(window());
    const auto px = [scale](int size) { return qRound(size * scale); };
    auto* const panel = new Panel(Color::FillFaint(), Qt::transparent, GroupRadius);
    panel->setMinimumHeight(px(300));
    auto* const middle = new QVBoxLayout(panel);
    middle->setContentsMargins(px(24), px(24), px(24), px(24));
    middle->setSpacing(0);
    middle->addStretch();
    middle->addWidget(MakeIcon(QStringLiteral("bug"), px(36), Color::TextSecondary()), 0,
                      Qt::AlignHCenter);
    middle->addSpacing(px(14));
    middle->addWidget(MakeText(tr("No reports yet"), Spotlight::DisplayFont(px(22)), Color::Text()),
                      0, Qt::AlignHCenter);
    middle->addSpacing(px(8));
    auto* const text = MakeText(
        !BugReports::CanReportAutomatically()
            ? tr("When you send one, you can see here what happens to it.")
        : automatic ? tr("Lichii sends one by itself when a game crashes, or you can send one. "
                         "Then you can see here what happens to it.")
                    : tr("Crashes aren’t sent while automatic reports are off. You can still send "
                         "a report yourself."),
        Spotlight::Font(px(14), 400), Color::TextSoft(), true);
    text->setAlignment(Qt::AlignCenter);
    const int wide = std::min(px(430), std::max(width() - px(48), px(200)));
    text->setFixedSize(wide, text->heightForWidth(wide));
    middle->addWidget(text, 0, Qt::AlignHCenter);
    middle->addSpacing(px(18));
    auto* const actions = new QHBoxLayout;
    actions->setSpacing(px(10));
    actions->addStretch();
    auto* const report =
        MakeButton(tr("Report a bug"), QStringLiteral("bug"), PillButton::Kind::Control, 36, scale);
    connect(report, &QAbstractButton::clicked, this, &SentReportsList::ReportRequested);
    actions->addWidget(report);
    if (!news.report_shortcut.isEmpty() && !Spotlight::IsBigPictureActive()) {
        actions->addWidget(new Spotlight::KeyCap(Spotlight::KeyText(news.report_shortcut)));
    }
    actions->addStretch();
    middle->addLayout(actions);
    middle->addStretch();
    return panel;
}

void SentReportsList::Open(const QString& id) {
    auto* const dialog = new SentReportDialog(news, id, window());
    connect(dialog, &SentReportDialog::UpdateRequested, this, &SentReportsList::UpdateRequested);
    dialog->ShowWithControllerFocus();
}

constexpr int ReportCardWidth = 600;
constexpr int CardPadding = 24;

SentReportDialog::SentReportDialog(ReportNews& news_, const QString& id_, QWidget* parent)
    : Spotlight::Dialog(parent), news{news_}, id{id_} {
    setAttribute(Qt::WA_DeleteOnClose);
    setWindowModality(Qt::WindowModal);
    SetTitleVisible(false);
    const Spotlight::ToolsDialogLayout look(this);
    SetCardWidth(look.CardWidth(ReportCardWidth, 1000, 640));
    if (look.tv) {
        // Otherwise the frame enlarges what already has the size for a television.
        SetBigPictureCardWidth(look.Px(1000, 0, 0));
    }
    // The contents have it next to the game's name.
    SetCloseVisible(Spotlight::IsBigPictureActive());
    auto* const root = new QVBoxLayout(this);
    root->setContentsMargins(0, 0, 0, 0);
    connect(&news, &ReportNews::Changed, this, &SentReportDialog::Refresh);
    Refresh();
}

void SentReportDialog::showEvent(QShowEvent* event) {
    Spotlight::Dialog::showEvent(event);
    // A controller's focus ring is there from the start.
    setAttribute(Qt::WA_KeyboardFocusChange, Spotlight::IsBigPictureActive());
}

void SentReportDialog::Refresh() {
    const SentReport* const report = news.Find(id);
    if (!report) {
        // Deleted, here or in the list
        accept();
        return;
    }
    const auto player = news.Player();
    const BugReports::News told = report->Tell(player);
    auto status = ReportText::StatusOf(*report, player, news.State().offline);
    const QString now = status.title + status.detail + QString::fromStdString(told.answer);
    if (now == shown) {
        return;
    }
    shown = now;
    const qreal scale = DialogScale(this);
    const auto px = [scale](int size) { return qRound(size * scale); };
    const QString game = ReportText::Game(*report);
    setWindowTitle(game);

    const bool focused = content && content->isAncestorOf(focusWidget());
    delete std::exchange(content, new QWidget);
    Plain(content);
    layout()->addWidget(content);
    auto* const column = new QVBoxLayout(content);
    column->setContentsMargins(0, 0, 0, 0);
    column->setSpacing(px(16));

    auto* const header = new QHBoxLayout;
    header->setSpacing(px(14));
    header->addWidget(MakeTile(*report, news, px(48)), 0, Qt::AlignTop);
    auto* const names = new QVBoxLayout;
    names->setSpacing(2);
    names->addWidget(MakeText(game, Spotlight::DisplayFont(px(23)), Color::Text(), true));
    const QDateTime sent = Local(report->sent);
    const QString when = tr("%1, %2", "a day, a time").arg(Day(sent.date()), Clock(sent));
    const bool automatic = !report->automatic.is_null();
    const bool has_build =
        report->build.IsNightly() ? report->build.date != 0 : report->build.Number() != 0;
    QString origin =
        automatic ? tr("Sent automatically on %1").arg(when) : tr("You sent this on %1").arg(when);
    if (has_build) {
        origin = tr("%1, from %2", "You sent this on a day, from a build")
                     .arg(origin, ReportText::BuildName(report->build));
    }
    names->addWidget(MakeText(origin, Spotlight::Font(px(13), 400), Color::TextSoft(), true));
    header->addLayout(names, 1);
    if (!Spotlight::IsBigPictureActive()) {
        auto* const corner = new Spotlight::CircleButton(QStringLiteral("x"), 32);
        corner->setToolTip(tr("Close"));
        corner->setAccessibleName(tr("Close"));
        corner->setFocusPolicy(Qt::NoFocus);
        connect(corner, &QAbstractButton::clicked, this, &QDialog::accept);
        header->addWidget(corner, 0, Qt::AlignTop);
    }
    column->addLayout(header);

    if (IsGone(told.kind)) {
        if (told.kind == Kind::Expired) {
            status.title = tr("We deleted this after 90 days");
            const auto last =
                report->outcome ? BugReports::Tell(*report->outcome, player).kind : Kind::Sent;
            SentReport before = *report;
            before.gone = false;
            before.still_happens.reset();
            status.detail = last == Kind::Sent || last == Kind::Received
                                ? tr("If it still happens, please send a new report.")
                                : tr("The last we told you: %1.")
                                      .arg(ReportText::StatusOf(before, player, false).title);
        } else {
            status.title = tr("This is no longer on our server");
            status.detail = tr("If it still happens, please send a new report.");
        }
    } else if (told.kind == Kind::Answered) {
        // The answer has its own place below.
        status.detail.clear();
    } else {
        status.detail += QLatin1Char('.');
    }
    PillButton* update = nullptr;
    if (told.kind == Kind::FixOut && news.can_update) {
        update = MakeButton(tr("Update now"), {}, PillButton::Kind::Accent, 36, scale);
        connect(update, &QAbstractButton::clicked, this, [this] {
            emit UpdateRequested();
            accept();
        });
    }
    column->addWidget(MakeStatusBox(status, scale, update));

    const auto block = [&](const QString& title, const QString& text) {
        auto* const part = new QVBoxLayout;
        part->setSpacing(px(5));
        part->addWidget(MakeText(title, Spotlight::Font(px(13)), Color::TextSecondary()));
        auto* const body = MakeText(text, Spotlight::Font(px(14), 400), Color::Text(), true);
        body->setTextInteractionFlags(Qt::TextSelectableByMouse);
        part->addWidget(body);
        column->addLayout(part);
    };
    const QString written = QString::fromStdString(report->description).trimmed();
    constexpr int WrittenLimit = 600;
    if (automatic) {
        const std::string kind = ReportText::AutomaticKind(*report);
        block(tr("What happened"), kind == "launch_failed" ? tr("The game didn’t start")
                                   : kind == "device_lost" || kind == "out_of_memory"
                                       ? ReportText::What(*report)
                                       : tr("The game crashed"));
    } else if (!written.isEmpty()) {
        block(tr("What you wrote"),
              Quote(written.size() > WrittenLimit ? written.left(WrittenLimit) + QChar{0x2026}
                                                  : written));
    }
    if (!told.answer.empty()) {
        block(tr("Answer from Lichii"), QString::fromStdString(told.answer));
    }
    if (told.kind == Kind::StillHappens) {
        block(tr("Want to help more?"),
              news.report_shortcut.isEmpty()
                  ? tr("Start the game and use Report a Bug under Tools & help when it goes "
                       "wrong. That sends a new report with a log.")
                  : tr("Start the game and press %1 when it goes wrong. That sends a new report "
                       "with a log.")
                        .arg(news.report_shortcut.toString(QKeySequence::NativeText)));
    }
    if (!IsGone(told.kind)) {
        column->addWidget(MakeIdRow(id, scale));
    }

    auto* const actions = new QHBoxLayout;
    actions->setSpacing(px(10));
    if (report->CanStillHappen(player)) {
        auto* const still =
            MakeButton(tr("Still happens"), {}, PillButton::Kind::Control, 36, scale);
        connect(
            still, &QAbstractButton::clicked, this, [this] { news.StillHappens(id); },
            Qt::QueuedConnection);
        actions->addWidget(still);
    }
    if (IsGone(told.kind)) {
        auto* const forget =
            MakeButton(tr("Remove from list"), {}, PillButton::Kind::Control, 36, scale);
        connect(
            forget, &QAbstractButton::clicked, this, [this] { news.Forget(id); },
            Qt::QueuedConnection);
        actions->addWidget(forget);
    } else {
        auto* const remove = MakeButton(tr("Delete report"), QStringLiteral("trash"),
                                        PillButton::Kind::Control, 36, scale);
        connect(
            remove, &QAbstractButton::clicked, this, [this] { news.Delete(this, id); },
            Qt::QueuedConnection);
        actions->addWidget(remove);
    }
    if (automatic) {
        auto* const all =
            MakeButton(tr("Show everything"), {}, PillButton::Kind::Control, 36, scale);
        connect(all, &QAbstractButton::clicked, this, [this, body = report->automatic, game] {
            auto* const view = new AutomaticReportView(body, game, id, this);
            connect(view, &AutomaticReportView::DeleteRequested, this, [this, view] {
                view->accept();
                news.Delete(this, id);
            });
            view->ShowWithControllerFocus();
        });
        actions->addWidget(all);
    }
    actions->addStretch();
    auto* const close = MakeButton(tr("Close"), {}, PillButton::Kind::Control, 36, scale);
    connect(close, &QAbstractButton::clicked, this, &QDialog::accept);
    actions->addWidget(close);
    column->addLayout(actions);
    if (focused) {
        close->setFocus(Qt::TabFocusReason);
    }
    if (!Spotlight::IsBigPictureActive()) {
        // The size hints of labels that wrap ask for more height than they need.
        content->setFixedHeight(column->heightForWidth(ReportCardWidth - 2 * CardPadding));
    }
    if (isVisible()) {
        content->show();
        layout()->activate();
        adjustSize();
    }
}

FixedRows::FixedRows(ReportNews& news, const std::vector<SentReport>& reports, qreal scale,
                     bool focusable) {
    Plain(this);
    const auto px = [scale](int size) { return qRound(size * scale); };
    auto* const column = new QVBoxLayout(this);
    column->setContentsMargins(0, 0, 0, 0);
    column->setSpacing(0);
    const size_t count = std::min(reports.size(), FixedLimit);
    for (size_t i = 0; i < count; ++i) {
        const SentReport& report = reports[i];
        if (i != 0) {
            auto* const line = new Panel(Color::Divider(), Qt::transparent, 0);
            line->setFixedHeight(1);
            column->addWidget(line);
        }
        auto* const row = new QHBoxLayout;
        row->setContentsMargins(0, px(10), 0, px(10));
        row->setSpacing(px(12));
        row->addWidget(MakeTile(report, news, px(34)));
        auto* const words = new QVBoxLayout;
        words->setSpacing(1);
        auto* const game =
            MakeText(ReportText::Game(report), Spotlight::Font(px(14), 600), Color::Text(), true);
        words->addWidget(game);
        QString what = ReportText::What(report);
        if (what.size() > 40) {
            what = what.left(38) + QStringLiteral("…”");
        }
        words->addWidget(
            MakeText(tr("%1, %2", "what happened, a day").arg(what, Day(Local(report.sent).date())),
                     Spotlight::Font(px(13), 400), Color::TextSoft(), true));
        row->addLayout(words, 1);
        auto* const still =
            MakeButton(ReportNews::tr("Still happens"), {}, PillButton::Kind::Control, 32, scale);
        still->setFocusPolicy(focusable ? Qt::StrongFocus : Qt::NoFocus);
        connect(still, &QAbstractButton::clicked, this,
                [&news, still, id = QString::fromStdString(report.id)] {
                    still->setText(tr("Thanks"));
                    still->setEnabled(false);
                    news.StillHappens(id);
                });
        row->addWidget(still);
        column->addLayout(row);
    }
    if (reports.size() > count) {
        column->addWidget(
            MakeText(tr("and %1 more").arg(static_cast<qulonglong>(reports.size() - count)),
                     Spotlight::Font(px(13), 400), Color::TextSoft()));
    }
}

FixedReportsDialog::FixedReportsDialog(ReportNews& news, const std::vector<SentReport>& reports,
                                       QWidget* parent)
    : Spotlight::Dialog(parent) {
    setAttribute(Qt::WA_DeleteOnClose);
    setWindowModality(Qt::WindowModal);
    setWindowTitle(ReportText::FixedTitle(reports));
    SetIcon(u"seal-check", Color::Success());
    const Spotlight::ToolsDialogLayout look(this);
    const bool one = reports.size() == 1;
    SetCardWidth(look.CardWidth(420, one ? 780 : 860, 560));
    if (look.tv) {
        SetBigPictureCardWidth(look.Px(one ? 780 : 860, 0, 0));
    }
    const qreal scale = DialogScale(this);
    const auto px = [scale](int size) { return qRound(size * scale); };
    auto* const column = new QVBoxLayout(this);
    column->setContentsMargins(0, 0, 0, 0);
    column->setSpacing(px(16));
    auto* const text = MakeText(ReportText::FixedText(reports), Spotlight::Font(px(15), 400),
                                Color::TextSoft(), true);
    column->addWidget(text);
    if (!one) {
        column->addWidget(new FixedRows(news, reports, scale, true));
    }
    auto* const actions = new QHBoxLayout;
    actions->setSpacing(px(12));
    const auto button = [&](const QString& label) {
        auto* const made = MakeButton(label, {}, PillButton::Kind::Control, 40, scale);
        actions->addWidget(made);
        return made;
    };
    auto* const ok = button(tr("OK"));
    connect(ok, &QAbstractButton::clicked, this, &QDialog::accept);
    const QString id = one ? QString::fromStdString(reports.front().id) : QString{};
    if (one) {
        auto* const still = button(ReportNews::tr("Still happens"));
        connect(still, &QAbstractButton::clicked, this, [this, &news, id, still, text, ok] {
            news.StillHappens(id);
            setWindowTitle(tr("Thanks for telling us"));
            text->setText(ReportText::HelpMore(news));
            ok->setFocus(Qt::TabFocusReason);
            still->hide();
        });
    }
    auto* const see = button(one ? tr("See report") : tr("See reports"));
    connect(see, &QAbstractButton::clicked, this, [this, id] {
        accept();
        emit SeeRequested(id);
    });
    actions->addStretch();
    column->addLayout(actions);
    // Pressing A by habit does nothing wrong.
    ok->setFocus(Qt::TabFocusReason);
    connect(this, &QDialog::finished, &news, &ReportNews::CloseFixed);
}

void FixedReportsDialog::showEvent(QShowEvent* event) {
    Spotlight::Dialog::showEvent(event);
    setAttribute(Qt::WA_KeyboardFocusChange);
}

QWidget* MakeFixesNote(const ReportNews& news, const std::vector<SentReport>& reports,
                       qreal scale) {
    // The window enlarges its text for a television by itself.
    const auto px = [scale](int size) { return qRound(size * scale); };
    auto* const note = new Panel(Faded(Color::Success(), 0x14), Faded(Color::Success(), 0x33),
                                 Spotlight::Radius::Panel);
    note->setObjectName(QStringLiteral("reportFixes"));
    auto* const column = new QVBoxLayout(note);
    column->setContentsMargins(px(18), px(14), px(18), px(10));
    column->setSpacing(0);
    auto* const header = new QHBoxLayout;
    header->setSpacing(px(10));
    header->addWidget(MakeIcon(QStringLiteral("seal-check"), px(19), Color::Success()));
    header->addWidget(MakeText(reports.size() == 1
                                   ? ReportNews::tr("Should fix a problem you reported")
                                   : ReportNews::tr("Should fix %1 problems you reported")
                                         .arg(static_cast<qulonglong>(reports.size())),
                               Spotlight::Font(15, 600), Color::Text(), true),
                      1);
    column->addLayout(header);
    column->addSpacing(px(6));
    const size_t count = std::min(reports.size(), FixedLimit);
    for (size_t i = 0; i < count; ++i) {
        if (i != 0) {
            auto* const line = new Panel(Faded(Color::Success(), 0x22), Qt::transparent, 0);
            line->setFixedHeight(1);
            column->addWidget(line);
        }
        auto* const row = new QHBoxLayout;
        row->setContentsMargins(0, px(8), 0, px(8));
        row->setSpacing(px(12));
        row->addWidget(MakeTile(reports[i], news, px(32)));
        const QString text = ReportText::Line(reports[i]);
        row->addWidget(MakeText(text, Spotlight::Font(14, 500), Color::Text(), true), 1);
        column->addLayout(row);
    }
    if (reports.size() > count) {
        column->addWidget(MakeText(
            FixedRows::tr("and %1 more").arg(static_cast<qulonglong>(reports.size() - count)),
            Spotlight::Font(13, 400), Color::TextSoft()));
        column->addSpacing(px(6));
    }
    return note;
}
