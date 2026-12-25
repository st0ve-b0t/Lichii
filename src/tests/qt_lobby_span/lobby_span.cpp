// SPDX-FileCopyrightText: Copyright 2026 Lichii Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <QSortFilterProxyModel>
#include <QStandardItemModel>
#include <QTest>
#include <QTreeView>

#include "lichii/multiplayer/lobby_p.h"

namespace {

// A stand-in for the lobby's proxy: top-level rows pass when their text matches, child rows
// (the description and the expanded member list) always pass, like the lobby's own filter.
class RoomProxy : public QSortFilterProxyModel {
public:
    using QSortFilterProxyModel::QSortFilterProxyModel;

    bool filterAcceptsRow(int row, const QModelIndex& parent) const override {
        if (parent.isValid()) {
            return true;
        }
        return sourceModel()
            ->index(row, 0, parent)
            .data()
            .toString()
            .contains(filterRegularExpression());
    }
};

QStandardItem* Room(const QString& name, int children) {
    auto* room = new QStandardItem(name);
    for (int i = 0; i < children; ++i) {
        room->appendRow(new QStandardItem(QStringLiteral("child")));
    }
    return room;
}

} // namespace

class LobbySpanTest : public QObject {
    Q_OBJECT

private slots:
    // The old loop walked the source model by row number but spanned children under the proxy's
    // indexes: with a filter (or a sort order) applied, visible rooms got no span or another
    // room's span. The spans belong to the rooms the proxy shows.
    void SpansFollowTheVisibleRows() {
        QStandardItemModel model;
        model.appendRow(Room(QStringLiteral("room-a"), 2));
        model.appendRow(Room(QStringLiteral("room-b"), 1));
        model.appendRow(Room(QStringLiteral("room-c"), 0));

        RoomProxy proxy;
        proxy.setSourceModel(&model);
        proxy.setFilterFixedString(QStringLiteral("room-b"));

        QTreeView view;
        view.setModel(&proxy);
        SpanLobbyRows(view, proxy, model);

        const QModelIndex shown = proxy.index(0, 0);
        QCOMPARE(shown.data().toString(), QStringLiteral("room-b"));
        // room-b has one child, and exactly that child is spanned.
        QVERIFY(view.isFirstColumnSpanned(0, shown));
        QVERIFY(!view.isFirstColumnSpanned(1, shown));
    }

    void NothingShownSpansNothing() {
        QStandardItemModel model;
        model.appendRow(Room(QStringLiteral("room-a"), 2));

        RoomProxy proxy;
        proxy.setSourceModel(&model);
        proxy.setFilterFixedString(QStringLiteral("no-such-room"));

        QTreeView view;
        view.setModel(&proxy);
        SpanLobbyRows(view, proxy, model);

        QCOMPARE(proxy.rowCount(), 0);
        QVERIFY(!view.isFirstColumnSpanned(0, QModelIndex()));
    }
};

QTEST_MAIN(LobbySpanTest)
#include "lobby_span.moc"
