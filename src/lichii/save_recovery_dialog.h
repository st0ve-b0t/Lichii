// SPDX-FileCopyrightText: Copyright 2026 Lichii Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <QCoreApplication>

class QWidget;

/// Offers to recover the save folders that belong to no user, without ever deleting one.
class SaveRecoveryDialog {
    Q_DECLARE_TR_FUNCTIONS(SaveRecoveryDialog)

public:
    /// Does nothing when every save folder belongs to a user.
    static void Run(QWidget* parent);
};
